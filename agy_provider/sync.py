"""把 Antigravity 模型同步到 MaiBot 的模型設定。

MaiBot 新版把 provider 與模型定義集中到宿主的公共目錄 host/model_catalog.toml，
model_config.toml 只留任務分配；舊版則全部寫在 model_config.toml。兩種都支援。

原則：
- 用 tomlkit 保留原本的註解與排版。
- 只重建 api_provider 為本插件 provider 的模型條目；其他模型、任務分配一律不動。
- 被任務引用中的舊模型即使不在新清單裡也保留，避免 MaiBot 設定驗證失敗。
- 寫入前先備份到 config/old/，只保留本插件最近 10 份備份。
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .client import ModelInfo
from .constants import CLIENT_TYPE

logger = logging.getLogger(__name__)

BACKUP_KEEP = 10
CATALOG_ENV = "MAIBOT_SHARED_MODEL_CATALOG"
CATALOG_FILENAME = "model_catalog.toml"
CATALOG_VERSION = "3.0.0"


def find_model_config(data_dir: Path, override: str = "") -> Path | None:
    """尋找 MaiBot 實例的 config/model_config.toml。

    優先使用使用者指定的路徑；否則從插件資料夾往上找，
    只有同目錄同時存在 bot_config.toml 才視為 MaiBot 的 config 目錄。
    """

    if override.strip():
        candidate = Path(os.path.expandvars(override.strip())).expanduser()
        return candidate if candidate.is_file() else None
    try:
        start = data_dir.resolve()
    except OSError:
        start = data_dir
    for ancestor in [start, *start.parents]:
        config_dir = ancestor / "config"
        if (config_dir / "bot_config.toml").is_file() and (config_dir / "model_config.toml").is_file():
            return config_dir / "model_config.toml"
    return None


def select_models(models: list[ModelInfo], enabled: list[str]) -> list[ModelInfo]:
    chosen = {str(item).strip() for item in enabled if str(item).strip()}
    if not chosen:
        return list(models)
    return [model for model in models if model.model_id in chosen]


def find_model_catalog(model_config: Path) -> Path | None:
    """尋找 MaiBot 宿主的公共模型目錄；舊版 MaiBot 沒有時回傳 None。"""

    env = os.environ.get(CATALOG_ENV, "").strip()
    if env:
        candidate = Path(env)
        return candidate if candidate.is_file() else None
    try:
        start = model_config.resolve().parent
    except OSError:
        start = model_config.parent
    for ancestor in [start, *start.parents]:
        candidate = ancestor / "host" / CATALOG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def sync_model_config(
    path: Path,
    *,
    provider_name: str,
    prefix: str,
    models: list[ModelInfo],
    base_url: str,
    timeout: float,
    catalog: Path | None = None,
) -> dict[str, Any]:
    """同步模型。catalog 不為 None 時寫入公共目錄，否則寫 model_config.toml（舊版 MaiBot）。"""

    result: dict[str, Any] = {"changed": False, "added": 0, "removed": 0, "kept": 0, "skipped": [], "path": str(path)}
    try:
        import tomlkit
    except ImportError:
        result["reason"] = "缺少 tomlkit 套件，請執行 pip install tomlkit 後重新載入插件"
        return result
    if not path.is_file():
        result["reason"] = f"找不到 {path}"
        return result

    local_text = path.read_text(encoding="utf-8")
    try:
        local_doc = tomlkit.parse(local_text)
    except Exception as exc:
        result["reason"] = f"model_config.toml 格式錯誤，已放棄同步：{exc}"
        return result
    referenced = _referenced_models(local_doc)

    if catalog is not None:
        return _sync_catalog(
            catalog, path, local_doc, referenced, result,
            provider_name=provider_name, prefix=prefix, models=models, base_url=base_url, timeout=timeout,
        )

    if not _merge_models(local_doc, referenced, result, provider_name, prefix, models, base_url, timeout):
        return result
    rendered = tomlkit.dumps(local_doc)
    if rendered == local_text:
        result["reason"] = "沒有變更"
        return result
    if not _validate_rendered(rendered, result):
        return result

    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{int(time.time() * 1000)}")
    try:
        tmp.write_text(rendered, encoding="utf-8")
        # 同步期間若有人（WebUI 或另一次同步）改過檔案，放棄寫入以免覆蓋對方的修改
        if path.read_text(encoding="utf-8") != local_text:
            result["reason"] = "model_config.toml 在同步期間被其他地方修改，已放棄寫入。請再同步一次。"
            return result
        _backup(path, local_text)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    result["changed"] = True
    return result


def _referenced_models(doc: Any) -> set[str]:
    referenced: set[str] = set()
    tasks = doc.get("model_task_config")
    if tasks is not None and hasattr(tasks, "items"):
        for _key, section in tasks.items():
            if hasattr(section, "get"):
                names = section.get("model_list")
                if names:
                    referenced.update(str(name) for name in names)
    return referenced


def _merge_models(
    doc: Any,
    referenced: set[str],
    result: dict[str, Any],
    provider_name: str,
    prefix: str,
    models: list[ModelInfo],
    base_url: str,
    timeout: float,
) -> bool:
    """在 doc（含 api_providers / models 的 TOML 文件）裡重建本插件的模型；失敗時寫入 reason 並回傳 False。"""

    import tomlkit

    providers = doc.get("api_providers")
    if providers is None:
        doc["api_providers"] = tomlkit.aot()
        providers = doc["api_providers"]

    provider = None
    for item in providers:
        if str(item.get("name") or "") != provider_name:
            continue
        if str(item.get("client_type") or "") != CLIENT_TYPE:
            result["reason"] = (
                f"已經有名為「{provider_name}」但 client_type 不是 {CLIENT_TYPE} 的 provider，"
                "為避免誤刪它的模型已跳過同步。請在設定頁改用其他 Provider 名稱。"
            )
            return False
        provider = item
        break
    if provider is None:
        provider = tomlkit.table()
        provider["name"] = provider_name
        provider["base_url"] = base_url
        provider["api_key"] = ""
        provider["auth_type"] = "none"
        provider["client_type"] = CLIENT_TYPE
        provider["timeout"] = float(timeout)
        provider["max_retry"] = 1
        providers.append(provider)

    existing_models = doc.get("models")
    if existing_models is None:
        existing_models = tomlkit.aot()

    previous_managed: dict[str, Any] = {}
    kept: list[Any] = []
    kept_managed: set[str] = set()
    target_names = {f"{prefix}{model.model_id}" for model in models}
    for item in list(existing_models):
        name = str(item.get("name") or "")
        # 只管理「本 provider + 本前綴」的模型；使用者手動加在同 provider 下的其他模型一律不動
        if str(item.get("api_provider") or "") != provider_name or not name.startswith(prefix):
            kept.append(item)
            continue
        previous_managed[name] = item
        if name in referenced and name not in target_names:
            kept.append(item)
            kept_managed.add(name)
            result["kept"] += 1
        elif name not in target_names:
            result["removed"] += 1

    foreign_names = {str(item.get("name") or "") for item in kept} - kept_managed
    managed: list[Any] = []
    for model in models:
        name = f"{prefix}{model.model_id}"
        if name in foreign_names or name in kept_managed:
            result["skipped"].append(name)
            continue
        previous = previous_managed.get(name)
        if previous is not None:
            # 原樣沿用既有條目（含使用者改過的價格、extra_params 與排版），只更正必要欄位，
            # 沒有實際變動時同步就不會改寫檔案
            table = copy.deepcopy(previous)
            for key, value in (
                ("model_identifier", model.model_id),
                ("api_provider", provider_name),
                ("visual", bool(model.supports_images)),
            ):
                if table.get(key) != value:
                    table[key] = value
            managed.append(table)
            continue
        table = tomlkit.table()
        table["model_identifier"] = model.model_id
        table["name"] = name
        table["api_provider"] = provider_name
        table["model_type"] = "llm"
        table["price_in"] = 0.0
        table["price_out"] = 0.0
        table["cache_price_in"] = 0.0
        table["send_temperature"] = True
        table["visual"] = bool(model.supports_images)
        table["force_stream_mode"] = False
        table["extra_params"] = tomlkit.inline_table()
        result["added"] += 1
        managed.append(table)

    # parsed=True：不讓 tomlkit 每次 append 都再補一個空行（原表格結尾已帶空行，否則每次同步空行都會變多）
    new_models = tomlkit.items.AoT([], parsed=True)
    used: set[str] = set()
    for item in [*kept, *managed]:
        name = str(item.get("name") or "")
        if name and name in used:
            continue
        if name:
            used.add(name)
        if len(new_models) and not new_models[-1].as_string().endswith("\n\n") and "\n" not in item.trivia.indent:
            item.trivia.indent = "\n" + item.trivia.indent
        new_models.append(item)
    doc["models"] = new_models
    return True


def _validate_rendered(rendered: str, result: dict[str, Any]) -> bool:
    import tomlkit

    try:
        check = tomlkit.parse(rendered)
        names = [str(item.get("name") or "") for item in check.get("models") or []]
        if len(names) != len(set(names)):
            raise ValueError("模型名稱重複")
    except Exception as exc:
        result["reason"] = f"產生的設定檔驗證失敗，已放棄寫入：{exc}"
        return False
    return True


def _sync_catalog(
    catalog: Path,
    local_path: Path,
    local_doc: Any,
    referenced: set[str],
    result: dict[str, Any],
    *,
    provider_name: str,
    prefix: str,
    models: list[ModelInfo],
    base_url: str,
    timeout: float,
) -> dict[str, Any]:
    import tomlkit

    result["path"] = str(catalog)
    raw = catalog.read_bytes()
    text = raw.decode("utf-8")
    try:
        doc = tomlkit.parse(text)
    except Exception as exc:
        result["reason"] = f"{catalog.name} 格式錯誤，已放棄同步：{exc}"
        return result
    version = str((doc.get("inner") or {}).get("version") or "")
    if version != CATALOG_VERSION:
        result["reason"] = f"不支援的公共模型目錄版本 {version or '（未標示）'}，請更新插件"
        return result
    if not _merge_models(doc, referenced, result, provider_name, prefix, models, base_url, timeout):
        return result
    rendered = tomlkit.dumps(doc)
    if rendered == text:
        result["reason"] = "沒有變更"
        return result
    if not _validate_rendered(rendered, result):
        return result

    revision = hashlib.sha256(raw).hexdigest()
    saver = _maibot_catalog_saver()
    try:
        if saver is not None:
            # 走 MaiBot 自己的寫入流程：同一把鎖、同樣的驗證、跨 Bot 引用檢查與交易式寫入
            merge_catalog, save_effective_config = saver
            effective = merge_catalog(local_doc.unwrap(), tomlkit.parse(rendered).unwrap())
            _backup(catalog, text, backup_dir=local_path.parent / "old")
            save_effective_config(catalog, local_path, effective, revision)
        else:
            with _host_lease(catalog.parent / "model-config.lock"):
                if (catalog.parent / "model-config-transaction.json").exists():
                    result["reason"] = "MaiBot 有未完成的模型設定寫入，已放棄同步。請稍後再試。"
                    return result
                if hashlib.sha256(catalog.read_bytes()).hexdigest() != revision:
                    result["reason"] = f"{catalog.name} 在同步期間被其他地方修改，已放棄寫入。請再同步一次。"
                    return result
                _backup(catalog, text, backup_dir=local_path.parent / "old")
                _write_atomic(catalog, rendered)
    except (ValueError, RuntimeError) as exc:
        result["reason"] = f"MaiBot 拒絕寫入公共模型目錄：{exc}"
        return result
    result["changed"] = True
    return result


def _maibot_catalog_saver() -> tuple[Any, Any] | None:
    """插件跑在 MaiBot 的 runner 裡時可以直接用宿主的寫入函式；測試或其他環境回傳 None。"""

    try:
        from src.config.shared_models import merge_catalog  # type: ignore[import-not-found]
        from src.host.shared_models import save_effective_config  # type: ignore[import-not-found]
    except Exception:
        return None
    return merge_catalog, save_effective_config


@contextlib.contextmanager
def _host_lease(path: Path) -> Any:
    """與 MaiBot ProcessLease 相同的檔案鎖（鎖第一個位元組，拿不到就放棄）。"""

    handle = path.open("a+b")
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(f"MaiBot 正在寫入模型設定，請稍後再試（{exc}）") from exc
    try:
        yield
    finally:
        handle.close()


def _write_atomic(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.agy-{os.getpid()}-{int(time.time() * 1000)}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _backup(path: Path, text: str, *, backup_dir: Path | None = None) -> None:
    backup_dir = backup_dir or path.parent / "old"
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        (backup_dir / f"{path.stem}_agy_{stamp}.toml").write_text(text, encoding="utf-8")
        for stale in sorted(backup_dir.glob(f"{path.stem}_agy_*.toml"))[:-BACKUP_KEEP]:
            with contextlib.suppress(OSError):
                stale.unlink()
    except OSError:
        logger.warning("備份 %s 失敗", path.name, exc_info=True)


def describe_sync(stats: dict[str, Any]) -> str:
    if not stats.get("changed"):
        return f"模型設定沒有改動：{stats.get('reason') or '沒有變更'}"
    text = f"✅ 模型已同步：新增 {stats.get('added', 0)}、移除 {stats.get('removed', 0)}"
    if stats.get("kept"):
        text += f"、保留（仍被任務使用）{stats['kept']}"
    if stats.get("skipped"):
        text += f"、略過重名 {len(stats['skipped'])}"
    text += "。\nMaiBot 會自動重新載入模型設定，到模型設定把 agy- 開頭的模型分配給任務即可使用。"
    return text
