"""把 Antigravity 模型同步到 MaiBot 的 model_config.toml。

原則：
- 用 tomlkit 保留原本的註解與排版。
- 只重建 api_provider 為本插件 provider 的模型條目；其他模型、任務分配一律不動。
- 被任務引用中的舊模型即使不在新清單裡也保留，避免 MaiBot 設定驗證失敗。
- 寫入前先備份到 config/old/，只保留本插件最近 10 份備份。
"""

from __future__ import annotations

import contextlib
import copy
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


def sync_model_config(
    path: Path,
    *,
    provider_name: str,
    prefix: str,
    models: list[ModelInfo],
    base_url: str,
    timeout: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {"changed": False, "added": 0, "removed": 0, "kept": 0, "skipped": [], "path": str(path)}
    try:
        import tomlkit
    except ImportError:
        result["reason"] = "缺少 tomlkit 套件，請執行 pip install tomlkit 後重新載入插件"
        return result
    if not path.is_file():
        result["reason"] = f"找不到 {path}"
        return result

    text = path.read_text(encoding="utf-8")
    try:
        doc = tomlkit.parse(text)
    except Exception as exc:
        result["reason"] = f"model_config.toml 格式錯誤，已放棄同步：{exc}"
        return result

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
            return result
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

    referenced: set[str] = set()
    tasks = doc.get("model_task_config")
    if tasks is not None and hasattr(tasks, "items"):
        for _key, section in tasks.items():
            if hasattr(section, "get"):
                names = section.get("model_list")
                if names:
                    referenced.update(str(name) for name in names)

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
        previous = previous_managed.get(name)
        if previous is None:
            result["added"] += 1
        else:
            # 保留使用者手動調整過的欄位（例如 extra_params、temperature）
            for key, value in previous.items():
                if key in ("model_identifier", "name", "api_provider", "visual"):
                    continue
                # 直接沿用原本的 tomlkit 項目：unwrap 會把 inline table 變成 [models.extra_params] 子表，
                # 導致每次同步都改寫檔案
                with contextlib.suppress(Exception):
                    table[key] = copy.deepcopy(value)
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

    rendered = tomlkit.dumps(doc)
    if rendered == text:
        result["reason"] = "沒有變更"
        return result

    try:
        check = tomlkit.parse(rendered)
        names = [str(item.get("name") or "") for item in check.get("models") or []]
        if len(names) != len(set(names)):
            raise ValueError("模型名稱重複")
    except Exception as exc:
        result["reason"] = f"產生的設定檔驗證失敗，已放棄寫入：{exc}"
        return result

    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{int(time.time() * 1000)}")
    try:
        tmp.write_text(rendered, encoding="utf-8")
        # 同步期間若有人（WebUI 或另一次同步）改過檔案，放棄寫入以免覆蓋對方的修改
        if path.read_text(encoding="utf-8") != text:
            result["reason"] = "model_config.toml 在同步期間被其他地方修改，已放棄寫入。請再同步一次。"
            return result
        _backup(path, text)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    result["changed"] = True
    return result


def _backup(path: Path, text: str) -> None:
    backup_dir = path.parent / "old"
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        (backup_dir / f"{path.stem}_agy_{stamp}.toml").write_text(text, encoding="utf-8")
        for stale in sorted(backup_dir.glob(f"{path.stem}_agy_*.toml"))[:-BACKUP_KEEP]:
            with contextlib.suppress(OSError):
                stale.unlink()
    except OSError:
        logger.warning("備份 model_config.toml 失敗", exc_info=True)


def describe_sync(stats: dict[str, Any]) -> str:
    if not stats.get("changed"):
        return f"模型設定沒有改動：{stats.get('reason') or '沒有變更'}"
    text = f"✅ 模型已同步：新增 {stats.get('added', 0)}、移除 {stats.get('removed', 0)}"
    if stats.get("kept"):
        text += f"、保留（仍被任務使用）{stats['kept']}"
    if stats.get("skipped"):
        text += f"、略過重名 {len(stats['skipped'])}"
    text += "。\nMaiBot 會自動重新載入 model_config.toml，到模型設定把 agy- 開頭的模型分配給任務即可使用。"
    return text
