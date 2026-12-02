"""MaiBot 新版公共模型目錄（host/model_catalog.toml）的同步。"""

from __future__ import annotations

import tomlkit

from agy_provider import sync
from agy_provider.client import ModelInfo

LOCAL = """[inner]
version = "1.17.25"

[model_task_config.replyer]
model_list = ["agy-gemini-3.5-flash-lite", "codex-gpt"]
"""

CATALOG = """[inner]
version = "3.0.0"

[[api_providers]]
name = "Codex"
base_url = "https://example.com"
api_key = ""
client_type = "codex_subscription"

[[api_providers]]
name = "Antigravity"
base_url = "https://daily-cloudcode-pa.googleapis.com"
api_key = ""
client_type = "antigravity"
auth_type = "none"
max_retry = 1
timeout = 300

[[models]]
model_identifier = "gpt"
model_type = "llm"
name = "codex-gpt"
api_provider = "Codex"

[[models]]
model_identifier = "gemini-3.5-flash-lite"
model_type = "llm"
name = "agy-gemini-3.5-flash-lite"
api_provider = "Antigravity"
price_in = 0.8
price_out = 2
cache_price_in = 0.8
send_temperature = true
visual = true
force_stream_mode = false

[models.extra_params]

[[models]]
model_identifier = "gemini-2.5-pro"
model_type = "llm"
name = "agy-gemini-2.5-pro"
api_provider = "Antigravity"
visual = true

[web.services."search"]
adapter = "deepseek"
"""


def _model(model_id: str) -> ModelInfo:
    return ModelInfo(model_id, model_id, True, True, 0, 0, 1.0, "")


def _layout(tmp_path):
    root = tmp_path / "MaiBot"
    (root / "config").mkdir(parents=True)
    (root / "host").mkdir()
    local = root / "config" / "model_config.toml"
    local.write_text(LOCAL, encoding="utf-8")
    catalog = root / "host" / "model_catalog.toml"
    catalog.write_text(CATALOG, encoding="utf-8")
    return local, catalog


def _run(local, catalog, models):
    return sync.sync_model_config(
        local, provider_name="Antigravity", prefix="agy-", models=models, base_url="u", timeout=300, catalog=catalog
    )


def test_find_model_catalog_from_env_and_ancestors(tmp_path, monkeypatch):
    local, catalog = _layout(tmp_path)
    monkeypatch.delenv(sync.CATALOG_ENV, raising=False)
    assert sync.find_model_catalog(local) == catalog.resolve()
    monkeypatch.setenv(sync.CATALOG_ENV, str(catalog))
    assert sync.find_model_catalog(local) == catalog
    monkeypatch.setenv(sync.CATALOG_ENV, str(tmp_path / "missing.toml"))
    assert sync.find_model_catalog(local) is None


def test_find_model_catalog_absent_on_old_maibot(tmp_path, monkeypatch):
    monkeypatch.delenv(sync.CATALOG_ENV, raising=False)
    (tmp_path / "config").mkdir()
    local = tmp_path / "config" / "model_config.toml"
    local.write_text("", encoding="utf-8")
    assert sync.find_model_catalog(local) is None


def test_catalog_sync_adds_new_models_and_keeps_everything_else(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: None)
    local, catalog = _layout(tmp_path)
    stats = _run(local, catalog, [_model("gemini-3.5-flash-lite"), _model("gemini-4-hydrogen-low")])
    assert stats["changed"], stats
    assert stats["added"] == 1 and stats["removed"] == 1
    assert local.read_text(encoding="utf-8") == LOCAL  # 任務設定不動
    doc = tomlkit.parse(catalog.read_text(encoding="utf-8")).unwrap()
    names = [m["name"] for m in doc["models"]]
    assert names == ["codex-gpt", "agy-gemini-3.5-flash-lite", "agy-gemini-4-hydrogen-low"]
    kept = doc["models"][1]
    assert kept["price_in"] == 0.8 and kept["price_out"] == 2  # 使用者改過的價格保留
    assert doc["web"]["services"]["search"]["adapter"] == "deepseek"
    assert list(tmp_path.glob("MaiBot/config/old/model_catalog_agy_*.toml"))
    assert not list(catalog.parent.glob("*.tmp"))

    again = _run(local, catalog, [_model("gemini-3.5-flash-lite"), _model("gemini-4-hydrogen-low")])
    assert not again["changed"] and again["reason"] == "沒有變更"


def test_catalog_sync_keeps_models_referenced_by_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: None)
    local, catalog = _layout(tmp_path)
    stats = _run(local, catalog, [_model("gemini-4-hydrogen-low")])
    assert stats["changed"] and stats["kept"] == 1
    names = [m["name"] for m in tomlkit.parse(catalog.read_text(encoding="utf-8")).unwrap()["models"]]
    assert "agy-gemini-3.5-flash-lite" in names
    assert "agy-gemini-2.5-pro" not in names


def test_catalog_sync_uses_maibot_saver_when_available(tmp_path, monkeypatch):
    local, catalog = _layout(tmp_path)
    calls = []

    def fake_merge(local_data, catalog_data):
        return {**local_data, "api_providers": catalog_data["api_providers"], "models": catalog_data["models"]}

    def fake_save(catalog_path, local_path, submitted, revision):
        calls.append((catalog_path, local_path, submitted, revision))
        return "rev"

    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: (fake_merge, fake_save))
    stats = _run(local, catalog, [_model("gemini-3.5-flash-lite"), _model("gemini-4-hydrogen-low")])
    assert stats["changed"]
    (catalog_path, local_path, submitted, revision) = calls[0]
    assert catalog_path == catalog and local_path == local
    assert "model_task_config" in submitted
    assert "agy-gemini-4-hydrogen-low" in [m["name"] for m in submitted["models"]]
    assert len(revision) == 64
    assert catalog.read_text(encoding="utf-8") == CATALOG  # 實際寫入交給 MaiBot


def test_catalog_sync_reports_maibot_rejection(tmp_path, monkeypatch):
    local, catalog = _layout(tmp_path)

    def fake_save(*_args):
        raise ValueError("任務引用的模型不存在")

    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: (lambda a, b: {**a, **b}, fake_save))
    stats = _run(local, catalog, [_model("gemini-4-hydrogen-low")])
    assert not stats["changed"]
    assert "任務引用的模型不存在" in stats["reason"]


def test_catalog_sync_rejects_unknown_version(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: None)
    local, catalog = _layout(tmp_path)
    catalog.write_text(CATALOG.replace('"3.0.0"', '"4.0.0"'), encoding="utf-8")
    stats = _run(local, catalog, [_model("gemini-4-hydrogen-low")])
    assert not stats["changed"] and "4.0.0" in stats["reason"]


def test_catalog_sync_aborts_when_lock_is_held(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_maibot_catalog_saver", lambda: None)
    local, catalog = _layout(tmp_path)
    with sync._host_lease(catalog.parent / "model-config.lock"):
        stats = _run(local, catalog, [_model("gemini-4-hydrogen-low")])
    assert not stats["changed"] and "正在寫入" in stats["reason"]
    assert catalog.read_text(encoding="utf-8") == CATALOG
