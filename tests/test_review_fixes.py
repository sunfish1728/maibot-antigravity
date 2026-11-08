"""Codex 審核後修正項目的回歸測試。"""

from __future__ import annotations

import time

import pytest

from agy_provider import auth, convert, sync
from agy_provider.client import ModelInfo
from agy_provider.constants import EMPTY_SCHEMA_PLACEHOLDER
from agy_provider.core import AgyPlugin


def _model(model_id: str) -> ModelInfo:
    return ModelInfo(model_id, model_id, True, True, 0, 0, 1.0, "")


# ---------------------------------------------------------------- convert


def test_ref_is_inlined_from_defs():
    schema = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/Item"}},
        "$defs": {"Item": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}},
    }
    cleaned = convert.clean_schema(schema)
    assert cleaned["properties"]["item"]["properties"]["id"]["type"] == "integer"
    assert cleaned["properties"]["item"]["required"] == ["id"]
    assert "$defs" not in cleaned


def test_recursive_ref_terminates():
    schema = {
        "type": "object",
        "properties": {"node": {"$ref": "#/$defs/Node"}},
        "$defs": {"Node": {"type": "object", "properties": {"child": {"$ref": "#/$defs/Node"}}}},
    }
    cleaned = convert.clean_schema(schema)  # 不能無限遞迴
    assert cleaned["properties"]["node"]["type"] == "object"


def test_numeric_enum_kept_as_type_with_description():
    cleaned = convert.clean_schema({"type": "integer", "enum": [1, 2]})
    assert cleaned["type"] == "integer"
    assert "enum" not in cleaned
    assert "1" in cleaned["description"] and "2" in cleaned["description"]


def test_string_enum_unchanged():
    assert convert.clean_schema({"enum": ["a", "b"]}) == {"enum": ["a", "b"], "type": "string"}


def test_tool_name_collision_gets_unique_names():
    tools, name_map, _ = convert.build_tools(
        [{"name": "a.b", "parameters": {}}, {"name": "a_b", "parameters": {}}], claude=False
    )
    names = [d["name"] for d in tools[0]["functionDeclarations"]]
    assert len(set(names)) == 2
    assert sorted(name_map.values()) == ["a.b", "a_b"]


def test_claude_placeholder_stripped_from_tool_call_args():
    request = {
        "model_info": {"model_identifier": "claude-sonnet-4-6"},
        "message_list": [{"role": "user", "content": "ping"}],
        "tool_options": [{"name": "ping", "description": "", "parameters": {}}],
    }
    built = convert.build_request(request, project="p", options=convert.BuildOptions(inject_identity=False))
    assert built.placeholder_tools == {"ping"}
    collector = convert.ResponseCollector(built.tool_name_map, built.placeholder_tools)
    collector.feed(
        {"candidates": [{"content": {"parts": [{"functionCall": {"name": "ping", "args": {EMPTY_SCHEMA_PLACEHOLDER: True}}}]}}]}
    )
    assert collector.result().tool_calls[0].args == {}


def test_https_image_url_leaves_text_marker():
    parts = convert._parts_to_gemini([{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}])
    assert parts and "https://example.com/a.png" in parts[0]["text"]


# ---------------------------------------------------------------- sync


def _write_config(tmp_path, body: str):
    path = tmp_path / "model_config.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_sync_keeps_unprefixed_models_under_same_provider(tmp_path):
    path = _write_config(
        tmp_path,
        '[[api_providers]]\nname = "Antigravity"\nclient_type = "antigravity"\n\n'
        '[[models]]\nname = "my-manual"\nmodel_identifier = "gemini-x"\napi_provider = "Antigravity"\n',
    )
    stats = sync.sync_model_config(
        path, provider_name="Antigravity", prefix="agy-", models=[_model("gemini-3-flash")], base_url="u", timeout=1
    )
    assert stats["changed"]
    text = path.read_text(encoding="utf-8")
    assert 'name = "my-manual"' in text
    assert 'name = "agy-gemini-3-flash"' in text


def test_sync_aborts_when_file_changed_during_sync(tmp_path, monkeypatch):
    path = _write_config(tmp_path, "")
    real_read = type(path).read_text
    calls = {"n": 0}

    def read_text(self, *args, **kwargs):
        # 第二次讀原檔（寫入前的檢查）時，模擬使用者剛在 WebUI 改了檔案
        text = real_read(self, *args, **kwargs)
        if self == path:
            calls["n"] += 1
            if calls["n"] >= 2:
                return text + "\n# 被別人改了\n"
        return text

    monkeypatch.setattr(type(path), "read_text", read_text)
    stats = sync.sync_model_config(
        path, provider_name="Antigravity", prefix="agy-", models=[_model("gemini-3-flash")], base_url="u", timeout=1
    )
    assert not stats["changed"]
    assert "修改" in stats["reason"]
    assert not list(tmp_path.glob("*.tmp-*"))


# ---------------------------------------------------------------- core


def _plugin(tmp_path, monkeypatch) -> AgyPlugin:
    plugin = AgyPlugin()
    monkeypatch.setattr(plugin, "_data_dir", lambda: tmp_path)
    return plugin


async def test_cancelled_login_does_not_resurrect_account(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch)
    session = auth.LoginSession(verifier="v", state="s", url="u", generation=1)
    plugin._login_gen = 1
    plugin._login = session

    async def fake_complete(client, sess, code, **kwargs):
        # 換權杖期間使用者按下登出
        plugin._login_gen += 1
        return auth.Account(email="a@example.com", refresh_token="r", access_token="t", expires_at=time.time() + 3600)

    monkeypatch.setattr(auth, "complete_login", fake_complete)

    async def fake_http():
        return object()

    monkeypatch.setattr(plugin, "http_client", fake_http)
    message = await plugin._finish_login(session, "code", "")
    assert "取消" in message
    assert plugin.store.load() is None


async def test_relogin_same_account_does_not_revoke(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch)
    plugin._fallback_cfg.basic.auto_sync_after_login = False
    plugin.store.save(auth.Account(email="a@example.com", refresh_token="old", access_token="t", expires_at=time.time() + 3600))
    session = auth.LoginSession(verifier="v", state="s", url="u", generation=1)
    plugin._login_gen = 1
    plugin._login = session
    revoked: list[str] = []

    async def fake_complete(client, sess, code, **kwargs):
        return auth.Account(email="A@example.com", refresh_token="new", access_token="t2", expires_at=time.time() + 3600)

    async def fake_revoke(client, token):
        revoked.append(token)
        return True

    async def fake_http():
        return object()

    monkeypatch.setattr(auth, "complete_login", fake_complete)
    monkeypatch.setattr(auth, "revoke_token", fake_revoke)
    monkeypatch.setattr(plugin, "http_client", fake_http)
    message = await plugin._finish_login(session, "code", "")
    assert "成功" in message
    assert revoked == []
    assert plugin.store.load().refresh_token == "new"


async def test_concurrent_401_refreshes_once(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch)
    plugin.store.save(auth.Account(email="a@example.com", refresh_token="r", access_token="old", expires_at=time.time() + 3600, project_id="p"))
    refreshes = {"n": 0}

    async def fake_refresh(client, account):
        refreshes["n"] += 1
        account.access_token = f"new{refreshes['n']}"
        account.expires_at = time.time() + 3600
        return account

    async def fake_http():
        return object()

    monkeypatch.setattr(auth, "refresh_access_token", fake_refresh)
    monkeypatch.setattr(plugin, "http_client", fake_http)
    first = await plugin.access_token(stale_token="old")
    second = await plugin.access_token(stale_token="old")
    assert refreshes["n"] == 1
    assert first == second == ("new1", "p")


@pytest.mark.parametrize("value", ["", "x"])
def test_unique_name_helper(value):
    assert convert._unique_name(value, set()) == value


# ---------------------------------------------------------------- auto sync


async def test_on_load_syncs_models_when_logged_in(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch)
    plugin.store.save(auth.Account(email="a@example.com", refresh_token="r", access_token="t", expires_at=time.time() + 3600))
    calls: list[int] = []

    async def fake_sync():
        calls.append(1)
        return {"changed": True}

    monkeypatch.setattr(plugin, "sync_models", fake_sync)
    task = plugin._schedule_auto_sync("載入")
    assert task is not None
    await task
    assert calls == [1]


def test_auto_sync_skipped_when_logged_out_or_disabled(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch)
    assert plugin._schedule_auto_sync("載入") is None
    plugin.store.save(auth.Account(email="a@example.com", refresh_token="r", access_token="t", expires_at=time.time() + 3600))
    plugin._fallback_cfg.basic.auto_sync_after_login = False
    assert plugin._schedule_auto_sync("載入") is None
