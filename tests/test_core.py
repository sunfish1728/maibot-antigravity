import json
import time
from urllib.parse import parse_qs

import httpx
import pytest

from agy_provider import auth, core
from agy_provider.constants import OAUTH_TOKEN_URL
from agy_provider.errors import AgyAuthError, AgyQuotaError, AgyUnsupportedError

SSE_OK = (
    'data: {"response": {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": true}]}}]}}\n\n'
    'data: {"response": {"candidates": [{"content": {"parts": [{"text": "你好"}]}, "finishReason": "STOP"}],'
    ' "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4}}}\n\n'
)

REQUEST = {
    "item_schema_version": 1,
    "context_items": [{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "hi"}]}],
    "model_info": {"model_identifier": "gemini-2.5-flash"},
}


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    p = core.AgyPlugin()
    monkeypatch.setattr(p, "_data_dir", lambda: tmp_path)
    p._fallback_cfg.advanced.jitter_min = 0
    p._fallback_cfg.advanced.jitter_max = 0
    return p


def save_account(plugin, **overrides):
    values = dict(
        email="me@example.com",
        refresh_token="refresh-1",
        access_token="access-1",
        expires_at=time.time() + 3600,
        project_id="proj-1",
    )
    values.update(overrides)
    account = auth.Account(**values)
    plugin.store.save(account)
    return account


def use_transport(plugin, handler):
    plugin._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plugin._http_proxy = ""  # matches the (empty) proxy setting so http_client() reuses it


def sse(text=SSE_OK):
    return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


async def test_unsupported_operation(plugin):
    with pytest.raises(AgyUnsupportedError, match="embedding"):
        await plugin.handle_llm_provider("embedding", {})


async def test_respond_without_account(plugin):
    with pytest.raises(AgyAuthError):
        await plugin.respond(dict(REQUEST))


async def test_respond_end_to_end(plugin):
    save_account(plugin)
    calls = []

    def handler(request):
        calls.append(request)
        return sse()

    use_transport(plugin, handler)
    try:
        response = await plugin.handle_llm_provider("response", dict(REQUEST))
    finally:
        await plugin._close_http()

    assert len(calls) == 1
    sent = calls[0]
    assert sent.url.path.endswith(":streamGenerateContent")
    assert sent.headers["authorization"] == "Bearer access-1"
    assert sent.headers["user-agent"].startswith("antigravity/hub/")
    body = json.loads(sent.content)
    assert body["project"] == "proj-1"
    assert body["model"] == "gemini-2.5-flash"
    assert body["request"]["sessionId"].startswith(plugin._session_prefix)

    assert response["item_schema_version"] == 1
    kinds = [item["item_type"] for item in response["output_items"]]
    assert kinds == ["ReasoningItem", "AssistantMessageItem"]
    assert response["output_items"][1]["parts"][0]["text"] == "你好"
    assert response["usage"]["total_tokens"] == 4


async def test_respond_refreshes_token_after_401(plugin):
    save_account(plugin)
    seen_tokens = []
    refreshes = []

    def handler(request):
        if str(request.url) == OAUTH_TOKEN_URL:
            refreshes.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json={"access_token": "access-2", "expires_in": 3600})
        seen_tokens.append(request.headers["authorization"])
        if len(seen_tokens) == 1:
            return httpx.Response(401, json={"error": {"code": 401, "message": "expired"}})
        return sse()

    use_transport(plugin, handler)
    try:
        response = await plugin.respond(dict(REQUEST))
    finally:
        await plugin._close_http()

    assert seen_tokens == ["Bearer access-1", "Bearer access-2"]
    assert refreshes[0]["refresh_token"] == ["refresh-1"]
    assert response["output_items"][-1]["parts"][0]["text"] == "你好"
    # refreshed token is persisted
    assert plugin.store.load().access_token == "access-2"


async def test_respond_refreshes_expired_token_first(plugin):
    save_account(plugin, access_token="stale", expires_at=time.time() - 5)
    seen_tokens = []

    def handler(request):
        if str(request.url) == OAUTH_TOKEN_URL:
            return httpx.Response(200, json={"access_token": "fresh", "expires_in": 3600})
        seen_tokens.append(request.headers["authorization"])
        return sse()

    use_transport(plugin, handler)
    try:
        await plugin.respond(dict(REQUEST))
    finally:
        await plugin._close_http()
    assert seen_tokens == ["Bearer fresh"]


async def test_respond_quota_error(plugin):
    save_account(plugin)

    def handler(request):
        return httpx.Response(429, json={"error": {"message": "quota", "details": [{"retryDelay": "30s"}]}})

    use_transport(plugin, handler)
    try:
        with pytest.raises(AgyQuotaError, match="gemini-2.5-flash"):
            await plugin.respond(dict(REQUEST))
    finally:
        await plugin._close_http()


async def test_respond_disabled_plugin(plugin):
    plugin._fallback_cfg.plugin.enabled = False
    with pytest.raises(Exception, match="停用"):
        await plugin.respond(dict(REQUEST))


def test_build_config_schema_injects_choices(monkeypatch):
    plain = core.AgyPlugin.build_config_schema()
    assert plain["sections"]["model"]["fields"]["test_model"].get("choices") in (None, [])

    monkeypatch.setattr(core, "_LAST_MODEL_IDS", ["gemini-2.5-flash", "claude-sonnet-4-5"])
    schema = core.AgyPlugin.build_config_schema()
    fields = schema["sections"]["model"]["fields"]
    assert fields["enabled_models"]["choices"] == ["gemini-2.5-flash", "claude-sonnet-4-5"]
    assert fields["enabled_models"]["multiple"] is True
    assert fields["test_model"]["choices"] == ["gemini-2.5-flash", "claude-sonnet-4-5"]
    assert fields["test_model"]["ui_type"] == "select"
