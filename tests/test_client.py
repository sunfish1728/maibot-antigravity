import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from agy_provider import client
from agy_provider.client import HttpStatusError, Pacer, explain_http_error, normalize_models, retry_after_seconds
from agy_provider.errors import AgyAuthError, AgyError, AgyQuotaError


# ---------------------------------------------------------------- normalize_models


def test_normalize_models_dict_shape():
    payload = {
        "models": {
            "gemini-2.5-flash": {
                "displayName": "Gemini 2.5 Flash",
                "supportsImages": True,
                "supportsThinking": True,
                "maxTokens": 1000,
                "maxOutputTokens": 500,
                "quotaInfo": {"remainingFraction": 0.4, "resetTime": "2030-01-01T00:00:00Z"},
            },
            "claude-sonnet-4-5": {"supportsImages": False, "quotaInfo": {"resetTime": "x"}},
            "gemini-2.5-flash-image": {},
            "gemini-old-disabled": {},
            "gemini-hidden": {"selectable": False},
            "gemini-off": {"disabled": True},
            "chat_20706": {},
            "gpt-oss-120b": {},
        }
    }
    models = {m.model_id: m for m in normalize_models(payload)}
    assert sorted(models) == ["claude-sonnet-4-5", "gemini-2.5-flash", "gpt-oss-120b"]
    flash = models["gemini-2.5-flash"]
    assert flash.display_name == "Gemini 2.5 Flash"
    assert flash.supports_images and flash.supports_thinking
    assert flash.remaining_fraction == 0.4
    assert flash.reset_time == "2030-01-01T00:00:00Z"
    claude = models["claude-sonnet-4-5"]
    assert claude.supports_images is False
    # quotaInfo present but remainingFraction omitted (proto3 zero) -> exhausted
    assert claude.remaining_fraction == 0.0
    # no quotaInfo at all -> unknown
    assert models["gpt-oss-120b"].remaining_fraction is None


def test_normalize_models_list_shape():
    payload = {
        "models": [
            {"name": "models/gemini-3-pro", "quotaInfo": {"remainingFraction": 1}},
            {"id": "gemini-3-pro"},  # duplicate
            {"model": "imagen-4"},
            {"modelName": "claude-opus-4-thinking"},
            "garbage",
        ]
    }
    ids = [m.model_id for m in normalize_models(payload)]
    assert ids == ["claude-opus-4-thinking", "gemini-3-pro"]


# ---------------------------------------------------------------- retry / errors


def error_body(details):
    return json.dumps({"error": {"code": 429, "message": "quota", "details": details}})


def test_retry_after_seconds_variants():
    assert retry_after_seconds(error_body([{"retryDelay": "3.5s"}])) == pytest.approx(3.5)
    assert retry_after_seconds(error_body([{"metadata": {"quotaResetDelay": "1h2m"}}])) == pytest.approx(3720)
    stamp = (datetime.now(timezone.utc) + timedelta(seconds=600)).isoformat().replace("+00:00", "Z")
    seconds = retry_after_seconds(error_body([{"metadata": {"quotaResetTimeStamp": stamp}}]))
    assert 590 <= seconds <= 600
    assert retry_after_seconds("not json") is None
    assert retry_after_seconds(error_body([])) is None


def test_explain_http_error_mapping():
    assert isinstance(explain_http_error(HttpStatusError(401, "")), AgyAuthError)

    quota = explain_http_error(HttpStatusError(429, error_body([{"retryDelay": "90s"}])), "gemini-x")
    assert isinstance(quota, AgyQuotaError)
    assert "gemini-x" in str(quota) and "1 分鐘" in str(quota)

    tos = explain_http_error(HttpStatusError(403, json.dumps({"error": {"message": "Terms of Service violation"}})))
    assert isinstance(tos, AgyAuthError) and "服務條款" in str(tos)
    forbidden = explain_http_error(HttpStatusError(403, json.dumps({"error": {"message": "nope"}})))
    assert isinstance(forbidden, AgyAuthError) and "403" in str(forbidden)

    version = explain_http_error(HttpStatusError(400, json.dumps({"error": {"message": "Please update client version"}})))
    assert type(version) is AgyError and "Hub 版本號" in str(version)
    bad = explain_http_error(HttpStatusError(400, "bad"))
    assert "HTTP 400" in str(bad)

    server = explain_http_error(HttpStatusError(503, "oops"))
    assert type(server) is AgyError and "HTTP 503" in str(server)
    assert "HTTP 404" in str(explain_http_error(HttpStatusError(404, "")))


# ---------------------------------------------------------------- stream_generate


SSE_BODY = (
    'data: {"response": {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}}\n\n'
    'data: {"response": {"candidates": [{"content": {"parts": [{"text": " there"}]}, "finishReason": "STOP"}],'
    ' "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6}}}\n\n'
)


async def test_stream_generate_sse():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["accept"] = request.headers["accept"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text=SSE_BODY, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await client.stream_generate(
            http, endpoint="https://example.test/", token="tok", user_agent="ua", body={"x": 1}, tool_name_map={}
        )
    assert result.text == "Hi there"
    assert result.finish_reason == "STOP"
    assert result.usage["total_tokens"] == 6
    assert seen["url"] == "https://example.test/v1internal:streamGenerateContent?alt=sse"
    assert seen["auth"] == "Bearer tok"
    assert seen["accept"] == "text/event-stream"
    assert seen["body"] == {"x": 1}


async def test_stream_generate_plain_json_fallback():
    payload = {"response": {"candidates": [{"content": {"parts": [{"text": "json"}]}}]}}

    def handler(request):
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await client.stream_generate(
            http, endpoint="https://example.test", token="t", user_agent="ua", body={}, tool_name_map={}
        )
    assert result.text == "json"


async def test_stream_generate_non_200_raises():
    def handler(request):
        return httpx.Response(429, text='{"error": {"message": "slow down"}}')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(HttpStatusError) as info:
            await client.stream_generate(
                http, endpoint="https://example.test", token="t", user_agent="ua", body={}, tool_name_map={}
            )
    assert info.value.status == 429
    assert "slow down" in info.value.body


async def test_fetch_available_models():
    def handler(request):
        assert request.url.path.endswith(":fetchAvailableModels")
        assert json.loads(request.content) == {"project": "p"}
        return httpx.Response(200, json={"models": {"gemini-2.5-flash": {}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        models = await client.fetch_available_models(
            http, endpoint="https://example.test", token="t", user_agent="ua", project="p"
        )
    assert [m.model_id for m in models] == ["gemini-2.5-flash"]


# ---------------------------------------------------------------- Pacer


async def test_pacer_limit_one_serializes():
    pacer = Pacer()
    pacer.configure(1)
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with pacer.slot():
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(5)))
    assert peak == 1


async def test_pacer_limit_two_allows_parallel():
    pacer = Pacer()
    pacer.configure(2)
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with pacer.slot():
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(4)))
    assert peak == 2


async def test_jitter_zero_does_not_sleep():
    await asyncio.wait_for(Pacer.jitter(0, 0), timeout=0.1)


def test_human_duration():
    assert client.human_duration(30) == "30 秒"
    assert client.human_duration(120) == "2 分鐘"
    assert client.human_duration(3600) == "1 小時"
    assert client.human_duration(3720) == "1 小時 2 分鐘"
