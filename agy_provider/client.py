"""Antigravity Cloud Code API 呼叫：生成內容（SSE）、模型與額度查詢、錯誤轉換。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from .constants import API_VERSION
from .convert import GenerationResult, ResponseCollector, parse_sse_line
from .errors import AgyAuthError, AgyError, AgyQuotaError

logger = logging.getLogger(__name__)


class HttpStatusError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


@dataclass
class ModelInfo:
    model_id: str
    display_name: str
    supports_images: bool
    supports_thinking: bool
    max_tokens: int
    max_output_tokens: int
    remaining_fraction: float | None
    reset_time: str


# --------------------------------------------------------------------------------------
# 擬人節奏：併發上限 + 隨機延遲
# --------------------------------------------------------------------------------------


class Pacer:
    def __init__(self) -> None:
        self._limit = 0
        self._semaphore: asyncio.Semaphore | None = None

    def configure(self, limit: int) -> None:
        limit = max(1, int(limit))
        if limit != self._limit or self._semaphore is None:
            self._limit = limit
            self._semaphore = asyncio.Semaphore(limit)

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """取得一個請求名額；每個請求釋放自己拿到的那個 semaphore，設定中途變更也不會錯放。"""

        if self._semaphore is None:
            self.configure(1)
        semaphore = self._semaphore
        assert semaphore is not None
        async with semaphore:
            yield

    @staticmethod
    async def jitter(low: float, high: float) -> None:
        low, high = max(0.0, float(low)), max(0.0, float(high))
        if high < low:
            low, high = high, low
        if high > 0:
            await asyncio.sleep(random.uniform(low, high))


# --------------------------------------------------------------------------------------
# 錯誤訊息
# --------------------------------------------------------------------------------------


def _error_payload(body: str) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    if isinstance(data, list) and data:
        data = data[0]
    err = data.get("error") if isinstance(data, dict) else None
    return err if isinstance(err, dict) else {}


def _parse_duration(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    total = 0.0
    matched = False
    for amount, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s)", value):
        matched = True
        number = float(amount)
        total += {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit] * number
    return total if matched else None


def retry_after_seconds(body: str) -> float | None:
    err = _error_payload(body)
    for detail in err.get("details") or []:
        if not isinstance(detail, dict):
            continue
        if "retryDelay" in detail:
            seconds = _parse_duration(detail.get("retryDelay"))
            if seconds is not None:
                return seconds
        metadata = detail.get("metadata")
        if isinstance(metadata, dict):
            if "quotaResetDelay" in metadata:
                seconds = _parse_duration(metadata.get("quotaResetDelay"))
                if seconds is not None:
                    return seconds
            stamp = metadata.get("quotaResetTimeStamp")
            if isinstance(stamp, str):
                when = parse_time(stamp)
                if when is not None:
                    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    return None


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def human_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f"{seconds} 秒"
    minutes, _ = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} 分鐘"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小時 {minutes} 分鐘" if minutes else f"{hours} 小時"


def explain_http_error(exc: HttpStatusError, model: str = "") -> AgyError:
    err = _error_payload(exc.body)
    message = str(err.get("message") or exc.body or "").strip()[:300]
    target = f"模型 {model} " if model else ""
    if exc.status == 401:
        return AgyAuthError("存取權杖無效。請到設定頁按「登入」或私聊輸入 /agy login 重新登入。")
    if exc.status == 429:
        wait = retry_after_seconds(exc.body)
        when = f"，約 {human_duration(wait)}後重置" if wait is not None else ""
        return AgyQuotaError(f"Antigravity {target}額度用完或被限流{when}。MaiBot 會改用下一個模型。")
    if exc.status == 403:
        lowered = message.lower()
        if "terms of service" in lowered or "violation" in lowered or "suspend" in lowered:
            return AgyAuthError(
                f"Google 拒絕存取，帳號可能因違反服務條款被停用：{message}。請停止使用此帳號，必要時向 Google 申訴。"
            )
        return AgyAuthError(f"Google 拒絕存取（HTTP 403）：{message}。可能是帳號沒有 Antigravity 權限，或需要重新登入。")
    if exc.status == 404:
        return AgyError(f"找不到{target or '指定的資源'}（HTTP 404）：{message}。請用 /agy models 確認模型 ID。")
    if exc.status == 400:
        if "version" in message.lower() and ("update" in message.lower() or "upgrade" in message.lower()):
            return AgyError(f"Antigravity 要求更新客戶端版本：{message}。請在進階設定調高「Hub 版本號」。")
        return AgyError(f"請求格式被拒絕（HTTP 400）：{message}")
    if exc.status >= 500:
        return AgyError(f"Antigravity 伺服器暫時錯誤（HTTP {exc.status}）：{message}。MaiBot 會改用下一個模型。")
    return AgyError(f"Antigravity 請求失敗（HTTP {exc.status}）：{message}")


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------


def _headers(token: str, user_agent: str, *, sse: bool = False) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": user_agent,
    }
    if sse:
        headers["Accept"] = "text/event-stream"
    return headers


async def stream_generate(
    client: Any,
    *,
    endpoint: str,
    token: str,
    user_agent: str,
    body: dict[str, Any],
    tool_name_map: dict[str, str],
    placeholder_tools: set[str] | None = None,
) -> GenerationResult:
    url = f"{endpoint.rstrip('/')}/{API_VERSION}:streamGenerateContent?alt=sse"
    collector = ResponseCollector(tool_name_map, placeholder_tools)
    async with client.stream("POST", url, json=body, headers=_headers(token, user_agent, sse=True)) as resp:
        if resp.status_code != 200:
            raw = (await resp.aread()).decode("utf-8", "replace")
            raise HttpStatusError(resp.status_code, raw)
        content_type = str(resp.headers.get("content-type") or "")
        if "event-stream" in content_type:
            async for line in resp.aiter_lines():
                event = parse_sse_line(line)
                if event is not None:
                    collector.feed(event)
        else:
            raw = (await resp.aread()).decode("utf-8", "replace")
            fed = False
            for line in raw.splitlines():
                event = parse_sse_line(line)
                if event is not None:
                    collector.feed(event)
                    fed = True
            if not fed:
                try:
                    collector.feed(json.loads(raw))
                except ValueError as exc:
                    raise AgyError(f"無法解析 Antigravity 回應：{raw[:200]}") from exc
    return collector.result()


async def fetch_available_models(
    client: Any, *, endpoint: str, token: str, user_agent: str, project: str
) -> list[ModelInfo]:
    url = f"{endpoint.rstrip('/')}/{API_VERSION}:fetchAvailableModels"
    resp = await client.post(url, json={"project": project} if project else {}, headers=_headers(token, user_agent))
    if resp.status_code != 200:
        raise HttpStatusError(resp.status_code, resp.text)
    return normalize_models(resp.json())


_CHAT_MODEL = re.compile(r"^(gemini-|claude-|gpt-oss-)")
_EXCLUDED_MODEL = re.compile(r"image|imagen|-(disabled|tiered)$")


def normalize_models(payload: Any) -> list[ModelInfo]:
    """把 fetchAvailableModels 的結果整理成可聊天模型清單（排除影像、停用模型）。"""

    raw = payload.get("models") if isinstance(payload, dict) else payload
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        entries = [(str(key), value) for key, value in raw.items() if isinstance(value, dict)]
    elif isinstance(raw, list):
        for value in raw:
            if isinstance(value, dict):
                key = str(value.get("id") or value.get("model") or value.get("modelName") or value.get("name") or "")
                entries.append((key.split("/")[-1], value))
    result: list[ModelInfo] = []
    seen: set[str] = set()
    for model_id, value in entries:
        if not model_id or model_id in seen:
            continue
        if not _CHAT_MODEL.match(model_id) or _EXCLUDED_MODEL.search(model_id):
            continue
        if value.get("disabled") or value.get("selectable") is False:
            continue
        seen.add(model_id)
        quota = value.get("quotaInfo") if isinstance(value.get("quotaInfo"), dict) else {}
        fraction = quota.get("remainingFraction")
        result.append(
            ModelInfo(
                model_id=model_id,
                display_name=str(value.get("displayName") or model_id),
                supports_images=value.get("supportsImages") is not False,
                supports_thinking=bool(value.get("supportsThinking")),
                max_tokens=int(value.get("maxTokens") or 0),
                max_output_tokens=int(value.get("maxOutputTokens") or 0),
                # proto3 會省略 0 值：有 quotaInfo 卻沒有 remainingFraction 代表已用完
                remaining_fraction=(
                    min(1.0, max(0.0, float(fraction)))
                    if isinstance(fraction, (int, float))
                    else (0.0 if quota else None)
                ),
                reset_time=str(quota.get("resetTime") or ""),
            )
        )
    result.sort(key=lambda m: m.model_id)
    return result
