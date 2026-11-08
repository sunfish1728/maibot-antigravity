"""指令解析與顯示文字。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .auth import Account
from .client import ModelInfo, human_duration, parse_time

HELP_TEXT = (
    "MaiBot Agy（反重力額度）\n"
    "所有人：\n"
    "/agy models        查看可用模型與額度\n"
    "管理員（operator）：\n"
    "/agy login         開始登入 Google 帳號（只能私聊）\n"
    "/agy login <網址>  瀏覽器不在本機時，貼上轉址後的網址完成登入\n"
    "/agy status        帳號、權杖與額度狀態\n"
    "/agy sync          同步模型到 model_config.toml\n"
    "/agy test          用測試模型實際跑一次（會消耗額度）\n"
    "/agy logout        登出並撤銷授權\n"
    "也可以直接在 WebUI 的插件設定頁按按鈕操作。\n"
    "⚠️ 以第三方方式使用 Antigravity 可能違反 Google 服務條款，請使用副帳號。"
)

RISK_NOTICE = (
    "⚠️ 提醒：用非官方客戶端使用 Antigravity 額度可能違反 Google 服務條款，"
    "已有帳號被停用的案例。請使用不重要的副帳號。"
)


def parse_command(kwargs: dict[str, Any]) -> tuple[str, str]:
    matched = kwargs.get("matched_groups")
    if isinstance(matched, dict) and matched.get("action"):
        return str(matched.get("action") or "").strip().lower(), str(matched.get("arg") or "").strip()
    if isinstance(matched, (list, tuple)) and matched and matched[0]:
        arg = str(matched[1] or "").strip() if len(matched) > 1 else ""
        return str(matched[0]).strip().lower(), arg
    text = str(kwargs.get("raw_message") or kwargs.get("plain_text") or kwargs.get("text") or "").strip()
    parts = text.split(maxsplit=2)
    return (parts[1].lower() if len(parts) > 1 else ""), (parts[2] if len(parts) > 2 else "")


def chat_kind(kwargs: dict[str, Any]) -> str:
    """回傳 "private" / "group" / "unknown"。盡量從 Host 傳入的訊息資訊判斷。"""

    candidates: list[Any] = [kwargs, kwargs.get("message"), kwargs.get("chat_stream")]
    message = kwargs.get("message")
    if isinstance(message, dict):
        candidates.append(message.get("message_info"))
        candidates.append(message.get("message_base_info"))
    for item in candidates:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if not isinstance(item, dict):
            continue
        if item.get("is_group_message") is True:
            return "group"
        if item.get("is_private_message") is True:
            return "private"
        group = item.get("group_info")
        if isinstance(group, dict) and group.get("group_id"):
            return "group"
        if item.get("group_id"):
            return "group"
    return "unknown"


def format_reset(reset_time: str) -> str:
    when = parse_time(reset_time) if reset_time else None
    if when is None:
        return ""
    seconds = (when - datetime.now(timezone.utc)).total_seconds()
    local = when.astimezone().strftime("%m/%d %H:%M")
    return f"{local} 重置（約 {human_duration(seconds)}後）" if seconds > 0 else f"{local} 已重置"


def format_quota(model: ModelInfo) -> str:
    if model.remaining_fraction is None:
        return "額度未知"
    text = f"剩 {round(model.remaining_fraction * 100)}%"
    reset = format_reset(model.reset_time)
    return f"{text}，{reset}" if reset and model.remaining_fraction < 1 else text


def models_text(models: list[ModelInfo], prefix: str) -> str:
    if not models:
        return "還沒有模型清單：請先登入，或請管理員執行 /agy sync。"
    lines = ["可用模型（model_config 中的名稱 → 額度）："]
    for model in models[:40]:
        tags = []
        if model.supports_images:
            tags.append("識圖")
        if model.supports_thinking:
            tags.append("思考")
        tag_text = f"［{'、'.join(tags)}］" if tags else ""
        lines.append(f"• {prefix}{model.model_id}{tag_text}：{format_quota(model)}")
    return "\n".join(lines)


def status_text(account: Account | None, models: list[ModelInfo] | None, *, error: str = "") -> str:
    if account is None:
        return "尚未登入。到設定頁按「登入 Google 帳號」，或私聊 Bot 輸入 /agy login。\n" + RISK_NOTICE
    lines = [f"✅ 已登入：{account.label}", f"專案：{account.project_id or '（自動）'}"]
    if account.expires_at:
        remaining = int(account.expires_at - datetime.now().timestamp())
        lines.append("存取權杖：" + ("已過期（下次請求自動更新）" if remaining <= 0 else f"約 {remaining // 60} 分鐘後更新"))
    if error:
        lines.append(f"⚠️ {error}")
    elif models:
        lowest = sorted(
            (m for m in models if m.remaining_fraction is not None), key=lambda m: m.remaining_fraction or 0
        )[:5]
        if lowest:
            lines.append("額度（剩餘最少的前 5 個）：")
            lines.extend(f"• {m.model_id}：{format_quota(m)}" for m in lowest)
    return "\n".join(lines)


def pick_test_model(models: list[ModelInfo], configured: str) -> str:
    if configured.strip():
        return configured.strip()
    usable = [m for m in models if m.remaining_fraction is None or m.remaining_fraction > 0]
    for keyword in ("flash", "gemini"):
        for model in usable:
            if keyword in model.model_id and "claude" not in model.model_id:
                return model.model_id
    return usable[0].model_id if usable else ""
