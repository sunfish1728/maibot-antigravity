import time

from agy_provider import commands
from agy_provider.auth import Account
from agy_provider.client import ModelInfo


def model(model_id, fraction=1.0, reset="", images=True, thinking=False):
    return ModelInfo(model_id, model_id, images, thinking, 0, 0, fraction, reset)


def test_parse_command_variants():
    assert commands.parse_command({"matched_groups": {"action": "Login", "arg": " http://x "}}) == ("login", "http://x")
    assert commands.parse_command({"matched_groups": {"action": "status"}}) == ("status", "")
    assert commands.parse_command({"matched_groups": ["sync", None]}) == ("sync", "")
    assert commands.parse_command({"matched_groups": ("login", "url")}) == ("login", "url")
    assert commands.parse_command({"raw_message": "/agy login http://a b"}) == ("login", "http://a b")
    assert commands.parse_command({"plain_text": "/agy MODELS"}) == ("models", "")
    assert commands.parse_command({"matched_groups": {}, "text": "/agy"}) == ("", "")


class Dumpable:
    def __init__(self, data):
        self._data = data

    def model_dump(self):
        return self._data


def test_chat_kind_detection():
    assert commands.chat_kind({"is_group_message": True}) == "group"
    assert commands.chat_kind({"message": {"message_info": {"group_info": {"group_id": "123"}}}}) == "group"
    assert commands.chat_kind({"chat_stream": {"group_id": "9"}}) == "group"
    assert commands.chat_kind({"message": {"is_private_message": True}}) == "private"
    assert commands.chat_kind({"chat_stream": Dumpable({"group_info": {"group_id": "1"}})}) == "group"
    assert commands.chat_kind({"message": {"message_info": {"group_info": None}}}) == "unknown"
    assert commands.chat_kind({}) == "unknown"


def test_pick_test_model():
    models = [
        model("claude-sonnet-4-5"),
        model("gemini-2.5-flash", fraction=0.0),
        model("gemini-2.5-pro"),
        model("gemini-3-flash"),
    ]
    assert commands.pick_test_model(models, "") == "gemini-3-flash"
    assert commands.pick_test_model(models, " custom ") == "custom"
    assert commands.pick_test_model([model("claude-x"), model("gemini-2.5-pro")], "") == "gemini-2.5-pro"
    assert commands.pick_test_model([model("claude-x")], "") == "claude-x"
    assert commands.pick_test_model([model("gemini-flash", fraction=0)], "") == ""


def test_models_text():
    assert "還沒有模型清單" in commands.models_text([], "agy-")
    text = commands.models_text(
        [model("gemini-3-pro", fraction=0.25, reset="2099-01-01T00:00:00Z", thinking=True), model("x", fraction=None)],
        "agy-",
    )
    assert "agy-gemini-3-pro" in text
    assert "識圖" in text and "思考" in text
    assert "剩 25%" in text and "重置" in text
    assert "額度未知" in text


def test_status_text():
    assert "尚未登入" in commands.status_text(None, None)
    account = Account(email="alice@gmail.com", refresh_token="r", access_token="t", expires_at=time.time() + 1800)
    text = commands.status_text(account, [model("a", fraction=0.1), model("b", fraction=0.9)])
    assert "a***e@gmail.com" in text
    assert "分鐘後更新" in text
    assert text.index("• a") < text.index("• b")
    assert "⚠️ boom" in commands.status_text(account, [], error="boom")
    expired = Account(refresh_token="r", expires_at=time.time() - 10)
    assert "已過期" in commands.status_text(expired, [])
