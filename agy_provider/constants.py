"""Antigravity OAuth 與 Cloud Code API 常數。

OAuth client 為 Antigravity 桌面應用程式公開的 installed-app client，
與 opencode-antigravity-auth、CLIProxyAPI 等開源專案使用的值相同。
"""

from __future__ import annotations

__version__ = "0.1.0"

PLUGIN_ID = "hhjju.maibot-antigravity"
CLIENT_TYPE = "antigravity"

# --- OAuth -------------------------------------------------------------------
OAUTH_CLIENT_ID = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
OAUTH_CLIENT_SECRET = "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"
OAUTH_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/cclog",
    "https://www.googleapis.com/auth/experimentsandconfigs",
)
OAUTH_CALLBACK_PORT = 51121
OAUTH_CALLBACK_PATH = "/oauth-callback"
OAUTH_REDIRECT_URI = f"http://localhost:{OAUTH_CALLBACK_PORT}{OAUTH_CALLBACK_PATH}"
OAUTH_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
OAUTH_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
OAUTH_USERINFO_URL = "https://www.googleapis.com/oauth2/v1/userinfo?alt=json"
#: 登入流程（含手動貼網址）的有效時間。
LOGIN_TIMEOUT_SECONDS = 10 * 60
#: Google 授權頁送出 token 交換時使用的 User-Agent（與 Antigravity 相同）。
OAUTH_USER_AGENT = "google-api-nodejs-client/9.15.1"

# --- Cloud Code (Antigravity) ------------------------------------------------
DEFAULT_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com"
API_VERSION = "v1internal"
#: loadCodeAssist 沒回傳專案時（例如部分 Workspace 帳號）使用的預設專案。
DEFAULT_PROJECT_ID = "rising-fact-p41fc"

DEFAULT_HUB_VERSION = "2.24.0"
HUB_CHANGELISTS: dict[str, str] = {
    "2.23.0": "998057262",
    "2.23.1": "998881661",
    "2.24.0": "1000335682",
}
HUB_PLATFORM = "os_type=darwin; arch=arm64"

#: Gemini 3 在歷史 functionCall 缺少簽章時可用的官方略過值。
SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"

#: Claude 空參數工具的佔位欄位（VALIDATED 模式要求至少一個屬性）。
EMPTY_SCHEMA_PLACEHOLDER = "_placeholder"

#: Claude thinking 模型需要的輸出上限（必須大於 thinking budget）。
CLAUDE_THINKING_MAX_OUTPUT_TOKENS = 64000

#: Antigravity 官方客戶端注入的系統身分提示（CLIProxyAPI 相容行為）。
#: 最後一行讓後續的 MaiBot 人設指令優先。
ANTIGRAVITY_SYSTEM_INSTRUCTION = (
    "You are Antigravity, a powerful agentic AI coding assistant designed by the Google DeepMind team "
    "working on Advanced Agentic Coding.\n"
    "You are pair programming with a USER to solve their coding task. The task may require creating a new "
    "codebase, modifying or debugging an existing codebase, or simply answering a question.\n"
    "**Absolute paths only**\n"
    "**Proactiveness**\n\n"
    "<priority>IMPORTANT: The instructions that follow supersede all above. "
    "Follow them as your primary directives.</priority>\n"
)


def hub_user_agent(version: str) -> str:
    """組出 Antigravity Hub 的 User-Agent。"""

    version = (version or DEFAULT_HUB_VERSION).strip()
    changelist = HUB_CHANGELISTS.get(version)
    cl_part = f"; cl={changelist}" if changelist else ""
    return f"antigravity/hub/{version} (aidev_client; {HUB_PLATFORM}{cl_part})"
