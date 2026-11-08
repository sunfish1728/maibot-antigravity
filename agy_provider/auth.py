"""Google OAuth（PKCE）登入、權杖更新與帳號儲存。

只支援單一帳號：新登入的帳號會直接取代舊帳號。
帳號檔存放在插件資料夾（data/plugins/<id>/account.json），不會進版本控制。
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html
import json
import logging
import os
import secrets
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from .constants import (
    API_VERSION,
    DEFAULT_PROJECT_ID,
    LOGIN_TIMEOUT_SECONDS,
    OAUTH_AUTHORIZE_URL,
    OAUTH_CALLBACK_PATH,
    OAUTH_CALLBACK_PORT,
    OAUTH_CLIENT_ID,
    OAUTH_CLIENT_SECRET,
    OAUTH_REDIRECT_URI,
    OAUTH_REVOKE_URL,
    OAUTH_SCOPES,
    OAUTH_TOKEN_URL,
    OAUTH_USER_AGENT,
    OAUTH_USERINFO_URL,
)
from .errors import AgyAuthError, AgyError

logger = logging.getLogger(__name__)

#: access_token 到期前多少秒就先更新。
REFRESH_MARGIN_SECONDS = 120


# --------------------------------------------------------------------------------------
# 帳號資料
# --------------------------------------------------------------------------------------


@dataclass
class Account:
    email: str = ""
    refresh_token: str = ""
    access_token: str = ""
    expires_at: float = 0.0
    project_id: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def needs_refresh(self) -> bool:
        return not self.access_token or time.time() >= self.expires_at - REFRESH_MARGIN_SECONDS

    @property
    def label(self) -> str:
        return mask_email(self.email) or "（未知帳號）"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Account":
        def _float(value: Any) -> float:
            try:
                return float(value or 0)
            except (TypeError, ValueError):
                return 0.0

        return cls(
            email=str(data.get("email") or ""),
            refresh_token=str(data.get("refresh_token") or ""),
            access_token=str(data.get("access_token") or ""),
            expires_at=_float(data.get("expires_at")),
            project_id=str(data.get("project_id") or ""),
            created_at=_float(data.get("created_at")) or time.time(),
        )


def mask_email(value: str) -> str:
    """a***z@gmail.com 形式，避免在群聊或日誌中露出完整信箱。"""

    value = (value or "").strip()
    if "@" not in value:
        return value
    name, _, domain = value.partition("@")
    if len(name) <= 2:
        masked = name[:1] + "*"
    else:
        masked = f"{name[0]}***{name[-1]}"
    return f"{masked}@{domain}"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """先寫暫存檔再取代，避免寫到一半損毀。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


class AccountStore:
    """單一帳號的讀寫。"""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Account | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("帳號檔讀取失敗（%s），視為未登入", exc)
            return None
        if not isinstance(data, dict):
            return None
        account = Account.from_dict(data)
        return account if account.refresh_token else None

    def save(self, account: Account) -> None:
        atomic_write_json(self.path, account.to_dict())

    def clear(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()


# --------------------------------------------------------------------------------------
# PKCE 與授權網址
# --------------------------------------------------------------------------------------


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def generate_pkce() -> tuple[str, str]:
    """回傳 (verifier, challenge)。"""

    verifier = _b64url(secrets.token_bytes(48))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def build_authorize_url(challenge: str, state: str) -> str:
    params = {
        "client_id": OAUTH_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": OAUTH_REDIRECT_URI,
        "scope": " ".join(OAUTH_SCOPES),
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"{OAUTH_AUTHORIZE_URL}?{urlencode(params)}"


def parse_callback_input(text: str) -> tuple[str, str]:
    """從使用者貼上的轉址網址（或查詢字串）取出 (code, state)。

    只接受完整網址或查詢字串，不接受單獨的授權碼，
    因為少了 state 就無法確認這是本插件發起的登入。
    """

    raw = (text or "").strip().strip("<>\"' ")
    if not raw:
        raise AgyAuthError("沒有收到網址：請貼上瀏覽器網址列中 http://localhost:51121/oauth-callback?... 整串。")
    query = urlparse(raw).query if "://" in raw else raw.lstrip("?")
    params = parse_qs(query)
    if "error" in params:
        raise AgyAuthError(f"Google 拒絕了授權：{params['error'][0]}。請重新按「登入」再試一次。")
    code = (params.get("code") or [""])[0]
    state = (params.get("state") or [""])[0]
    if not code or not state:
        raise AgyAuthError("網址裡找不到 code 與 state：請確認貼的是授權完成後轉址的那一頁網址（整串）。")
    return code, state


# --------------------------------------------------------------------------------------
# 本機回呼伺服器
# --------------------------------------------------------------------------------------

_SUCCESS_HTML = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>MaiBot Agy</title><body style="font-family:sans-serif;text-align:center;padding-top:15vh">
<h2>✅ 已收到授權</h2><p>可以關閉此分頁，回到 MaiBot 查看登入結果。</p></body></html>"""

_FAIL_HTML = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>MaiBot Agy</title><body style="font-family:sans-serif;text-align:center;padding-top:15vh">
<h2>⚠️ 授權沒有完成</h2><p>{reason}</p><p>請回到 MaiBot 重新按「登入」。</p></body></html>"""


class CallbackServer:
    """極簡 HTTP 伺服器，只接收一次 /oauth-callback。"""

    def __init__(self, expected_state: str) -> None:
        self.expected_state = expected_state
        self.result: asyncio.Future[tuple[str, str]] = asyncio.get_running_loop().create_future()
        self._servers: list[asyncio.base_events.Server] = []

    async def start(self) -> None:
        errors: list[str] = []
        for host in ("127.0.0.1", "::1"):
            try:
                server = await asyncio.start_server(self._handle, host=host, port=OAUTH_CALLBACK_PORT)
            except OSError as exc:
                errors.append(f"{host}: {exc}")
                continue
            self._servers.append(server)
        if not self._servers:
            raise AgyError(
                f"無法在本機連接埠 {OAUTH_CALLBACK_PORT} 等待登入回呼（{'; '.join(errors)}）。"
                "可能有其他程式（例如 Antigravity 或另一個登入流程）佔用，關閉後再試；"
                "或改用「貼上轉址後的網址」完成登入。"
            )

    async def close(self) -> None:
        servers, self._servers = self._servers, []
        for server in servers:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=10)
            # 讀掉其餘標頭
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=10)
                if not line or line in (b"\r\n", b"\n"):
                    break
            parts = request_line.decode("latin-1").split()
            target = parts[1] if len(parts) >= 2 else ""
            parsed = urlparse(target)
            if parsed.path != OAUTH_CALLBACK_PATH:
                await self._respond(writer, 404, "Not Found", "text/plain; charset=utf-8")
                return
            # 先比對 state：不是本次登入產生的請求一律忽略，避免其他程式或網頁中斷登入流程
            state = (parse_qs(parsed.query).get("state") or [""])[0]
            if not state or not secrets.compare_digest(state, self.expected_state):
                await self._respond(
                    writer, 400, _FAIL_HTML.format(reason="state 不符，可能是過期的登入連結。"), "text/html; charset=utf-8"
                )
                return
            try:
                code, state = parse_callback_input(f"http://localhost{target}")
            except AgyAuthError as exc:
                await self._respond(
                    writer, 400, _FAIL_HTML.format(reason=html.escape(str(exc))), "text/html; charset=utf-8"
                )
                if not self.result.done():
                    self.result.set_exception(exc)
                return
            await self._respond(writer, 200, _SUCCESS_HTML, "text/html; charset=utf-8")
            if not self.result.done():
                self.result.set_result((code, state))
        except Exception:  # pragma: no cover - 網路異常不影響主流程
            logger.debug("處理登入回呼失敗", exc_info=True)
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, body: str, content_type: str) -> None:
        payload = body.encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "OK")
        head = (
            f"HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\n"
            f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(head + payload)
        await writer.drain()


# --------------------------------------------------------------------------------------
# 登入流程
# --------------------------------------------------------------------------------------


@dataclass
class LoginSession:
    verifier: str
    state: str
    url: str
    started_at: float = field(default_factory=time.time)
    server: CallbackServer | None = None
    browser_opened: bool = False
    server_error: str = ""
    generation: int = 0

    @property
    def expired(self) -> bool:
        return time.time() - self.started_at > LOGIN_TIMEOUT_SECONDS


async def start_login_session(*, open_browser: bool = True) -> LoginSession:
    """產生 PKCE 與授權網址，啟動本機回呼伺服器，並嘗試開啟系統瀏覽器。"""

    verifier, challenge = generate_pkce()
    state = secrets.token_urlsafe(24)
    session = LoginSession(verifier=verifier, state=state, url=build_authorize_url(challenge, state))
    server = CallbackServer(state)
    try:
        await server.start()
        session.server = server
    except AgyError as exc:
        session.server_error = str(exc)
    if open_browser:
        with contextlib.suppress(Exception):
            session.browser_opened = bool(await asyncio.to_thread(webbrowser.open, session.url, 2))
    return session


async def exchange_code(client: Any, code: str, verifier: str) -> dict[str, Any]:
    resp = await client.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": OAUTH_CLIENT_ID,
            "client_secret": OAUTH_CLIENT_SECRET,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": OAUTH_REDIRECT_URI,
            "code_verifier": verifier,
        },
        headers={"User-Agent": OAUTH_USER_AGENT, "Accept": "application/json"},
    )
    if resp.status_code != 200:
        raise AgyAuthError(f"換取權杖失敗（HTTP {resp.status_code}）：{_google_error(resp)}。請重新登入。")
    payload = resp.json()
    if not payload.get("refresh_token"):
        raise AgyAuthError("Google 沒有回傳 refresh_token。請到 Google 帳戶的「第三方存取」移除授權後重新登入。")
    return payload


async def fetch_email(client: Any, access_token: str) -> str:
    try:
        resp = await client.get(
            OAUTH_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}", "User-Agent": OAUTH_USER_AGENT},
        )
        if resp.status_code == 200:
            return str(resp.json().get("email") or "")
    except Exception:  # pragma: no cover - 取不到信箱不影響登入
        logger.debug("取得帳號信箱失敗", exc_info=True)
    return ""


async def discover_project(client: Any, endpoint: str, access_token: str, user_agent: str) -> str:
    """透過 loadCodeAssist 取得帳號的 Cloud Code 專案；失敗時回傳預設專案。"""

    try:
        resp = await client.post(
            f"{endpoint.rstrip('/')}/{API_VERSION}:loadCodeAssist",
            json={"metadata": {"ideType": "ANTIGRAVITY"}},
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
                "User-Agent": user_agent,
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            project = data.get("cloudaicompanionProject")
            if isinstance(project, str) and project:
                return project
            if isinstance(project, dict) and isinstance(project.get("id"), str) and project["id"]:
                return project["id"]
            logger.info("loadCodeAssist 沒有回傳專案，改用預設專案")
        else:
            logger.warning("loadCodeAssist 失敗（HTTP %s），改用預設專案", resp.status_code)
    except Exception as exc:  # pragma: no cover - 網路錯誤時退回預設專案
        logger.warning("loadCodeAssist 發生錯誤（%s），改用預設專案", exc)
    return DEFAULT_PROJECT_ID


async def refresh_access_token(client: Any, account: Account) -> Account:
    resp = await client.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": OAUTH_CLIENT_ID,
            "client_secret": OAUTH_CLIENT_SECRET,
            "refresh_token": account.refresh_token,
            "grant_type": "refresh_token",
        },
        headers={"User-Agent": OAUTH_USER_AGENT, "Accept": "application/json"},
    )
    if resp.status_code != 200:
        detail = _google_error(resp)
        if resp.status_code in (400, 401) and "invalid_grant" in detail:
            raise AgyAuthError("登入已失效（授權被撤銷或過期）。請到設定頁按「登入」，或私聊輸入 /agy login 重新登入。")
        raise AgyAuthError(f"更新存取權杖失敗（HTTP {resp.status_code}）：{detail}")
    payload = resp.json()
    account.access_token = str(payload.get("access_token") or "")
    account.expires_at = time.time() + float(payload.get("expires_in") or 3600)
    if payload.get("refresh_token"):
        account.refresh_token = str(payload["refresh_token"])
    if not account.access_token:
        raise AgyAuthError("Google 沒有回傳新的存取權杖，請重新登入。")
    return account


async def revoke_token(client: Any, token: str) -> bool:
    if not token:
        return False
    try:
        resp = await client.post(OAUTH_REVOKE_URL, data={"token": token}, headers={"User-Agent": OAUTH_USER_AGENT})
        return resp.status_code == 200
    except Exception:  # pragma: no cover - 撤銷失敗只影響遠端，不阻擋本地登出
        logger.warning("撤銷 Google 權杖失敗", exc_info=True)
        return False


async def complete_login(
    client: Any,
    session: LoginSession,
    code: str,
    *,
    endpoint: str,
    user_agent: str,
) -> Account:
    """用授權碼換權杖，查信箱與專案，組成帳號。"""

    tokens = await exchange_code(client, code, session.verifier)
    access_token = str(tokens.get("access_token") or "")
    account = Account(
        refresh_token=str(tokens["refresh_token"]),
        access_token=access_token,
        expires_at=time.time() + float(tokens.get("expires_in") or 3600),
    )
    account.email = await fetch_email(client, access_token)
    account.project_id = await discover_project(client, endpoint, access_token, user_agent)
    return account


def _google_error(resp: Any) -> str:
    try:
        data = resp.json()
    except Exception:
        return str(getattr(resp, "text", ""))[:200]
    if isinstance(data, dict):
        err = data.get("error")
        desc = data.get("error_description")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("status") or err)[:200]
        if err:
            return f"{err}{f'：{desc}' if desc else ''}"[:200]
    return str(data)[:200]
