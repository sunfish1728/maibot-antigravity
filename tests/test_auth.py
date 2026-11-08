import base64
import hashlib
import json
import socket
import time
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from agy_provider import auth
from agy_provider.constants import OAUTH_CALLBACK_PORT, OAUTH_CLIENT_ID, OAUTH_REDIRECT_URI, OAUTH_TOKEN_URL
from agy_provider.errors import AgyAuthError


def test_generate_pkce_challenge_matches_verifier():
    verifier, challenge = auth.generate_pkce()
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode()
    assert challenge == expected
    assert "=" not in verifier and 43 <= len(verifier) <= 128


def test_build_authorize_url():
    url = auth.build_authorize_url("CHAL", "STATE")
    params = parse_qs(urlparse(url).query)
    assert params["client_id"] == [OAUTH_CLIENT_ID]
    assert params["code_challenge"] == ["CHAL"]
    assert params["code_challenge_method"] == ["S256"]
    assert params["access_type"] == ["offline"]
    assert params["prompt"] == ["consent"]
    assert params["redirect_uri"] == [OAUTH_REDIRECT_URI]
    assert params["state"] == ["STATE"]
    assert params["response_type"] == ["code"]


def test_parse_callback_input():
    assert auth.parse_callback_input("http://localhost:51121/oauth-callback?code=abc&state=xyz") == ("abc", "xyz")
    assert auth.parse_callback_input("  <http://localhost:51121/oauth-callback?state=s&code=c>  ") == ("c", "s")
    assert auth.parse_callback_input("?code=abc&state=xyz") == ("abc", "xyz")
    assert auth.parse_callback_input("code=abc&state=xyz") == ("abc", "xyz")
    with pytest.raises(AgyAuthError, match="access_denied"):
        auth.parse_callback_input("http://localhost/oauth-callback?error=access_denied&state=x")
    with pytest.raises(AgyAuthError):
        auth.parse_callback_input("http://localhost/oauth-callback?code=abc")
    with pytest.raises(AgyAuthError):
        auth.parse_callback_input("just-a-code")
    with pytest.raises(AgyAuthError):
        auth.parse_callback_input("")


def test_mask_email_and_label():
    assert auth.mask_email("alice@gmail.com") == "a***e@gmail.com"
    assert auth.mask_email("ab@x.com") == "a*@x.com"
    assert auth.Account().label == "（未知帳號）"


def test_account_store_roundtrip(tmp_path):
    store = auth.AccountStore(tmp_path / "nested" / "account.json")
    assert store.load() is None
    account = auth.Account(email="a@b.c", refresh_token="r", access_token="t", expires_at=123.0, project_id="p")
    store.save(account)
    loaded = store.load()
    assert loaded == account
    assert not [p for p in store.path.parent.iterdir() if ".tmp-" in p.name]
    store.clear()
    assert store.load() is None
    store.clear()  # idempotent


def test_account_store_rejects_bad_files(tmp_path):
    path = tmp_path / "account.json"
    store = auth.AccountStore(path)
    path.write_text("{not json", encoding="utf-8")
    assert store.load() is None
    path.write_text(json.dumps({"email": "x"}), encoding="utf-8")  # no refresh token
    assert store.load() is None


def test_account_needs_refresh():
    assert auth.Account(access_token="", expires_at=time.time() + 3600).needs_refresh
    assert auth.Account(access_token="t", expires_at=time.time() + 60).needs_refresh
    assert not auth.Account(access_token="t", expires_at=time.time() + 3600).needs_refresh


# ---------------------------------------------------------------- callback server


def _port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


@pytest.fixture
async def callback_server():
    if not _port_free(OAUTH_CALLBACK_PORT):
        pytest.skip(f"port {OAUTH_CALLBACK_PORT} is busy")
    server = auth.CallbackServer("expected-state")
    await server.start()
    try:
        yield server
    finally:
        await server.close()


BASE = f"http://127.0.0.1:{OAUTH_CALLBACK_PORT}"


async def test_callback_server_success(callback_server):
    async with httpx.AsyncClient(trust_env=False) as http:
        resp = await http.get(f"{BASE}/oauth-callback", params={"code": "abc", "state": "expected-state"})
    assert resp.status_code == 200
    assert callback_server.result.done()
    assert callback_server.result.result() == ("abc", "expected-state")


async def test_callback_server_wrong_state(callback_server):
    async with httpx.AsyncClient(trust_env=False) as http:
        resp = await http.get(f"{BASE}/oauth-callback", params={"code": "abc", "state": "other"})
        not_found = await http.get(f"{BASE}/favicon.ico")
    assert resp.status_code == 400
    assert not_found.status_code == 404
    assert not callback_server.result.done()


async def test_callback_server_error_param_sets_exception(callback_server):
    async with httpx.AsyncClient(trust_env=False) as http:
        resp = await http.get(
            f"{BASE}/oauth-callback", params={"error": "<script>x</script>", "state": "expected-state"}
        )
    assert resp.status_code == 400
    assert "<script>" not in resp.text  # 錯誤內容必須 HTML 跳脫
    with pytest.raises(AgyAuthError):
        callback_server.result.result()


async def test_callback_server_error_without_state_is_ignored(callback_server):
    # 其他程式或網頁亂送的錯誤請求不能中斷進行中的登入
    async with httpx.AsyncClient(trust_env=False) as http:
        resp = await http.get(f"{BASE}/oauth-callback", params={"error": "access_denied"})
    assert resp.status_code == 400
    assert not callback_server.result.done()


# ---------------------------------------------------------------- token refresh


async def test_refresh_access_token_success():
    def handler(request):
        assert str(request.url) == OAUTH_TOKEN_URL
        form = parse_qs(request.content.decode())
        assert form["grant_type"] == ["refresh_token"]
        assert form["refresh_token"] == ["old-refresh"]
        return httpx.Response(200, json={"access_token": "new-access", "expires_in": 3599, "refresh_token": "rot"})

    account = auth.Account(refresh_token="old-refresh")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        updated = await auth.refresh_access_token(http, account)
    assert updated.access_token == "new-access"
    assert updated.refresh_token == "rot"
    assert updated.expires_at > time.time() + 3000
    assert not updated.needs_refresh


async def test_refresh_access_token_invalid_grant():
    def handler(request):
        return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Token has been revoked."})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(AgyAuthError, match="登入已失效"):
            await auth.refresh_access_token(http, auth.Account(refresh_token="r"))


async def test_refresh_access_token_other_error():
    def handler(request):
        return httpx.Response(500, text="boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(AgyAuthError, match="HTTP 500"):
            await auth.refresh_access_token(http, auth.Account(refresh_token="r"))


async def test_complete_login_flow():
    def handler(request):
        url = str(request.url)
        if url == OAUTH_TOKEN_URL:
            form = parse_qs(request.content.decode())
            assert form["code_verifier"] == ["verifier"]
            return httpx.Response(200, json={"access_token": "at", "refresh_token": "rt", "expires_in": 3600})
        if "userinfo" in url:
            return httpx.Response(200, json={"email": "me@example.com"})
        if url.endswith(":loadCodeAssist"):
            return httpx.Response(200, json={"cloudaicompanionProject": {"id": "proj-9"}})
        return httpx.Response(404)

    session = auth.LoginSession(verifier="verifier", state="s", url="u")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        account = await auth.complete_login(http, session, "code", endpoint="https://agy.test", user_agent="ua")
    assert account.email == "me@example.com"
    assert account.refresh_token == "rt"
    assert account.project_id == "proj-9"
