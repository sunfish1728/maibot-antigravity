"""插件主體：LLM Provider、登入流程、設定頁按鈕與指令。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from pathlib import Path
from typing import Any

try:  # MaiBot 會依 manifest 的依賴宣告安裝 httpx
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from maibot_sdk import (
    CONFIG_RELOAD_SCOPE_SELF,
    Command,
    ConfigWidget,
    ConfigWidgetState,
    LLMProvider,
    MaiBotPlugin,
)

from . import auth, commands, convert, sync
from .client import HttpStatusError, ModelInfo, Pacer, explain_http_error, fetch_available_models, stream_generate
from .constants import CLIENT_TYPE, __version__, hub_user_agent
from .errors import AgyAuthError, AgyError, AgyUnsupportedError
from .settings import AgyPluginConfig

logger = logging.getLogger(__name__)

#: 最近一次取得的模型 ID（供設定頁產生下拉選單；build_config_schema 是類別方法）。
_LAST_MODEL_IDS: list[str] = []


class AgyPlugin(MaiBotPlugin):
    """用 Google 帳號登入，把 Antigravity 額度當成 MaiBot 的 LLM Provider。"""

    config_model = AgyPluginConfig
    config_widgets = [
        ConfigWidget(id="account", kind="status", label="帳號狀態"),
        ConfigWidget(id="login", kind="action", label="🔑 登入 Google 帳號"),
        ConfigWidget(id="sync", kind="action", label="🔄 立即同步模型"),
        ConfigWidget(id="refresh", kind="action", label="📊 重新整理額度"),
        ConfigWidget(
            id="logout",
            kind="action",
            label="登出",
            confirmation="確定要登出嗎？會刪除本機權杖並向 Google 撤銷授權。",
        ),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._fallback_cfg = AgyPluginConfig()
        self._http: Any | None = None
        self._http_proxy: str | None = None
        self._pacer = Pacer()
        self._token_lock = asyncio.Lock()
        self._account: auth.Account | None = None
        self._account_loaded = False
        self._login: auth.LoginSession | None = None
        self._login_task: asyncio.Task[None] | None = None
        self._login_lock = asyncio.Lock()
        self._login_message = ""
        self._login_tone = "neutral"
        self._models: list[ModelInfo] = []
        self._models_at = 0.0
        self._models_error = ""
        self._models_task: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[Any]] = set()
        self._session_prefix = uuid.uuid4().hex[:12]
        self._last_manual_url = ""
        #: 登入世代：每次開始新登入或登出就 +1，舊流程完成時發現世代不同就不寫入帳號。
        self._login_gen = 0

    # ------------------------------------------------------------------ 基礎

    @property
    def cfg(self) -> AgyPluginConfig:
        try:
            return self.config  # type: ignore[return-value]
        except (RuntimeError, AttributeError):
            return self._fallback_cfg

    def _data_dir(self) -> Path:
        try:
            return Path(self.ctx.paths.data_dir)
        except Exception:
            return Path("data") / "plugins" / "hhjju.maibot-antigravity"

    @property
    def store(self) -> auth.AccountStore:
        return auth.AccountStore(self._data_dir() / "account.json")

    @property
    def user_agent(self) -> str:
        return hub_user_agent(self.cfg.advanced.hub_version)

    @property
    def endpoint(self) -> str:
        return (self.cfg.advanced.endpoint or "").strip() or "https://daily-cloudcode-pa.googleapis.com"

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def http_client(self) -> Any:
        if httpx is None:
            raise AgyError('缺少 httpx 套件：請執行 pip install "httpx>=0.24" 後重新載入插件。')
        proxy = (self.cfg.basic.proxy or "").strip()
        if self._http is not None and not self._http.is_closed and proxy == self._http_proxy:
            return self._http
        await self._close_http()
        advanced = self.cfg.advanced
        common: dict[str, Any] = {
            "timeout": httpx.Timeout(advanced.timeout, connect=advanced.connect_timeout),
            "follow_redirects": False,
        }
        if proxy:
            if "://" not in proxy:
                proxy = f"http://{proxy}"
            try:
                self._http = httpx.AsyncClient(proxy=proxy, **common)
            except TypeError:  # httpx < 0.26
                self._http = httpx.AsyncClient(proxies=proxy, **common)  # type: ignore[arg-type]
        else:
            self._http = httpx.AsyncClient(trust_env=True, **common)
        self._http_proxy = (self.cfg.basic.proxy or "").strip()
        return self._http

    async def _close_http(self) -> None:
        client, self._http = self._http, None
        if client is not None and not client.is_closed:
            with contextlib.suppress(Exception):
                await client.aclose()

    # ------------------------------------------------------------------ 帳號

    def account(self) -> auth.Account | None:
        if not self._account_loaded:
            self._account = self.store.load()
            self._account_loaded = True
        return self._account

    async def access_token(self, *, stale_token: str = "") -> tuple[str, str]:
        """回傳 (access_token, project_id)，必要時更新權杖。

        stale_token：剛收到 401 的權杖。只有它仍是目前權杖時才強制更新，
        避免多個並行請求同時 401 時重複更新。
        """

        async with self._token_lock:
            account = self.account()
            if account is None:
                raise AgyAuthError("尚未登入 Antigravity。請到插件設定頁按「登入 Google 帳號」，或私聊 Bot 輸入 /agy login。")
            if (stale_token and account.access_token == stale_token) or account.needs_refresh:
                client = await self.http_client()
                account = await auth.refresh_access_token(client, account)
                try:
                    self.store.save(account)
                except OSError:
                    logger.warning("權杖寫回失敗，本次繼續使用記憶體中的新權杖", exc_info=True)
                self._account = account
            if not account.project_id:
                client = await self.http_client()
                account.project_id = await auth.discover_project(
                    client, self.endpoint, account.access_token, self.user_agent
                )
                with contextlib.suppress(OSError):
                    self.store.save(account)
            return account.access_token, account.project_id

    # ------------------------------------------------------------------ 模型與額度

    async def get_models(self, *, force: bool = False) -> list[ModelInfo]:
        ttl = max(30, int(self.cfg.advanced.quota_cache_seconds))
        if self._models and not force and time.time() - self._models_at < ttl:
            return self._models
        token, project = await self.access_token()
        client = await self.http_client()
        try:
            models = await fetch_available_models(
                client, endpoint=self.endpoint, token=token, user_agent=self.user_agent, project=project
            )
        except HttpStatusError as exc:
            if exc.status == 401:
                token, project = await self.access_token(stale_token=token)
                try:
                    models = await fetch_available_models(
                        client, endpoint=self.endpoint, token=token, user_agent=self.user_agent, project=project
                    )
                except HttpStatusError as retry_exc:
                    raise explain_http_error(retry_exc) from retry_exc
            else:
                raise explain_http_error(exc) from exc
        self._models = models
        self._models_at = time.time()
        self._models_error = ""
        _LAST_MODEL_IDS[:] = [model.model_id for model in models]
        return models

    def _refresh_models_in_background(self) -> None:
        if self.account() is None:
            return
        if self._models_task is not None and not self._models_task.done():
            return
        ttl = max(30, int(self.cfg.advanced.quota_cache_seconds))
        if self._models and time.time() - self._models_at < ttl:
            return

        async def runner() -> None:
            try:
                await self.get_models(force=True)
            except AgyError as exc:
                self._models_error = str(exc)
            except Exception as exc:  # pragma: no cover
                logger.warning("更新額度失敗", exc_info=True)
                self._models_error = f"更新額度失敗：{exc}"

        self._models_task = self._spawn(runner())

    async def sync_models(self) -> dict[str, Any]:
        models = await self.get_models(force=True)
        path = sync.find_model_config(self._data_dir(), self.cfg.advanced.model_config_path)
        if path is None:
            return {
                "changed": False,
                "reason": "找不到 MaiBot 的 config/model_config.toml。請在進階設定填寫 model_config.toml 路徑。",
            }
        selected = sync.select_models(models, list(self.cfg.model.enabled_models))
        if not selected:
            return {"changed": False, "reason": "勾選的模型都不在目前的可用清單中"}
        stats = await asyncio.to_thread(
            sync.sync_model_config,
            path,
            provider_name=self.cfg.model.provider_name.strip() or "Antigravity",
            prefix=self.cfg.model.model_name_prefix,
            models=selected,
            base_url=self.endpoint,
            timeout=self.cfg.advanced.timeout,
            catalog=sync.find_model_catalog(path),
        )
        logger.info("模型同步結果：%s", {k: v for k, v in stats.items() if k != "skipped"})
        return stats

    # ------------------------------------------------------------------ 登入

    def _set_login_status(self, message: str, tone: str = "neutral") -> None:
        self._login_message = message
        self._login_tone = tone

    async def begin_login(self, *, notify_stream: str = "") -> auth.LoginSession:
        async with self._login_lock:
            if self._login is not None and not self._login.expired and self._login_task and not self._login_task.done():
                return self._login
            await self._cancel_login()
            self._login_gen += 1
            session = await auth.start_login_session(open_browser=True)
            session.generation = self._login_gen
            self._login = session
            hint = "已在這台電腦開啟瀏覽器，" if session.browser_opened else "請"
            message = f"{hint}在瀏覽器用 Google 帳號完成授權（10 分鐘內有效）。\n{commands.RISK_NOTICE}\n登入網址：{session.url}"
            if session.server_error:
                message += f"\n⚠️ {session.server_error}"
            self._set_login_status(message, "warning")
            self._login_task = self._spawn(self._wait_callback(session, notify_stream))
            return session

    async def _wait_callback(self, session: auth.LoginSession, notify_stream: str) -> None:
        if session.server is None:
            # 本機回呼伺服器沒開成功，只能等手動貼網址；到期後清掉流程
            await asyncio.sleep(max(0.0, auth.LOGIN_TIMEOUT_SECONDS - (time.time() - session.started_at)))
            if self._login is session:
                self._login = None
                self._set_login_status("登入流程已逾時，請重新按「登入」。", "error")
            return
        try:
            remaining = max(1.0, auth.LOGIN_TIMEOUT_SECONDS - (time.time() - session.started_at))
            code, _state = await asyncio.wait_for(asyncio.shield(session.server.result), timeout=remaining)
        except asyncio.TimeoutError:
            if self._login is session:
                self._login = None
                self._set_login_status("登入流程已逾時，請重新按「登入」。", "error")
            await session.server.close()
            return
        except asyncio.CancelledError:
            await session.server.close()
            raise
        except AgyAuthError as exc:
            await session.server.close()
            if self._login is session:
                self._login = None
            self._set_login_status(str(exc), "error")
            await self._notify(notify_stream, f"登入失敗：{exc}")
            return
        await session.server.close()
        await self._finish_login(session, code, notify_stream)

    async def submit_callback(self, text: str, *, notify_stream: str = "") -> str:
        """處理使用者手動貼上的轉址網址。"""

        session = self._login
        if session is None or session.expired:
            raise AgyAuthError("目前沒有進行中的登入流程（或已逾時）。請先按「登入」或輸入 /agy login，再貼上網址。")
        code, state = auth.parse_callback_input(text)
        if state != session.state:
            raise AgyAuthError("這個網址不是目前這次登入產生的（state 不符）。請使用最新一次登入的網址。")
        if self._login_task is not None and not self._login_task.done():
            self._login_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._login_task
        return await self._finish_login(session, code, notify_stream)

    async def _finish_login(self, session: auth.LoginSession, code: str, notify_stream: str) -> str:
        if self._login is not session or session.generation != self._login_gen:
            return "這次登入流程已失效。"
        self._login = None
        self._set_login_status("已收到授權，正在完成登入…", "neutral")
        try:
            client = await self.http_client()
            account = await auth.complete_login(
                client, session, code, endpoint=self.endpoint, user_agent=self.user_agent
            )
            async with self._token_lock:
                if session.generation != self._login_gen:
                    # 換權杖期間使用者已登出或重新開始登入：不要讓舊流程把帳號寫回來
                    return "這次登入流程已被取消。"
                old = self.account()
                self.store.save(account)
                self._account = account
                self._account_loaded = True
            # 只有換成「不同」帳號時才撤銷舊帳號；同一帳號撤銷會連新授權一起失效
            if (
                old is not None
                and old.refresh_token
                and old.email
                and account.email
                and old.email.lower() != account.email.lower()
            ):
                await auth.revoke_token(client, old.refresh_token)
            self._models = []
            self._models_at = 0.0
            message = f"✅ 登入成功：{account.label}"
            if self.cfg.basic.auto_sync_after_login:
                try:
                    stats = await self.sync_models()
                    message += "\n" + sync.describe_sync(stats)
                except AgyError as exc:
                    message += f"\n⚠️ 自動同步模型失敗：{exc}"
            self._set_login_status(message, "success")
        except AgyError as exc:
            message = f"登入失敗：{exc}"
            self._set_login_status(message, "error")
        except Exception as exc:  # pragma: no cover
            logger.exception("登入發生未預期錯誤")
            message = f"登入失敗（未預期錯誤）：{exc}"
            self._set_login_status(message, "error")
        await self._notify(notify_stream, message)
        return message

    async def _cancel_login(self) -> None:
        task, self._login_task = self._login_task, None
        session, self._login = self._login, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if session is not None and session.server is not None:
            await session.server.close()

    async def logout(self) -> str:
        await self._cancel_login()
        async with self._token_lock:
            self._login_gen += 1
            account = self.account()
            self.store.clear()
            self._account = None
            self._account_loaded = True
        self._models = []
        self._models_at = 0.0
        _LAST_MODEL_IDS.clear()
        if account is None:
            self._set_login_status("", "neutral")
            return "目前沒有登入任何帳號。"
        revoked = False
        with contextlib.suppress(Exception):
            revoked = await auth.revoke_token(await self.http_client(), account.refresh_token)
        self._set_login_status("", "neutral")
        suffix = "，並已向 Google 撤銷授權" if revoked else "（向 Google 撤銷授權失敗，可到 Google 帳戶 → 第三方存取 手動移除）"
        return f"已登出 {account.label}{suffix}。"

    async def _notify(self, stream_id: str, text: str) -> None:
        if stream_id and text:
            try:
                await self.ctx.send.text(text, stream_id)
            except Exception:  # pragma: no cover
                logger.exception("傳送訊息失敗")

    # ------------------------------------------------------------------ 生成

    async def respond(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self.cfg.plugin.enabled:
            raise AgyError("MaiBot Agy 插件已在設定中停用。")
        token, project = await self.access_token()
        options = convert.BuildOptions(
            thinking_level=self.cfg.basic.thinking_level,
            claude_thinking_budget=self.cfg.advanced.claude_thinking_budget,
            inject_identity=self.cfg.advanced.inject_identity_prompt,
            session_id=self._session_prefix,
        )
        built = convert.build_request(request, project=project, options=options)
        advanced = self.cfg.advanced
        self._pacer.configure(advanced.max_concurrency)
        client = await self.http_client()
        async with self._pacer.slot():
            await Pacer.jitter(advanced.jitter_min, advanced.jitter_max)
            try:
                result = await self._generate(client, token, built)
            except HttpStatusError as exc:
                if exc.status != 401:
                    raise explain_http_error(exc, built.model) from exc
                token, project = await self.access_token(stale_token=token)
                built.body["project"] = project
                try:
                    result = await self._generate(client, token, built)
                except HttpStatusError as retry_exc:
                    raise explain_http_error(retry_exc, built.model) from retry_exc
        convert.ensure_not_empty(result, built.model)
        return convert.build_host_response(result, request)

    async def _generate(self, client: Any, token: str, built: convert.BuiltRequest) -> convert.GenerationResult:
        try:
            return await stream_generate(
                client,
                endpoint=self.endpoint,
                token=token,
                user_agent=self.user_agent,
                body=built.body,
                tool_name_map=built.tool_name_map,
                placeholder_tools=built.placeholder_tools,
            )
        except HttpStatusError:
            raise
        except AgyError:
            raise
        except Exception as exc:
            if httpx is not None and isinstance(exc, httpx.TimeoutException):
                raise AgyError(f"呼叫 {built.model} 逾時。可在進階設定調高「請求逾時」。") from exc
            if httpx is not None and isinstance(exc, httpx.HTTPError):
                raise AgyError(f"連線 Antigravity 失敗：{exc}。請檢查網路或代理設定。") from exc
            raise

    # ------------------------------------------------------------------ 生命週期

    async def on_load(self) -> None:
        account = self.account()
        if account is None:
            self.ctx.logger.warning("MaiBot Agy：尚未登入，請到插件設定頁按「登入 Google 帳號」或私聊輸入 /agy login")
        else:
            self.ctx.logger.info("MaiBot Agy 已載入，帳號：%s", account.label)
            # 比照參考插件：每次載入都同步一次，讓模型出現在 WebUI 模型列表；失敗不影響載入
            self._schedule_auto_sync("載入")

    async def on_unload(self) -> None:
        await self._cancel_login()
        for task in list(self._background):
            task.cancel()
        await self._close_http()

    def _schedule_auto_sync(self, reason: str) -> asyncio.Task[Any] | None:
        """背景同步模型到 model_config.toml；未登入或關閉自動同步時不做事。"""
        if self.account() is None or not self.cfg.basic.auto_sync_after_login:
            return None

        async def runner() -> None:
            try:
                stats = await asyncio.wait_for(self.sync_models(), timeout=60)
            except asyncio.TimeoutError:
                logger.warning("%s時同步模型逾時；稍後可在設定頁按「立即同步模型」或輸入 /agy sync", reason)
                return
            except AgyError as exc:
                logger.warning("%s時同步模型失敗：%s", reason, exc)
                return
            except Exception:  # pragma: no cover
                logger.warning("%s時同步模型發生未預期錯誤", reason, exc_info=True)
                return
            if not stats.get("changed") and stats.get("reason") not in (None, "", "沒有變更"):
                logger.warning("%s時同步模型未寫入：%s", reason, stats["reason"])

        return self._spawn(runner())

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        if scope != CONFIG_RELOAD_SCOPE_SELF:
            return
        self._schedule_auto_sync("儲存設定")
        manual = (self.cfg.login.manual_callback_url or "").strip()
        if manual and manual != self._last_manual_url:
            self._last_manual_url = manual

            async def runner() -> None:
                try:
                    await self.submit_callback(manual)
                except AgyError as exc:
                    self._set_login_status(str(exc), "error")

            self._spawn(runner())

    # ------------------------------------------------------------------ 設定頁

    @classmethod
    def build_config_schema(cls, **kwargs: Any) -> dict[str, Any]:
        schema = super().build_config_schema(**kwargs)
        if not isinstance(schema, dict) or not _LAST_MODEL_IDS:
            return schema
        fields = (schema.get("sections") or {}).get("model", {}).get("fields")
        if isinstance(fields, dict):
            for key in ("enabled_models", "test_model"):
                field = fields.get(key)
                if isinstance(field, dict):
                    field["type"] = "select"
                    field["ui_type"] = "select"
                    field["choices"] = list(_LAST_MODEL_IDS)
            if isinstance(fields.get("enabled_models"), dict):
                fields["enabled_models"]["multiple"] = True
        return schema

    async def get_config_widget_state(self) -> dict[str, ConfigWidgetState]:
        account = self.account()
        self._refresh_models_in_background()
        status = commands.status_text(account, self._models, error=self._models_error)
        tone = "success" if account is not None and not self._models_error else ("warning" if account else "neutral")
        if self._login_message:
            status = f"{self._login_message}\n\n{status}" if self._login_tone != "success" else status
            if self._login_tone in ("warning", "error"):
                tone = self._login_tone
        login_busy = self._login is not None and not self._login.expired
        return {
            "account": ConfigWidgetState(text=status[:2000], tone=tone),  # type: ignore[arg-type]
            "login": ConfigWidgetState(text="登入中…" if login_busy else "", disabled=False),
            "sync": ConfigWidgetState(disabled=account is None),
            "refresh": ConfigWidgetState(disabled=account is None),
            "logout": ConfigWidgetState(disabled=account is None, visible=account is not None),
        }

    async def on_config_widget_action(self, action_id: str) -> None:
        try:
            if action_id == "login":
                await self.begin_login()
            elif action_id == "sync":
                stats = await self.sync_models()
                self._set_login_status(sync.describe_sync(stats), "success" if stats.get("changed") else "warning")
            elif action_id == "refresh":
                await self.get_models(force=True)
                self._set_login_status("", "neutral")
            elif action_id == "logout":
                self._set_login_status(await self.logout(), "neutral")
            else:
                raise ValueError(f"未知的操作：{action_id}")
        except AgyError as exc:
            self._set_login_status(str(exc), "error")

    # ------------------------------------------------------------------ LLM Provider

    @LLMProvider(
        CLIENT_TYPE,
        name="Antigravity（反重力）",
        description="用 Google 帳號登入，使用 Antigravity 額度（Gemini / Claude）",
        version=__version__,
    )
    async def handle_llm_provider(self, operation: str, request: dict[str, Any]) -> dict[str, Any]:
        if operation != "response":
            names = {"embedding": "向量嵌入（embedding）", "audio_transcription": "語音轉文字"}
            raise AgyUnsupportedError(
                f"Antigravity 不支援{names.get(operation, operation)}。請在 model_config 把這項任務分配給其他模型。"
            )
        return await self.respond(request)

    # ------------------------------------------------------------------ 指令

    @Command(
        "agy",
        description="MaiBot Agy：查看可用模型與說明",
        pattern=r"^/agy(?:\s+(?P<action>models|help))?\s*$",
        permission="public",
    )
    async def handle_agy_public(self, **kwargs: Any) -> tuple[bool, str, int]:
        stream_id = str(kwargs.get("stream_id") or "")
        action, _arg = commands.parse_command(kwargs)
        if action == "models":
            try:
                models = await self.get_models()
                text = commands.models_text(models, self.cfg.model.model_name_prefix)
            except AgyError as exc:
                text = str(exc)
        else:
            text = commands.HELP_TEXT
        return await self._reply(stream_id, text)

    @Command(
        "agy_admin",
        description="MaiBot Agy 管理：login / status / sync / test / logout（僅管理員）",
        pattern=r"^/agy\s+(?P<action>login|status|sync|test|logout)(?:\s+(?P<arg>.+))?\s*$",
        permission="operator",
    )
    async def handle_agy_admin(self, **kwargs: Any) -> tuple[bool, str, int]:
        stream_id = str(kwargs.get("stream_id") or "")
        action, arg = commands.parse_command(kwargs)
        try:
            if action == "login":
                text = await self._cmd_login(kwargs, stream_id, arg)
            elif action == "status":
                account = self.account()
                error = ""
                models: list[ModelInfo] = []
                if account is not None:
                    try:
                        models = await self.get_models()
                    except AgyError as exc:
                        error = str(exc)
                text = commands.status_text(account, models, error=error)
            elif action == "sync":
                text = sync.describe_sync(await self.sync_models())
            elif action == "test":
                text = await self._cmd_test()
            elif action == "logout":
                text = await self.logout()
            else:
                text = commands.HELP_TEXT
        except AgyError as exc:
            text = str(exc)
        return await self._reply(stream_id, text)

    async def _cmd_login(self, kwargs: dict[str, Any], stream_id: str, arg: str) -> str:
        if commands.chat_kind(kwargs) == "group":
            return "為了避免授權資訊外流，請私聊 Bot 執行 /agy login。"
        if arg:
            return await self.submit_callback(arg)
        session = await self.begin_login(notify_stream=stream_id)
        opened = "已嘗試在 MaiBot 所在的電腦開啟瀏覽器。\n" if session.browser_opened else ""
        warn = f"\n⚠️ {session.server_error}" if session.server_error else ""
        return (
            f"{opened}請用 Google 帳號在下面的網址完成授權（10 分鐘內有效）：\n{session.url}\n\n"
            "瀏覽器在 MaiBot 這台電腦上時，授權後會自動完成登入；"
            "如果瀏覽器在別台裝置，授權後把網址列上 http://localhost:51121/oauth-callback?... 整串網址，"
            f"用「/agy login <網址>」私聊傳給我。\n{commands.RISK_NOTICE}{warn}"
        )

    async def _cmd_test(self) -> str:
        models: list[ModelInfo] = []
        with contextlib.suppress(AgyError):
            models = await self.get_models()
        model = commands.pick_test_model(models, self.cfg.model.test_model)
        if not model:
            return "找不到可測試的模型：請先登入，或在設定頁指定「測試用模型」。"
        request = {
            "item_schema_version": 1,
            "context_items": [{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "請只回覆兩個字：你好"}]}],
            "model_info": {"model_identifier": model},
        }
        started = time.time()
        try:
            result = await self.respond(request)
        except AgyError as exc:
            return f"測試失敗（{model}）：{exc}"
        elapsed = time.time() - started
        reply = convert.extract_text(result)[:200] or "（沒有文字輸出）"
        return f"✅ 測試成功（{model}，{elapsed:.1f} 秒）：{reply}"

    async def _reply(self, stream_id: str, text: str) -> tuple[bool, str, int]:
        """指令回覆需要插件自己送出；Host 只讀回傳值。"""

        await self._notify(stream_id, text)
        return True, text, 2
