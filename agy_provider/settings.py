"""WebUI 設定頁的設定模型。

設計原則：常用欄位放前面、進階欄位集中在「進階」分頁；
每個欄位都有中文說明與可直接使用的預設值，裝好不用改任何設定就能登入使用。
"""

from __future__ import annotations

from typing import Literal

from maibot_sdk import Field, PluginConfigBase

from .constants import DEFAULT_ENDPOINT, DEFAULT_HUB_VERSION, __version__


class PluginSection(PluginConfigBase):
    """插件總開關（Host 依賴 [plugin] 節追蹤設定版本）。"""

    __ui_label__ = "插件"
    __ui_icon__ = "plug"
    __ui_order__ = 0

    config_version: str = Field(
        default=__version__,
        description="設定結構版本，請勿手動修改。",
        json_schema_extra={"hidden": True, "disabled": True, "order": 99},
    )
    enabled: bool = Field(
        default=True,
        description="關閉後插件不再處理任何模型請求。",
        json_schema_extra={"label": "啟用插件"},
    )


class BasicSection(PluginConfigBase):
    """常用設定。"""

    __ui_label__ = "常用設定"
    __ui_icon__ = "settings"
    __ui_order__ = 1

    proxy: str = Field(
        default="",
        description="連線 Google 用的 HTTP 代理，例如 http://127.0.0.1:7890；留空則讀取系統的 HTTPS_PROXY / HTTP_PROXY。",
        json_schema_extra={"label": "代理伺服器", "placeholder": "http://127.0.0.1:7890"},
    )
    thinking_level: Literal["auto", "off", "low", "medium", "high"] = Field(
        default="auto",
        description=(
            "模型思考強度。auto＝交給模型預設；off＝盡量不思考（較快、較省額度）；"
            "low / medium / high 依序越深入。可在 model_config 的 extra_params 用 thinking_level 針對單一模型覆寫。"
        ),
        json_schema_extra={"label": "思考強度"},
    )
    auto_sync_after_login: bool = Field(
        default=True,
        description="登入成功、插件載入與儲存設定時，自動把可用模型寫入 MaiBot 的 model_config.toml，讓它們出現在 WebUI 的模型列表（只動 agy- 開頭的模型，不改任務分配，寫入前會備份）。",
        json_schema_extra={"label": "自動同步模型"},
    )


class ModelSection(PluginConfigBase):
    """模型同步。"""

    __ui_label__ = "模型同步"
    __ui_icon__ = "tune"
    __ui_order__ = 2

    enabled_models: list[str] = Field(
        default_factory=list,
        description="勾選要同步到 MaiBot 的模型；留空＝全部同步。登入並重新整理此頁後會出現可選清單。",
        json_schema_extra={"label": "要同步的模型（多選）", "x-widget": "select"},
    )
    provider_name: str = Field(
        default="Antigravity",
        description="寫入 model_config.toml 的 api_providers 名稱。",
        json_schema_extra={"label": "Provider 名稱"},
    )
    model_name_prefix: str = Field(
        default="agy-",
        description="同步時加在模型名稱前的前綴，避免與既有模型重名。",
        json_schema_extra={"label": "模型名稱前綴"},
    )
    test_model: str = Field(
        default="",
        description="/agy test 使用的模型 ID；留空自動挑一個 Flash 模型。",
        json_schema_extra={"label": "測試用模型", "x-widget": "select"},
    )


class LoginSection(PluginConfigBase):
    """備用登入方式。"""

    __ui_label__ = "備用登入"
    __ui_icon__ = "key"
    __ui_order__ = 3

    manual_callback_url: str = Field(
        default="",
        description=(
            "只有瀏覽器不在 MaiBot 這台電腦上時才需要：按下「登入」後在瀏覽器完成授權，"
            "把最後打不開的那頁網址（http://localhost:51121/oauth-callback?...）整串貼到這裡並儲存。"
            "登入完成後可清空。"
        ),
        json_schema_extra={
            "label": "貼上轉址後的網址",
            "placeholder": "http://localhost:51121/oauth-callback?state=...&code=...",
            "input_type": "password",
        },
    )


class AdvancedSection(PluginConfigBase):
    """進階設定。一般不需要修改。"""

    __ui_label__ = "進階"
    __ui_icon__ = "wrench"
    __ui_order__ = 9

    max_concurrency: int = Field(
        default=2,
        ge=1,
        le=8,
        description="同時送往 Antigravity 的請求上限。數字越小越像真人操作，但排隊時間會變長。",
        json_schema_extra={"label": "最大併發數"},
    )
    jitter_min: float = Field(
        default=0.3,
        ge=0,
        le=10,
        description="每次請求前隨機等待的最短秒數。",
        json_schema_extra={"label": "隨機延遲下限（秒）", "step": 0.1},
    )
    jitter_max: float = Field(
        default=1.5,
        ge=0,
        le=30,
        description="每次請求前隨機等待的最長秒數。",
        json_schema_extra={"label": "隨機延遲上限（秒）", "step": 0.1},
    )
    quota_cache_seconds: int = Field(
        default=300,
        ge=30,
        description="額度與模型清單的快取秒數。",
        json_schema_extra={"label": "額度快取秒數"},
    )
    claude_thinking_budget: int = Field(
        default=8192,
        ge=1024,
        le=60000,
        description="Claude thinking 模型的思考 token 預算。",
        json_schema_extra={"label": "Claude 思考預算"},
    )
    inject_identity_prompt: bool = Field(
        default=True,
        description="比照 Antigravity 官方客戶端，在系統提示最前面加上 Antigravity 身分說明（其後會聲明 MaiBot 的人設優先）。關閉後請求特徵會和官方客戶端不同。",
        json_schema_extra={"label": "注入官方身分提示"},
    )
    hub_version: str = Field(
        default=DEFAULT_HUB_VERSION,
        description="User-Agent 中的 Antigravity Hub 版本。新模型出現「需要更新版本」錯誤時再調高。",
        json_schema_extra={"label": "Hub 版本號", "placeholder": DEFAULT_HUB_VERSION},
    )
    endpoint: str = Field(
        default=DEFAULT_ENDPOINT,
        description="Antigravity API 位址。請勿改成不信任的位址：存取權杖會被送到這裡。",
        json_schema_extra={"label": "API 位址"},
    )
    timeout: float = Field(
        default=300.0,
        ge=10,
        description="單次請求總逾時（秒）。",
        json_schema_extra={"label": "請求逾時（秒）"},
    )
    connect_timeout: float = Field(
        default=20.0,
        ge=1,
        description="連線逾時（秒）。",
        json_schema_extra={"label": "連線逾時（秒）"},
    )
    model_config_path: str = Field(
        default="",
        description="MaiBot 的 model_config.toml 路徑；留空會從插件資料夾往上自動尋找。",
        json_schema_extra={"label": "model_config.toml 路徑", "placeholder": "C:/MaiBot/config/model_config.toml"},
    )


class AgyPluginConfig(PluginConfigBase):
    """插件完整設定。"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    basic: BasicSection = Field(default_factory=BasicSection)
    model: ModelSection = Field(default_factory=ModelSection)
    login: LoginSection = Field(default_factory=LoginSection)
    advanced: AdvancedSection = Field(default_factory=AdvancedSection)
