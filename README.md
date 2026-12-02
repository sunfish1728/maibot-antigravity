# MaiBot Agy（反重力額度）

讓 [MaiBot](https://github.com/Mai-with-u/MaiBot) 用 Google 帳號登入 Antigravity，直接吃 Antigravity 的 Gemini / Claude 額度，不用 API Key，也不用另外開反代程式。

> [!WARNING]
> 這是非官方客戶端，可能違反 Google 服務條款，已經有人被停用帳號（HTTP 403 "violation of Terms of Service"）。
> **請用副帳號登入，不要用主帳號。** 出事自己負責。

## 功能

- 設定頁按一下就能登入，也可以私聊 `/agy login`
- 登入、插件載入、儲存設定時會自動把模型同步進 MaiBot 的模型庫（`agy-` 開頭），不動你的任務分配。新版 MaiBot 寫 `host/model_catalog.toml`，舊版寫 `model_config.toml`
- 支援 Gemini、Claude、工具呼叫、思考、圖片輸入
- 額度用完（429）直接報錯，交給 MaiBot 換下一個模型
- 同時最多 2 個請求，每次送出前隨機等 0.3–1.5 秒，進階設定可以調

不支援 embedding 和語音轉文字，這兩個請用別的模型。

## 需求

- MaiBot 1.4.x（插件 SDK 2.19 以上）
- `httpx`、`tomlkit`（MaiBot 會照 manifest 自動裝）
- 目前只測過 Windows。Docker / Linux 之後再弄。

## 安裝

插件市場搜「MaiBot Agy」安裝，或把整個資料夾丟進 `plugins/`，重啟或在 WebUI 重新載入。

## 使用

### 登入

**設定頁**：WebUI → 插件 → MaiBot Agy → 「登入 Google 帳號」。瀏覽器會在 MaiBot 那台電腦打開，授權完重新整理設定頁就會顯示已登入和額度。

**私聊**：傳 `/agy login`。要 operator 權限，群聊不給用。

**瀏覽器不在 MaiBot 那台**：授權完會跳到打不開的 `http://localhost:51121/oauth-callback?...`，把整串網址複製下來，貼到設定頁「備用登入」存檔，或私聊 `/agy login <網址>`。

### 分配模型

登入後到 WebUI 模型設定，把 `agy-` 模型分配給要用的任務。建議留一個別家的模型當備用。

### 指令

| 指令 | 權限 | 說明 |
| --- | --- | --- |
| `/agy` | 所有人 | 說明 |
| `/agy models` | 所有人 | 模型和額度 |
| `/agy login [網址]` | operator，限私聊 | 登入，帶網址就是手動登入 |
| `/agy status` | operator | 帳號、權杖、額度 |
| `/agy sync` | operator | 同步模型 |
| `/agy test` | operator | 實際打一次測試模型（會吃額度） |
| `/agy logout` | operator | 登出並撤銷授權 |

## 設定

| 分頁 | 欄位 | 說明 |
| --- | --- | --- |
| 常用設定 | 代理伺服器 | 連 Google 用，留空讀系統代理 |
| 常用設定 | 思考強度 | auto / off / low / medium / high |
| 常用設定 | 自動同步模型 | 預設開 |
| 模型同步 | 要同步的模型 | 多選，留空＝全部 |
| 模型同步 | Provider 名稱、前綴 | 預設 `Antigravity`、`agy-` |
| 進階 | 併發數、隨機延遲 | 送出節奏 |
| 進階 | Hub 版本號 | 出現「需要更新版本」再調高 |
| 進階 | 注入官方身分提示 | 跟官方客戶端一樣在系統提示前面加 Antigravity 身分說明 |

單一模型可以在 `model_config.toml` 的 `extra_params` 覆寫：

```toml
extra_params = { thinking_level = "high", include_thoughts = false }
```

可用：`thinking_level`、`thinking_budget`、`include_thoughts`、`top_p`、`top_k`。

## 實測過的模型

2026-11 在 MaiBot 1.4.2 上逐一打過：

- 可用：claude-opus-4-6-thinking、claude-sonnet-4-6、gemini-2.5-flash、gemini-2.5-flash-lite、gemini-2.5-flash-thinking、gemini-3-flash、gemini-3.1-flash-lite、gemini-3.5-flash-lite、gemini-3.8-flash-low / medium / high、gpt-oss-120b-medium
- gemini-2.5-pro 當時 503（Google 那邊沒容量）
- gpt-oss-120b-medium 回一句要 30 秒左右，不建議拿來聊天

Gemini 共用一份額度，Claude 和 GPT-OSS 共用另一份。

## 已知限制

- MaiBot 不存 thought signature，多輪工具呼叫的思考內容不會帶到下一輪
- 圖片只吃 base64 / data URL，一般 https 圖片網址會變成文字標記
- Claude 路徑能用，但還算實驗性

## 資料

- 權杖明文存在 `data/plugins/hhjju.maibot-antigravity/account.json`，**不要外流、不要提交到 Git**
- 指令和日誌裡的信箱會遮掉，日誌不記權杖
- 同步前會把要改的檔案備份到 `config/old/`（留最近 10 份）

## 開發

```bash
python -m venv .venv
.venv/Scripts/python -m pip install maibot-plugin-sdk httpx tomlkit pytest pytest-asyncio
.venv/Scripts/python -m pytest -q
```

## 感謝

- [ChenXi2542/maibot-codex-subscription](https://github.com/ChenXi2542/maibot-codex-subscription)：插件結構、model_config 同步
- [NoeFabris/opencode-antigravity-auth](https://github.com/NoeFabris/opencode-antigravity-auth)、[router-for-me/CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI)：Antigravity 協議細節

## 授權

MIT
