[English](README.md) · **繁體中文**

# scam-guard

scam-guard 檢查一則繁體中文訊息，或一整串轉傳的對話，看裡面有沒有針對台灣人的詐騙跡象。每次輸入會回傳三件事：

1. 詐騙可能性（`scam_probability`）。
2. 信心值（`confidence`）。pipeline 把它和可能性分開計算。
3. 依據清單。每條依據都指回原始訊息裡的某個句子。

## 要解決的問題

收到可疑訊息的人，需要知道能不能相信它、為什麼。scam-guard 會附上每個判定背後的證據，讓人可以拿去對照原訊息。訊號太弱時它會棄權：信心低於 `0.40` 時，`scam_probability` 是 `None`。

## 怎麼運作

`scam_guard.pipeline.detect()` 是唯一的入口。檢查的 registry、權重表和上限都由呼叫端傳入。核心不保留任何模組層級的全域狀態。

pipeline 由便宜到昂貴跑四層。每一層屬於兩個 stage 之一：`LOCAL` 或 `EXPENSIVE`。

| 層 | 檢查 | 訊號強度 | Stage |
|----|------|----------|-------|
| 網址 | `url_blocklist`、短網址、TLD、host 和品牌檢查 | 黑名單確切命中是硬證據，其餘是軟證據。 | `LOCAL` |
| 規則 | `speech_act`（21 條規則）、`evasion`（5 項檢查）、`quotation` | Tier A 規則是硬證據，Tier B 規則是軟證據。 | `LOCAL` |
| 分類器 | `ngram_classifier`：字元 n-gram TF-IDF 加 logistic regression | 強 | `LOCAL` |
| 語意 | `llm_scam` 和 `llm_suspicious`，輸出結構化 JSON | 強 | `EXPENSIVE` |

`url_blocklist` 讀的是本機快照，來源是 165 反詐騙諮詢專線在 data.gov.tw 公布的涉詐網址資料集。`python -m tools.fetch_blocklist` 會下載並合併這些資料集。

```mermaid
flowchart LR
    M[請求] --> N["build_document()<br/>正規化、切句、記錄位置"]
    N --> L["LOCAL：一律執行<br/>網址、規則、分類器"]
    L --> SC{"找到硬證據<br/>且 quotation 沒有命中？"}
    SC -->|是| SK[短路：語意層記為 SKIPPED]
    SC -->|否| E[EXPENSIVE：語意層，LLM]
    SK --> S
    E --> S
    S["compute_score，每組取最大值，再過 sigmoid<br/>compute_confidence，再取 min(base, *caps)<br/>resolve_type"] --> V["Verdict<br/>可能性、信心值、類型、依據"]
```

程式碼強制的行為：

- 短路只跳過 `EXPENSIVE` stage。`LOCAL` stage 一律全部跑完。
- `quotation` 命中時會取消短路。防詐宣導文會引用詐騙用語，所以命中的 Tier A 規則常常比真的詐騙還多。
- `compute_confidence()` 不接收 `Score`，所以信心值不可能從可能性推算出來。
- pipeline 用每個 `hit=True` 結果的 `detail` 欄位，加上原文的引用片段，組出依據。呈現層不自己寫句子。
- 缺少的權重、超出範圍的位置、查詢失敗的 RDAP，都不會被當成 0 或空值。程式碼對每種情況分開處理，或讓 `KeyError` 直接拋出。

### 模組邊界

`scam_guard/` 是純函式核心。它不做 I/O，也不能 import `gradio`、`fastapi`、`linebot`、`urllib`、`socket` 這類模組。這條規則由 `pyproject.toml` 裡的 ruff `banned-api` 設定強制，CI 的 lint 步驟會跑它。核心沒有任何執行期依賴（`dependencies = []`）。

```
scam_guard/     偵測核心（純函式）：pipeline、rules/、url*、ngram、scoring、confidence、llm/、tables/
llm_runtime/    LLM 執行環境：gemini.py（雲端）、llama_cpp_runtime.py（本機）
api/            REST API（FastAPI）
clients/line/   LINE Messaging API webhook
clients/web/    單一伺服器的網頁 demo
net/            請求路徑上的 RDAP 查詢（預設關閉）
tools/          部署前抓資料，以及評測（tools/eval/）
docs/           GitHub Pages 網站（Pyodide build）
app.py          Gradio 介面
```

## 執行方式

同一個 `scam_guard` 套件可以接在五種介面後面。有設定 `GEMINI_API_KEY` 時，伺服器端的介面用 Gemini 跑語意層。沒有這把 key，就只跑前三層。

| 介面 | 指令 | 語意層 |
|------|------|--------|
| 瀏覽器 demo | GitHub Pages，用 Gradio-Lite 和 Pyodide，不需要伺服器 | 透過 transformers.js 在瀏覽器裡跑的模型（`onnx-community/gemma-3-1b-it-ONNX`） |
| Gradio | `python app.py`（port 7860） | Gemini |
| REST API | `uvicorn api.app:app --port 8000` | Gemini |
| 網頁 demo | `uvicorn clients.web.app:app --port 8100` | Gemini |
| LINE bot | `uvicorn clients.line.app:app --port 8000` | Gemini |

## 在本機安裝和執行

需要 Python 3.11 以上。

1. 安裝套件，加上你要用的介面對應的 extras：

	```bash
	pip install -e ".[dev,demo,api,line,web]"
	```

2. 把機密放進 `.env` 檔。repo 會忽略 `.env`，不要 commit 它。

	```bash
	# .env
	GEMINI_API_KEY=<你的 Gemini API key>
	GEMINI_MODEL=gemini-3.5-flash-lite
	LINE_CHANNEL_SECRET=<你的 channel secret>
	LINE_CHANNEL_ACCESS_TOKEN=<你的 channel access token>
	```

3. 載入環境變數，啟動 Gradio 介面：

	```bash
	set -a; . ./.env; set +a
	python app.py
	```

4. 要透過 HTTPS 對外開放本機伺服器，就啟動一個 Cloudflare quick tunnel：

	```bash
	cloudflared tunnel --url http://localhost:7860
	```

	tunnel 會印出一個暫時的 `https://<random>.trycloudflare.com` 網址。每次重啟 tunnel，網址都會變。

### 接上 LINE bot

1. 啟動 LINE 伺服器和一個 tunnel：

	```bash
	uvicorn clients.line.app:app --port 8000
	cloudflared tunnel --url http://localhost:8000
	```

2. 在 LINE Developers Console 打開你的 channel，進入 **Messaging API**。把 **Webhook URL** 設成 `https://<tunnel>.trycloudflare.com/callback`。
3. 按 **Verify**。console 會回報狀態 200。
4. 開啟 **Use webhook**。

重啟 tunnel 之後，要用新網址更新 webhook URL。

### 選擇 Gemini 模型

`GEMINI_MODEL` 決定用哪個模型。這個專案用 JSON schema 呼叫 `generateContent`，所以需要 flash 或 flash-lite 系列的模型。預設是 `gemini-3.5-flash-lite`。列出你的 key 能呼叫的模型：

```bash
curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY" \
	| python3 -c "import sys,json;[print(m['name'][7:]) for m in json.load(sys.stdin)['models'] if 'generateContent' in m['supportedGenerationMethods']]"
```

## REST API

```bash
uvicorn api.app:app --port 8000
curl -s localhost:8000/check -H 'content-type: application/json' \
	-d '{"messages":[{"text":"您好我是警察...","from":"them","at":"2026-09-14T10:00:00Z"}]}'
```

API 有兩個端點：`POST /check` 和 `GET /health`。自動產生的 schema 在 `/docs`。

- `POST /check` 一律回 200，pipeline 棄權時也一樣。請讀 `abstained` 這個布林值。不要拿 `scam_probability` 跟數字比，因為 pipeline 棄權時它是 `null`。
- `evidence` 可能包含原始訊息的引用片段。服務不會記錄它們，呼叫端也不應該記錄。
- API 刻意不做認證，也不做限流。對外開放之前，先放到網路層的存取控制後面。開放的端點會讓任何人拿偵測器反覆調整詐騙用語，直到不被抓到。

## 開發

```bash
pip install -e ".[dev]"
python3 -m pytest -q        # 完整測試，不需要網路
python3 -m ruff check .     # lint，包含模組邊界檢查
```

測試不需要網路、模型檔或 GPU。依賴 `data/testset/`、`datasets/`、`results/` 這些操作者本機資料的測試，在資料不存在時會跳過。

部署前先抓本機快照：`python -m tools.fetch_psl`、`python -m tools.fetch_blocklist`、`python -m tools.fetch_rdap_bootstrap`。只有 `domain_age` 需要 RDAP bootstrap。

GitHub Actions 跑兩個 workflow。`ci.yml` 裝好 `dev`、`demo`、`llm`、`eval` 這幾個 extras，然後跑 ruff 和 pytest。`pages.yml` 在每次 push 到 `main` 時，以及每週一次，build 並部署瀏覽器 demo。

## 現況與限制

- 語意層可以用。伺服器端的介面透過 `llm_runtime/gemini.py` 呼叫 Gemini。瀏覽器 demo 透過 transformers.js 在裝置上跑模型。LLM 呼叫失敗時，整個判定就失敗，介面顯示錯誤。pipeline 不會退回只給部分判定。
- `scam_guard/tables/weights.toml` 裡大部分權重是佔位值（`basis = "placeholder"`）。可能性是單調的，但沒有校準。用完整測試集評測，附 Wilson 區間和混淆矩陣，還在進行中。2026-09-15 的報告在 `data/reports/`。
- `domain_age` 預設關閉。它是唯一會發網路請求的檢查。它查不到 `.tw` 網域，因為 `.tw` 的 RDAP 伺服器只接受 HTTP/2，而 `net/` 只用 Python 標準庫。

## 授權

程式碼採用 MIT 授權。見 `LICENSE`。

`testset/` 的內容採用 CC BY-SA 4.0，不是 MIT。內容是 [Cofacts](https://cofacts.tw) 的公開文章 ID 和 SHA-256 摘要；Cofacts 是台灣社群協作的查核資料庫。見 `testset/LICENSE-DATA`。
