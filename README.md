---
title: scam-guard
emoji: 🛡️
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
python_version: "3.11"
pinned: false
---

# scam-guard

English · [繁體中文](#繁體中文)

scam-guard checks a Traditional Chinese message, or a forwarded conversation, for signs of a scam aimed at people in Taiwan. For each input it returns three things:

1. A scam probability (`scam_probability`).
2. A confidence value (`confidence`). The pipeline computes it separately from the probability.
3. A list of reasons. Each reason points back to a sentence in the original message.

## The problem it addresses

A person who receives a suspicious message needs to know whether to trust it and why. scam-guard returns the evidence behind each verdict, so the person can check it against the message. It abstains when the signals are too weak. If confidence is below `0.40`, `scam_probability` is `None`.

## How it works

`scam_guard.pipeline.detect()` is the only entry point. The caller passes in the check registry, the weight table, and the limits. The core keeps no module-level global state.

The pipeline runs four layers, from cheapest to most expensive. Each layer belongs to one of two stages, `LOCAL` and `EXPENSIVE`.

| Layer | Checks | Signal strength | Stage |
|-------|--------|-----------------|-------|
| URL | `url_blocklist`, shortener, TLD, host, and brand checks | An exact blocklist match is hard evidence. The others are soft. | `LOCAL` |
| Rules | `speech_act` (21 rules), `evasion` (5 checks), `quotation` | Tier A rules are hard evidence. Tier B rules are soft. | `LOCAL` |
| Classifier | `ngram_classifier`: character n-gram TF-IDF with logistic regression | Strong | `LOCAL` |
| Semantic | `llm_scam` and `llm_suspicious`, with structured JSON output | Strong | `EXPENSIVE` |

The `url_blocklist` check reads a local snapshot of the fraudulent-URL datasets that Taiwan's 165 Anti-Fraud Hotline publishes on data.gov.tw. `python -m tools.fetch_blocklist` downloads and merges them.

```mermaid
flowchart LR
    M[Request] --> N["build_document()<br/>normalise, split sentences, record offsets"]
    N --> L["LOCAL: always runs<br/>URL, rules, classifier"]
    L --> SC{"Hard evidence found<br/>and quotation did not match?"}
    SC -->|yes| SK[Short-circuit: semantic layer recorded as SKIPPED]
    SC -->|no| E[EXPENSIVE: semantic layer, LLM]
    SK --> S
    E --> S
    S["compute_score, then max per group, then sigmoid<br/>compute_confidence, then min(base, *caps)<br/>resolve_type"] --> V["Verdict<br/>probability, confidence, type, reasons"]
```

Behaviour that the code enforces:

- A short-circuit skips only the `EXPENSIVE` stage. The `LOCAL` stage always runs in full.
- A `quotation` match cancels the short-circuit. Anti-fraud awareness posts quote scam wording, so they often match more Tier A rules than real scams do.
- `compute_confidence()` does not receive the `Score`, so confidence cannot be derived from the probability.
- The pipeline assembles reasons from the `detail` field of each result with `hit=True`, plus a quote of the original text. The display layer does not write its own sentences.
- A missing weight, an out-of-range offset, or a failed RDAP lookup is never turned into a zero or an empty value. The code handles each case separately or lets the `KeyError` propagate.

### Module boundary

`scam_guard/` is a pure-function core. It does no I/O and must not import `gradio`, `fastapi`, `linebot`, `urllib`, `socket`, or similar modules. The ruff `banned-api` setting in `pyproject.toml` enforces this rule, and the CI lint step runs it. The core has no runtime dependencies (`dependencies = []`).

```
scam_guard/     Detection core (pure functions): pipeline, rules/, url*, ngram, scoring, confidence, llm/, tables/
llm_runtime/    LLM runtimes: gemini.py (cloud), llama_cpp_runtime.py (local)
api/            REST API (FastAPI)
clients/line/   LINE Messaging API webhook
clients/web/    Single-server web demo
net/            RDAP lookups on the request path (off by default)
tools/          Data fetching before deployment, and evaluation (tools/eval/)
docs/           GitHub Pages site (Pyodide build)
app.py          Gradio interface
```

## Ways to run it

The same `scam_guard` package runs behind five interfaces. If `GEMINI_API_KEY` is set, the server-side interfaces use Gemini for the semantic layer. Without the key, they run the first three layers only.

| Interface | Command | Semantic layer |
|-----------|---------|----------------|
| Browser demo | GitHub Pages with Gradio-Lite and Pyodide, no server | In-browser model through transformers.js (`onnx-community/gemma-3-1b-it-ONNX`) |
| Gradio | `python app.py` (port 7860) | Gemini |
| REST API | `uvicorn api.app:app --port 8000` | Gemini |
| Web demo | `uvicorn clients.web.app:app --port 8100` | Gemini |
| LINE bot | `uvicorn clients.line.app:app --port 8000` | Gemini |

## Install and run locally

You need Python 3.11 or later.

1. Install the package with the extras for the interfaces you want:

	```bash
	pip install -e ".[dev,demo,api,line,web]"
	```

2. Put secrets in a `.env` file. The repository ignores `.env`. Do not commit it.

	```bash
	# .env
	GEMINI_API_KEY=<your Gemini API key>
	GEMINI_MODEL=gemini-3.5-flash-lite
	LINE_CHANNEL_SECRET=<your channel secret>
	LINE_CHANNEL_ACCESS_TOKEN=<your channel access token>
	```

3. Load the variables and start the Gradio interface:

	```bash
	set -a; . ./.env; set +a
	python app.py
	```

4. To expose the local server over HTTPS, start a Cloudflare quick tunnel:

	```bash
	cloudflared tunnel --url http://localhost:7860
	```

	The tunnel prints a temporary `https://<random>.trycloudflare.com` address. The address changes each time the tunnel restarts.

### Connect the LINE bot

1. Start the LINE server and a tunnel:

	```bash
	uvicorn clients.line.app:app --port 8000
	cloudflared tunnel --url http://localhost:8000
	```

2. In the LINE Developers Console, open your channel, then **Messaging API**. Set **Webhook URL** to `https://<tunnel>.trycloudflare.com/callback`.
3. Click **Verify**. The console reports status 200.
4. Turn on **Use webhook**.

If you restart the tunnel, update the webhook URL with the new address.

### Choose a Gemini model

`GEMINI_MODEL` selects the model. The project calls `generateContent` with a JSON schema, so it needs a model from the flash or flash-lite family. The default is `gemini-3.5-flash-lite`. To list the models that your key can call:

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

The API has two endpoints, `POST /check` and `GET /health`. The generated schema is at `/docs`.

- `POST /check` always returns 200, including when the pipeline abstains. Read the `abstained` boolean. Do not compare `scam_probability` with a number, because it is `null` when the pipeline abstains.
- `evidence` can contain quotes of the original message. The service does not log them, and callers should not log them either.
- The API has no authentication and no rate limit, by design. Put it behind network access control before you expose it. An open endpoint lets anyone tune scam wording against the detector.

## Development

```bash
pip install -e ".[dev]"
python3 -m pytest -q        # full test suite, no network needed
python3 -m ruff check .     # lint, including the module boundary
```

The tests need no network, no model files, and no GPU. Tests that depend on operator-local data in `data/testset/`, `datasets/`, or `results/` are skipped when the data is absent.

Before deployment, fetch the local snapshots: `python -m tools.fetch_psl`, `python -m tools.fetch_blocklist`, and `python -m tools.fetch_rdap_bootstrap`. Only `domain_age` needs the RDAP bootstrap.

GitHub Actions runs two workflows. `ci.yml` installs the `dev`, `demo`, `llm`, and `eval` extras, then runs ruff and pytest. `pages.yml` builds and deploys the browser demo on every push to `main` and once a week.

## Status and limitations

- The semantic layer works. The server-side interfaces call Gemini through `llm_runtime/gemini.py`. The browser demo runs a model on the device through transformers.js. If the LLM call fails, the whole verdict fails and the interface shows an error. The pipeline does not fall back to a partial verdict.
- Most weights in `scam_guard/tables/weights.toml` are placeholders (`basis = "placeholder"`). The probability is monotonic, but it is not calibrated. Evaluation on the full test set, with Wilson intervals and confusion matrices, is in progress. Reports from 2026-09-15 are in `data/reports/`.
- `domain_age` is off by default. It is the only check that makes a network call. It cannot look up `.tw` domains, because the `.tw` RDAP server accepts only HTTP/2 and `net/` uses only the Python standard library.

## Licence

The code is under the MIT licence. See `LICENSE`.

The contents of `testset/` are under CC BY-SA 4.0, not MIT. They hold public article IDs and SHA-256 digests from [Cofacts](https://cofacts.tw), a Taiwanese community fact-checking database. See `testset/LICENSE-DATA`.

---

## 繁體中文

[English](#scam-guard) · 繁體中文

台灣中文詐騙訊息偵測。輸入一則訊息（或一整串轉傳對話），輸出三件事：

1. 詐騙可能性（`scam_probability`）。
2. 信心值（`confidence`），與可能性分開計算。
3. 逐條依據，每條指回訊息裡的某個句子。

信心低於 `0.40` 時 `scam_probability` 回 `None`（棄權）。

### 架構

`scam_guard.pipeline.detect()` 是唯一入口。registry、權重表、上限都由呼叫端傳入，沒有模組層級的全域狀態。四層偵測由便宜到昂貴：

| 層 | 檢查 | 訊號 | Stage |
|----|------|------|-------|
| 網址 | `url_blocklist`（165 反詐騙諮詢專線的涉詐網址資料集）、短網址、TLD、host、品牌 | 黑名單確切命中是硬證據，其餘軟 | `LOCAL` |
| 規則 | `speech_act`（21 條）、`evasion`（5）、`quotation` | Tier A 硬，Tier B 軟 | `LOCAL` |
| 分類器 | `ngram_classifier`（char_wb TF-IDF 加 LR，零依賴推論） | strong | `LOCAL` |
| 語意 | `llm_scam`、`llm_suspicious`（結構化 JSON 輸出） | strong | `EXPENSIVE` |

- 短路只跳過 `EXPENSIVE`，`LOCAL` 一律全跑。
- `quotation` 命中時取消短路：防詐宣導文命中的 Tier A 規則常比真詐騙多。
- `compute_confidence()` 不接收 `Score`。
- 依據由 `hit=True` 結果的 `detail` 加原文片段組成，呈現層不自己寫句子。
- 未登錄權重、越界座標、RDAP 問不到都不當成 0 或空值。

`scam_guard/` 是純函式核心，不做 I/O，`pyproject.toml` 的 ruff `banned-api` 擋住介面層與網路套件的 import。目錄見英文版。

### 執行

| 介面 | 指令 | 語意層 |
|------|------|--------|
| 瀏覽器 demo | GitHub Pages（Gradio-Lite、Pyodide，無伺服器） | 裝置內 transformers.js |
| Gradio | `python app.py`（:7860） | Gemini |
| REST API | `uvicorn api.app:app --port 8000` | Gemini |
| web demo | `uvicorn clients.web.app:app --port 8100` | Gemini |
| LINE bot | `uvicorn clients.line.app:app --port 8000` | Gemini |

沒有 `GEMINI_API_KEY` 時伺服器端只跑前三層。安裝：`pip install -e ".[dev,demo,api,line,web]"`；機密放 gitignored 的 `.env`。cloudflared tunnel、LINE webhook 設定、Gemini 模型清單的步驟同英文版。

REST API：`POST /check` 一律回 200（含棄權），讀 `abstained`，不要對 `scam_probability` 做數值比較。服務沒有認證與限流，要先放在網路層存取控制後面才能公開。

### 開發

```bash
pip install -e ".[dev]"
python3 -m pytest -q
python3 -m ruff check .
```

### 現況與限制

- 語意層已接上；LLM 呼叫失敗時整體判定失敗，不給降級判定。
- `weights.toml` 多數權重是佔位值，可能性只保證單調、未校準；完整測試集評測進行中，2026-09-15 的報告在 `data/reports/`。
- `domain_age` 預設不啟用，查不到 `.tw` 網域（RDAP 只走 HTTP/2，`net/` 只用標準庫）。

### 授權

程式碼 MIT（見 `LICENSE`）。`testset/` 是 CC BY-SA 4.0（取自 [Cofacts](https://cofacts.tw)，見 `testset/LICENSE-DATA`）。
