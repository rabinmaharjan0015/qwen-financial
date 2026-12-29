# Qwen3 Financial Analyst & Live Internet Agent (Google Colab T4)

Train **Qwen3-4B** (`unsloth/Qwen3-4B-Instruct-2507`) on a free **Google Colab T4 GPU (15 GB VRAM)** using 4-bit QLoRA, and connect it to live internet tools for **NEPSE**, **Wall Street**, **Real Estate**, and **global financial news**.

## Why Fine-Tuning + Live Tools?
- **Fine-tuning (Colab QLoRA)** teaches Qwen3 financial terminology, structured analysis style, and accurate tool-calling behavior.
- **Live internet tools** (`yfinance`, `nepse-data-api`, `ddgs`) give the model real-time stock prices, market status, REIT quotes, and current news—which static model weights alone cannot provide.

## Project Structure
- [`qwen3_financial_colab.ipynb`](qwen3_financial_colab.ipynb) — End-to-end Google Colab notebook (install, 4-bit QLoRA training, LoRA saving, and live tool-calling agent).
- [`tools/market_tools.py`](tools/market_tools.py) — Reusable live market & web search tools (`get_wall_street_stock`, `get_nepse_stock`, `get_real_estate_market`, `search_financial_web`).
- [`data/financial_training_data.jsonl`](data/financial_training_data.jsonl) — Starter tool-calling & financial Q&A dataset in Qwen3 chat format.

## Quick Start in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `qwen3_financial_colab.ipynb`.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. *(Optional)* Upload `data/financial_training_data.jsonl` to Colab under `data/financial_training_data.jsonl` (if omitted, the notebook uses built-in starter examples).
4. Run the cells top to bottom.

> **Note on NEPSE from Colab:** Colab VMs run outside Nepal, and NEPSE's unofficial API endpoints may occasionally block or timeout from non-Nepal IPs. `get_nepse_stock` automatically falls back to live DuckDuckGo web search (`merolagani` / `sharesansar` / `nepalstock`) when that happens.

## Phase 1 Product App (FastAPI + Web UI)
Run the API and interactive web copilot locally:

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000` in your browser.

### Connect Your Fine-Tuned Qwen3 Model (Ollama or vLLM)
By default, the server runs in **Tools-Only Mode** (deterministic routing to live tools). To connect your fine-tuned Qwen3 model (e.g., exported from Colab to Ollama or served via vLLM):

```bash
export LLM_BASE_URL="http://localhost:11434/v1"   # or your vLLM endpoint
export LLM_MODEL="qwen3-4b-financial"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Product setup (accounts, database, agentic search)
```bash
pip install -r requirements.txt
export DATABASE_URL='postgresql://...?sslmode=require'   # free Neon database
export LLM_BASE_URL=http://localhost:11434/v1            # Ollama or vLLM
export LLM_MODEL=qwen3:4b
export LLM_API_KEY=EMPTY                                 # your vLLM key, if set
export COOKIE_SECURE=0                                   # only for plain http://localhost
uvicorn api.main:app --port 8000
```
`.env` is not loaded automatically: export the variables or set them on your host.
Behind a proxy or tunnel set `TRUST_PROXY=1`. See `.env.example` for rate limits.
`api/answer.py` lets the model plan its own searches.

## SearXNG (optional, recommended)
```bash
export SEARXNG_SECRET=$(openssl rand -hex 32)
docker compose -f docker-compose.searxng.yml up -d
export SEARXNG_URL=http://localhost:8080
```

## Daily collector
Run `python -m api.collector` with the same environment variables as the app.
Schedule it with cron (use full paths, and put the variables in a private env file):
`0 19 * * * cd /path/qwen-financial && set -a && . ./prod.env && python3 -m api.collector >> collector.log 2>&1`

## Firecrawl (optional, self-hosted, no token)
See Firecrawl's SELF_HOST.md, set `USE_DB_AUTHENTICATION=false`, then `export FIRECRAWL_URL=http://localhost:3002`.

## Property search
Run `python -m api.property` daily (needs Firecrawl, the model and DATABASE_URL), then open `/properties`.
