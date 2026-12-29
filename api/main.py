"""FastAPI server for Qwen3 Financial Intelligence Copilot."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Cookie, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from api import auth, db, property as prop
from api.answer import answer_query as run_agent_query
from tools.market_tools import TOOL_DEFINITIONS, TOOL_REGISTRY, execute_tool_call, get_current_date_str

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("qwen_financial.api")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

DEFAULT_WATCHLIST = [
    {"symbol": "NABIL", "name": "Nabil Bank Ltd.", "market": "NEPSE", "prompt": "Check NEPSE NABIL live share price and recent news"},
    {"symbol": "NTC", "name": "Nepal Telecom", "market": "NEPSE", "prompt": "Check NEPSE NTC live share price and dividend news"},
    {"symbol": "NVDA", "name": "NVIDIA Corp.", "market": "NASDAQ", "prompt": "What is NVDA trading at on Wall Street and its P/E ratio?"},
    {"symbol": "AAPL", "name": "Apple Inc.", "market": "NASDAQ", "prompt": "Check AAPL stock price and recent Wall Street headlines"},
    {"symbol": "VNQ", "name": "Vanguard Real Estate", "market": "REIT", "prompt": "How is VNQ REIT performing and what is the real estate outlook?"},
]

DEFAULT_PROMPT_CARDS = [
    {
        "tag": "NEPSE & MeroShare",
        "title": "Dividends, Bonus & IPOs",
        "desc": "Fetch latest corporate actions, book closures, and ShareSansar notices.",
        "prompt": "Show latest NEPSE dividend, bonus share, and IPO updates from ShareSansar and MeroShare",
    },
    {
        "tag": "NEPSE Live",
        "title": "Market Status & Top Gainers",
        "desc": "Live NEPSE session status and leading movers across sectors.",
        "prompt": "Check NEPSE market status and top gainers today",
    },
    {
        "tag": "Wall Street",
        "title": "US Equities & Indices",
        "desc": "Real-time quotes, P/E ratios, 52-week ranges, and market headlines.",
        "prompt": "What is NVDA and ^GSPC trading at right now on Wall Street?",
    },
    {
        "tag": "Real Estate & Web",
        "title": "Property & REIT Research",
        "desc": "Combine REIT market quotes with live open-internet property reports.",
        "prompt": "Search the internet for Kathmandu real estate trends and VNQ REIT outlook",
    },
]

app = FastAPI(
    title="Qwen3 Financial Intelligence API",
    version="0.2.0",
    description="Dynamic live financial copilot for NEPSE, Wall Street, Real Estate, and Open-Web Search.",
)

allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": "An unexpected server error occurred."},
    )


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    max_turns: int = Field(default=5, ge=1, le=8)

    @field_validator("query")
    @classmethod
    def validate_non_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Query cannot be blank or whitespace only.")
        return cleaned


class ToolRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


def _load_dynamic_watchlist() -> list[dict[str, str]]:
    raw = os.getenv("WATCHLIST_JSON", "").strip()
    if not raw:
        return DEFAULT_WATCHLIST
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        logger.warning("Invalid WATCHLIST_JSON env var; using default watchlist.")
    return DEFAULT_WATCHLIST


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(index_path)


@app.get("/privacy", include_in_schema=False)
async def privacy() -> FileResponse:
    return FileResponse(WEB_DIR / "privacy.html")


app.include_router(auth.router)
app.include_router(prop.router)


@app.get("/properties", include_in_schema=False)
async def properties_page() -> FileResponse:
    return FileResponse(WEB_DIR / "properties.html")


@app.on_event("startup")
def init_properties() -> None:
    try:
        db._run(prop.SCHEMA)
    except Exception as exc:
        print(f"Property table not ready: {exc}")


@app.get("/health")
async def health_check() -> dict[str, Any]:
    llm_url = os.getenv("LLM_BASE_URL", "").strip()
    return {
        "status": "ok",
        "as_of_date": get_current_date_str(),
        "llm_configured": bool(llm_url),
        "llm_model": os.getenv("LLM_MODEL", "qwen3-4b-financial") if llm_url else "tools_only_fallback",
        "tools_count": len(TOOL_REGISTRY),
    }


@app.get("/v1/config")
async def get_ui_config() -> dict[str, Any]:
    """Dynamic configuration endpoint consumed by the frontend."""
    llm_url = os.getenv("LLM_BASE_URL", "").strip()
    return {
        "app_name": os.getenv("APP_NAME", "ArthaAI"),
        "as_of_date": get_current_date_str(),
        "llm_configured": bool(llm_url),
        "llm_model": os.getenv("LLM_MODEL", "qwen3-4b-financial") if llm_url else "Tools-Only Mode",
        "tools_count": len(TOOL_REGISTRY),
        "watchlist": await asyncio.to_thread(db.get_default, "watchlist", _load_dynamic_watchlist()),
        "prompt_cards": await asyncio.to_thread(db.get_default, "prompt_cards", DEFAULT_PROMPT_CARDS),
    }


@app.get("/v1/tools")
async def list_tools() -> dict[str, Any]:
    return {"tools": TOOL_DEFINITIONS}


@app.post("/v1/tools/{tool_name}")
async def run_tool(tool_name: str, body: ToolRequest) -> dict[str, Any]:
    if os.getenv("ENABLE_TOOL_API") != "1":  # curl_webpage would fetch any URL
        raise HTTPException(status_code=404, detail="Not found")
    if tool_name not in TOOL_REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown tool '{tool_name}'. Available: {list(TOOL_REGISTRY)}",
        )
    raw = execute_tool_call(tool_name, body.arguments)
    return json.loads(raw)


@app.post("/v1/chat")
async def chat(
    body: ChatRequest, request: Request, tasks: BackgroundTasks, session: str | None = Cookie(None)
) -> dict[str, Any]:
    user = await asyncio.to_thread(auth.current_user, session)
    key, hourly = (f"user:{user['id']}", "USER_HOURLY_LIMIT") if user else (f"ip:{auth.client_ip(request)}", "ANON_HOURLY_LIMIT")
    await asyncio.to_thread(auth.limit, key, int(os.getenv(hourly, "60" if user else "10")), 3600)
    await asyncio.to_thread(auth.limit, "global", int(os.getenv("GLOBAL_DAILY_LIMIT", "1000")), 86400)
    try:
        result = await run_agent_query(body.query, max_turns=body.max_turns)
    except ValueError as val_err:
        raise HTTPException(status_code=422, detail=str(val_err)) from val_err
    if user:  # anonymous questions are never stored
        tasks.add_task(db.log_query, user["id"], body.query, result.get("answer", ""))
    return result


class State(BaseModel):
    history: list[str] = Field(default_factory=list, max_length=50)
    tickers: list[str] = Field(default_factory=list, max_length=50)


@app.on_event("startup")
def init_db() -> None:
    db.init({"watchlist": _load_dynamic_watchlist(), "prompt_cards": DEFAULT_PROMPT_CARDS})


@app.get("/v1/state")
def read_state(session: str | None = Cookie(None)) -> dict[str, Any]:
    uid = auth.require_user(session)["id"]
    try:
        return {"state": db.get_state(uid)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc


@app.put("/v1/state")
def write_state(body: State, session: str | None = Cookie(None)) -> dict[str, bool]:
    uid = auth.require_user(session)["id"]
    try:
        db.save_state(uid, body.history, body.tickers)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return {"ok": True}
