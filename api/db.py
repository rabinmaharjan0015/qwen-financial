"""Remote Postgres storage (Neon). Without DATABASE_URL the app still runs."""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import date
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

log = logging.getLogger("qwen_financial.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS defaults (key text PRIMARY KEY, value jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS user_state (
  client_id uuid PRIMARY KEY, history jsonb NOT NULL DEFAULT '[]',
  tickers jsonb NOT NULL DEFAULT '[]', updated_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS query_log (
  id bigserial PRIMARY KEY, client_id uuid, query text NOT NULL, answer text,
  created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS users (id uuid PRIMARY KEY, email text UNIQUE NOT NULL, password text NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (token_hash text PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE, expires_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS rate_limits (key text, win bigint, hits int NOT NULL, PRIMARY KEY (key, win));
CREATE TABLE IF NOT EXISTS prices (symbol text, day date, data jsonb NOT NULL, PRIMARY KEY (symbol, day));
CREATE TABLE IF NOT EXISTS seen_pages (url text PRIMARY KEY);
CREATE TABLE IF NOT EXISTS actions (id bigserial PRIMARY KEY, symbol text NOT NULL, kind text NOT NULL,
  ratio text NOT NULL, status text NOT NULL, event_date text NOT NULL, source_url text NOT NULL,
  found_at date NOT NULL DEFAULT current_date,
  UNIQUE (symbol, kind, ratio, status, event_date));
DELETE FROM query_log WHERE created_at < now() - interval '90 days';
DELETE FROM sessions WHERE expires_at < now();
"""


def _run(sql: str, params: tuple = (), fetch: bool = False) -> Any:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    with psycopg.connect(url, connect_timeout=10, client_encoding="utf8") as conn:  # commits on exit
        cur = conn.execute(sql, params or None)
        return cur.fetchone() if fetch else None


def init(defaults: dict[str, list]) -> None:
    """Create tables and seed default lists once. Later edits in the DB are kept."""
    try:
        _run(SCHEMA)
        for key, value in defaults.items():
            _run("INSERT INTO defaults VALUES (%s, %s) ON CONFLICT DO NOTHING", (key, Jsonb(value)))
    except Exception as exc:
        log.warning("Database not ready: %s", exc)


def get_default(key: str, fallback: list) -> list:
    try:
        row = _run("SELECT value FROM defaults WHERE key = %s", (key,), fetch=True)
        return row[0] if row else fallback
    except Exception as exc:
        log.warning("Using built-in %s: %s", key, exc)
        return fallback


def get_state(client_id: str) -> dict | None:
    row = _run("SELECT history, tickers FROM user_state WHERE client_id = %s", (client_id,), fetch=True)
    return {"history": row[0], "tickers": row[1]} if row else None


def save_state(client_id: str, history: list[str], tickers: list[str]) -> None:
    _run("""INSERT INTO user_state (client_id, history, tickers) VALUES (%s, %s, %s)
            ON CONFLICT (client_id) DO UPDATE
            SET history = EXCLUDED.history, tickers = EXCLUDED.tickers, updated_at = now()""",
         (client_id, Jsonb(history), Jsonb(tickers)))


def log_query(client_id: str | None, query: str, answer: str) -> None:
    try:
        _run("INSERT INTO query_log (client_id, query, answer) VALUES (%s, %s, %s)",
             (client_id, query, answer))
    except Exception as exc:
        log.warning("Query not logged: %s", exc)


def _stale(day: date) -> str:
    age = (date.today() - day).days
    limit = int(os.getenv("MAX_PRICE_AGE_DAYS", "4"))
    return f" (OLD: {age} days, not the current price)" if age > limit else ""


def market_records(question: str) -> list[dict]:
    """Stored records for any symbol named in the question, as answer sources."""
    words = list({w.upper() for w in re.findall(r"[A-Za-z0-9]{2,10}", question)})
    try:
        url = os.environ["DATABASE_URL"]
        with psycopg.connect(url, connect_timeout=10, client_encoding="utf8") as conn:
            actions = conn.execute(
                """SELECT symbol, kind, ratio, status, event_date, source_url, found_at FROM actions
                   WHERE symbol = ANY(%s) ORDER BY found_at DESC, id DESC LIMIT 8""", (words,)).fetchall()
            prices = conn.execute(
                """SELECT DISTINCT ON (symbol) symbol, day, data FROM prices
                   WHERE symbol = ANY(%s) ORDER BY symbol, day DESC""", (words,)).fetchall()
    except Exception as exc:
        log.warning("No stored market data: %s", exc)
        return []
    out = [{"url": a[5], "title": f"Stored record for {a[0]} (auto-extracted, found {a[6]})",
            "text": f"{a[1]}; ratio: {a[2] or 'not stated'}; status: {a[3]}; date: {a[4] or 'not stated'}"}
           for a in actions]
    out += [{"url": "stored NEPSE price data", "title": f"{p[0]} price for {p[1]}" + _stale(p[1]),
             "text": json.dumps(p[2], ensure_ascii=False)[:600]} for p in prices]
    return out
