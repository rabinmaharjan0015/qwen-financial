"""Remote Postgres storage (Neon). Without DATABASE_URL the app still runs."""
from __future__ import annotations

import logging
import os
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
