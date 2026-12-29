"""Accounts, cookie sessions and rate limits, stored in Postgres."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid

from fastapi import APIRouter, Cookie, HTTPException, Request, Response
from pydantic import BaseModel, Field

from api import db

router = APIRouter()
DAYS = 30
_memory: dict[tuple[str, int], int] = {}


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def client_ip(request: Request) -> str:
    # Behind a proxy, the LAST forwarded entry is the one the proxy added.
    fwd = request.headers.get("x-forwarded-for", "")
    if os.getenv("TRUST_PROXY") == "1" and fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def limit(key: str, maximum: int, seconds: int) -> None:
    """Fixed-window limit. Falls back to process memory if the database is down."""
    window = int(time.time()) // seconds
    try:
        count = db._run(
            """INSERT INTO rate_limits AS r VALUES (%s, %s, 1)
               ON CONFLICT (key, win) DO UPDATE SET hits = r.hits + 1 RETURNING hits""",
            (key, window), fetch=True)[0]
    except Exception:
        count = _memory[(key, window)] = _memory.get((key, window), 0) + 1
    if count > maximum:
        wait = seconds - int(time.time()) % seconds
        raise HTTPException(429, f"Too many requests. Try again in {wait} seconds.",
                            headers={"Retry-After": str(wait)})


def current_user(session: str | None) -> dict | None:
    if not session:
        return None
    try:
        row = db._run(
            """SELECT u.id, u.email FROM sessions s JOIN users u ON u.id = s.user_id
               WHERE s.token_hash = %s AND s.expires_at > now()""",
            (_digest(session),), fetch=True)
    except Exception:
        return None
    return {"id": str(row[0]), "email": row[1]} if row else None


def require_user(session: str | None) -> dict:
    user = current_user(session)
    if not user:
        raise HTTPException(401, "Please sign in.")
    return user


class Credentials(BaseModel):
    email: str = Field(..., max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(..., min_length=10, max_length=128)


def _start_session(response: Response, user_id: str) -> None:
    token = secrets.token_urlsafe(32)
    db._run("INSERT INTO sessions VALUES (%s, %s, now() + make_interval(days => %s))",
            (_digest(token), user_id, DAYS))
    response.set_cookie("session", token, max_age=DAYS * 86400, httponly=True,
                        samesite="lax", secure=os.getenv("COOKIE_SECURE", "1") == "1")


@router.post("/v1/auth/register")
def register(body: Credentials, request: Request, response: Response) -> dict:
    limit(f"auth:{client_ip(request)}", 10, 900)
    salt, user_id, email = secrets.token_bytes(16), str(uuid.uuid4()), body.email.lower()
    row = db._run(
        """INSERT INTO users VALUES (%s, %s, %s) ON CONFLICT (email) DO NOTHING RETURNING id""",
        (user_id, email, f"{salt.hex()}${_hash(body.password, salt)}"), fetch=True)
    if not row:
        raise HTTPException(409, "That email is already registered.")
    _start_session(response, user_id)
    return {"email": email}


@router.post("/v1/auth/login")
def login(body: Credentials, request: Request, response: Response) -> dict:
    email = body.email.lower()
    limit(f"auth:{client_ip(request)}", 10, 900)
    row = db._run("SELECT id, password FROM users WHERE email = %s", (email,), fetch=True)
    salt, stored = (row[1] if row else "00$00").split("$")
    if not hmac.compare_digest(_hash(body.password, bytes.fromhex(salt)), stored):
        raise HTTPException(401, "Wrong email or password.")
    _start_session(response, str(row[0]))
    return {"email": email}


@router.post("/v1/auth/logout")
def logout(response: Response, session: str | None = Cookie(None)) -> dict:
    if session:
        db._run("DELETE FROM sessions WHERE token_hash = %s", (_digest(session),))
    response.delete_cookie("session")
    return {"ok": True}


@router.get("/v1/auth/me")
def me(session: str | None = Cookie(None)) -> dict:
    user = current_user(session)
    return {"email": user["email"] if user else None}


@router.delete("/v1/history")
def delete_history(q: str | None = None, session: str | None = Cookie(None)) -> dict:
    user = require_user(session)
    db._run("DELETE FROM query_log WHERE client_id = %s AND (%s::text IS NULL OR query = %s)",
            (user["id"], q, q))
    return {"ok": True}


@router.delete("/v1/account")
def delete_account(response: Response, session: str | None = Cookie(None)) -> dict:
    uid = require_user(session)["id"]
    for table, column in (("query_log", "client_id"), ("user_state", "client_id"), ("users", "id")):
        db._run(f"DELETE FROM {table} WHERE {column} = %s", (uid,))
    response.delete_cookie("session")
    return {"ok": True}
