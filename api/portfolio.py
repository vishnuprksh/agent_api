import os
import json
import math
import httpx
import asyncpg
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
import uuid

router = APIRouter(prefix="/portfolio")

DATABASE_URL = os.getenv("DATABASE_URL")


def _fix_db_url(url: str) -> str:
    """asyncpg requires postgresql:// not postgres://"""
    if url and url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


async def _get_conn():
    url = _fix_db_url(DATABASE_URL)
    if not url:
        raise HTTPException(500, "DATABASE_URL not configured. Add a PostgreSQL database in Render.")
    return await asyncpg.connect(url)


async def init_db():
    """Create tables if they don't exist. Called at app startup."""
    if not DATABASE_URL:
        return
    conn = await _get_conn()
    try:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_sessions (
                id          TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL,
                created_at  TIMESTAMPTZ DEFAULT NOW(),
                suggestions JSONB NOT NULL,
                total_capital NUMERIC DEFAULT 10000
            );
            CREATE TABLE IF NOT EXISTS trades (
                id                TEXT PRIMARY KEY,
                user_id           TEXT NOT NULL,
                symbol            TEXT NOT NULL,
                name              TEXT,
                shares            NUMERIC NOT NULL,
                buy_price         NUMERIC NOT NULL,
                allocation_amount NUMERIC,
                target_price      NUMERIC,
                bought_at         TIMESTAMPTZ DEFAULT NOW(),
                session_id        TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_trades_user    ON trades(user_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_user  ON portfolio_sessions(user_id);
        """)
    finally:
        await conn.close()


# ── Request models ─────────────────────────────────────────────────────────────

class SessionSaveRequest(BaseModel):
    user_id: str
    suggestions: dict


class BuyRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    symbol: str
    name: str
    shares: float
    buy_price: float
    allocation_amount: float
    target_price: Optional[float] = None


class SellRequest(BaseModel):
    trade_id: str
    user_id: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

_YF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://finance.yahoo.com",
    "Referer": "https://finance.yahoo.com/",
}


@router.get("/price/{symbol}")
async def get_price(symbol: str):
    """Proxy Yahoo Finance for live NSE stock price — appends .NS suffix if needed."""
    sym = symbol.upper().rstrip(".")
    # NSE stocks on Yahoo Finance require .NS suffix
    yf_sym = sym if sym.endswith(".NS") or sym.endswith(".BO") else f"{sym}.NS"

    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        # Try v8 chart endpoint first, then v7 quote as fallback
        for url in [
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_sym}?interval=1d&range=5d",
            f"https://query2.finance.yahoo.com/v8/finance/chart/{yf_sym}?interval=1d&range=5d",
        ]:
            try:
                r = await client.get(url, headers=_YF_HEADERS)
                if r.status_code != 200:
                    continue
                data = r.json()
                result = (data.get("chart") or {}).get("result")
                if not result:
                    continue
                meta = result[0]["meta"]
                price = meta.get("regularMarketPrice") or meta.get("previousClose", 0)
                prev = meta.get("chartPreviousClose") or meta.get("previousClose") or price
                change = round(price - prev, 4)
                change_pct = round(change / prev * 100, 2) if prev else 0
                return {
                    "symbol": sym,
                    "yf_symbol": yf_sym,
                    "price": price,
                    "previous_close": prev,
                    "change": change,
                    "change_percent": change_pct,
                    "currency": meta.get("currency", "INR"),
                    "market_state": meta.get("marketState", "CLOSED"),
                }
            except Exception:
                continue

        raise HTTPException(502, f"Price unavailable for {sym} — Yahoo Finance did not respond")


@router.post("/session")
async def save_session(req: SessionSaveRequest):
    """Persist the agent's stock-pick suggestions."""
    session_id = uuid.uuid4().hex
    conn = await _get_conn()
    try:
        await conn.execute(
            "INSERT INTO portfolio_sessions(id, user_id, suggestions) VALUES($1, $2, $3::jsonb)",
            session_id, req.user_id, json.dumps(req.suggestions),
        )
    finally:
        await conn.close()
    return {"session_id": session_id}


@router.post("/buy")
async def buy_stock(req: BuyRequest):
    """Record a simulated buy trade."""
    trade_id = uuid.uuid4().hex
    conn = await _get_conn()
    try:
        await conn.execute(
            """INSERT INTO trades
               (id, user_id, symbol, name, shares, buy_price, allocation_amount, target_price, session_id)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)""",
            trade_id, req.user_id, req.symbol.upper(), req.name,
            req.shares, req.buy_price, req.allocation_amount, req.target_price, req.session_id,
        )
    finally:
        await conn.close()
    return {"trade_id": trade_id, "status": "bought"}


@router.get("/holdings/{user_id}")
async def get_holdings(user_id: str):
    """All open simulated positions for a user."""
    conn = await _get_conn()
    try:
        rows = await conn.fetch(
            "SELECT * FROM trades WHERE user_id = $1 ORDER BY bought_at DESC",
            user_id,
        )
        result = []
        for r in rows:
            d = dict(r)
            # Convert non-serialisable types
            if isinstance(d.get("bought_at"), datetime):
                d["bought_at"] = d["bought_at"].isoformat()
            for k in ("shares", "buy_price", "allocation_amount", "target_price"):
                if d.get(k) is not None:
                    d[k] = float(d[k])
            result.append(d)
        return result
    finally:
        await conn.close()


@router.get("/history/{user_id}")
async def get_history(user_id: str):
    """Past AI suggestion sessions for a user (last 10)."""
    conn = await _get_conn()
    try:
        rows = await conn.fetch(
            """SELECT id, user_id, created_at, suggestions, total_capital
               FROM portfolio_sessions WHERE user_id = $1
               ORDER BY created_at DESC LIMIT 10""",
            user_id,
        )
        result = []
        for r in rows:
            d = dict(r)
            if isinstance(d.get("created_at"), datetime):
                d["created_at"] = d["created_at"].isoformat()
            if d.get("total_capital") is not None:
                d["total_capital"] = float(d["total_capital"])
            if isinstance(d.get("suggestions"), str):
                d["suggestions"] = json.loads(d["suggestions"])
            result.append(d)
        return result
    finally:
        await conn.close()


@router.delete("/trade/{trade_id}")
async def delete_trade(trade_id: str, user_id: str):
    """Remove a trade (close position)."""
    conn = await _get_conn()
    try:
        result = await conn.execute(
            "DELETE FROM trades WHERE id = $1 AND user_id = $2",
            trade_id, user_id,
        )
        deleted = int(result.split()[-1])
        if deleted == 0:
            raise HTTPException(404, "Trade not found or not owned by user")
    finally:
        await conn.close()
    return {"status": "closed"}
