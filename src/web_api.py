"""
Flask dashboard server.

Serves dashboard.html at / and live JSON data at /api/data.
A background thread refreshes data from IBKR + Supabase every 5 seconds.

Run:
    python -m src.web_api
"""

import asyncio
import copy
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, send_file
from flask_cors import CORS

from src.config import config
from src.data.ibkr_connector import IBKRConnector
from src.data.database import Database
from src.models.news_analyzer import NewsAnalyzer
from src.utils.filters import TradingFilters
from src.utils.logger import get_logger
from src.utils.paths import data_path
from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.volume_breakout import VolumeBreakoutStrategy
from src.strategies.fibonacci_pullback import FibonacciPullbackStrategy
from src.strategies.smart_money_flow import SmartMoneyFlowStrategy

logger = get_logger("web_api")

# Build symbol → [strategy short-names] mapping from class attributes.
# Done once at import time — no RiskManager needed.
_SYMBOL_STRATEGIES: dict[str, list[str]] = {}
for _cls in (
    TrendFollowingStrategy, MeanReversionStrategy, BreakoutStrategy,
    MomentumStrategy, VolumeBreakoutStrategy,
    FibonacciPullbackStrategy, SmartMoneyFlowStrategy,
):
    _short = _cls.__name__.replace("Strategy", "")
    for _sym in _cls.SUPPORTED_SYMBOLS:
        _SYMBOL_STRATEGIES.setdefault(_sym, []).append(_short)

app = Flask(__name__)
CORS(app)

_ROOT = Path(__file__).parent.parent
_DATA_FILE = data_path("dashboard_data.json")

# Shared state — written by background thread, read by Flask routes
_dashboard_data: dict = {"connected": False, "timestamp": None}
_news_cache: dict | None = None          # cached NewsContext as dict
_news_date: str | None = None            # date string of cached news


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_file(_ROOT / "dashboard.html")


@app.route("/api/data")
def get_data():
    return jsonify(_dashboard_data)


# ---------------------------------------------------------------------------
# Background data refresh
# ---------------------------------------------------------------------------

async def _refresh_loop() -> None:
    """Async loop: refresh dashboard data every 2 seconds."""
    global _dashboard_data, _news_cache, _news_date

    dashboard_config = copy.copy(config)
    dashboard_config.IBKR_CLIENT_ID = 2  # main system uses clientId=1
    ibkr = IBKRConnector(dashboard_config)
    db = Database(config)
    news_analyzer = NewsAnalyzer(config)

    # Connect DB (non-fatal)
    try:
        db.connect()
    except Exception as exc:
        logger.warning(f"DB connect failed: {exc}")

    while True:
        try:
            # ---- IBKR connection ----
            if not ibkr._ib.isConnected():
                try:
                    await ibkr.connect()
                except Exception as exc:
                    logger.warning(f"IBKR reconnect failed: {exc}")
                    _dashboard_data = _error_snapshot("IBKR disconnected")
                    await asyncio.sleep(10)  # back-off on reconnect failure
                    continue

            # ---- Account summary ----
            account_raw = await ibkr.get_account_summary()
            net_liq = account_raw.get("net_liquidation", 0.0)
            available = account_raw.get("available_funds", 0.0)
            unrealized = account_raw.get("unrealized_pnl", 0.0)
            initial = config.INITIAL_CAPITAL

            # ---- Today's trades from DB ----
            today_trades = db.get_trades_today()
            realized_today = sum(
                float(t["pnl"]) for t in today_trades if t.get("pnl") is not None
            )
            wins_today = [t for t in today_trades if t.get("outcome") == "win"]
            losses_today = [t for t in today_trades if t.get("outcome") == "loss"]
            win_rate_today = (
                len(wins_today) / len(today_trades) * 100 if today_trades else 0.0
            )
            profit_today = sum(
                float(t["pnl"]) for t in today_trades
                if t.get("pnl") is not None and float(t["pnl"]) > 0
            )

            # ---- Open positions ----
            ib_positions = await ibkr.get_open_positions()
            db_open = db.get_open_trades()
            db_by_symbol = {t["symbol"]: t for t in db_open}

            positions_data = []
            for pos in ib_positions:
                symbol = pos["symbol"]
                db_trade = db_by_symbol.get(symbol, {})

                entry_price = float(db_trade.get("entry_price", pos["avg_cost"] or 0))
                qty = float(pos["quantity"]) if pos["quantity"] else 0.0
                mkt_val = float(pos["market_value"]) if pos["market_value"] else None

                if mkt_val is not None and qty:
                    current_price = mkt_val / qty
                else:
                    current_price = entry_price

                pnl = float(pos["unrealized_pnl"]) if pos["unrealized_pnl"] is not None else 0.0
                pnl_pct = (
                    ((current_price - entry_price) / entry_price * 100)
                    if entry_price else 0.0
                )

                entry_time = db_trade.get("entry_time")
                positions_data.append({
                    "symbol": symbol,
                    "strategy": db_trade.get("strategy", "Unknown"),
                    "action": pos["action"],
                    "quantity": qty,
                    "entry_price": entry_price,
                    "current_price": current_price,
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "stop_loss": None,
                    "take_profit": None,
                    "entry_time": entry_time,
                    "progress_to_target": 0,
                })

            # ---- Strategy stats (last 365 days) ----
            strategy_names = [
                "TrendFollowing", "MeanReversion", "Breakout",
                "Momentum", "VolumeBreakout", "FibonacciPullback", "SmartMoneyFlow",
            ]
            strategies_data = {}
            for name in strategy_names:
                rows = db.get_strategy_performance(name, days=365)
                strategies_data[name] = _aggregate_strategy(rows)

            # ---- News context (cached daily) ----
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if _news_date != today_str:
                try:
                    ctx = await news_analyzer.analyze_today()
                    _news_cache = {
                        "risk_level": ctx.risk_level,
                        "high_impact_events": ctx.high_impact_events,
                        "events_summary": ctx.events_summary,
                        "affected_assets": ctx.affected_assets,
                        "trading_recommendation": ctx.trading_recommendation,
                        "reasoning": ctx.reasoning,
                        "avoid_trading_windows": ctx.avoid_trading_windows,
                        "event_times_utc": ctx.event_times_utc,
                        "event_times_israel": ctx.event_times_israel,
                        "error": ctx.error,
                    }
                    _news_date = today_str
                except Exception as exc:
                    logger.warning(f"News analysis failed: {exc}")
                    if _news_cache is None:
                        _news_cache = {"risk_level": "unknown", "error": str(exc)}

            # ---- Active scans (session + news blackout status per symbol) ----
            active_scans = []
            for sym, strats in sorted(_SYMBOL_STRATEGIES.items()):
                session  = TradingFilters.check_trading_session(sym)
                blackout = TradingFilters.check_news_blackout(sym, _news_cache or {})

                if not session["allowed"]:
                    status = "blocked"
                    reason = session["reason"]
                elif not blackout["allowed"]:
                    status = "news-blackout"
                    reason = blackout["reason"]
                else:
                    status = "checking"
                    reason = "Analyzing for signals…"

                active_scans.append({
                    "symbol":        sym,
                    "strategy":      ", ".join(strats),
                    "market_status": session["market_status"],
                    "status":        status,
                    "reason":        reason,
                    "next_event":    blackout.get("next_event"),
                })

            # ---- Assemble ----
            _dashboard_data = {
                "connected": {
                    "ibkr": ibkr._ib.isConnected(),
                    "database": db._client is not None,
                    "news": _news_cache is not None and _news_cache.get("error") is None,
                },
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "account": {
                    "balance": net_liq,
                    "available": available,
                    "unrealized_pnl": unrealized,
                    "pnl_today": realized_today + unrealized,
                    "pnl_today_pct": ((realized_today + unrealized) / initial * 100) if initial else 0,
                    "pnl_total": net_liq - initial,
                    "pnl_total_pct": ((net_liq - initial) / initial * 100) if initial else 0,
                },
                "today": {
                    "total_trades": len(today_trades),
                    "wins": len(wins_today),
                    "losses": len(losses_today),
                    "win_rate": win_rate_today,
                    "profit": profit_today,
                    "realized_pnl": realized_today,
                },
                "positions": positions_data,
                "strategies": strategies_data,
                "news": _news_cache or {},
                "activity": _parse_log_lines(n=20),
                "active_scans": active_scans,
            }

            # Persist to file so dashboard.html can be served statically too
            with open(_DATA_FILE, "w") as fh:
                json.dump(_dashboard_data, fh, indent=2)

        except Exception as exc:
            logger.error(f"Dashboard refresh error: {exc}", exc_info=True)
            _dashboard_data = _error_snapshot(str(exc))

        await asyncio.sleep(2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aggregate_strategy(rows: list[dict]) -> dict:
    """Collapse a list of daily metric rows into a single summary dict."""
    if not rows:
        return {
            "total_trades": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "total_pnl": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
            "enabled": True, "days_tracked": 0,
        }
    total_trades = sum(r.get("total_trades", 0) or 0 for r in rows)
    wins = sum(r.get("wins", 0) or 0 for r in rows)
    losses = sum(r.get("losses", 0) or 0 for r in rows)
    total_pnl = sum(float(r["total_pnl"]) for r in rows if r.get("total_pnl") is not None)
    latest = rows[-1]
    return {
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": (wins / total_trades * 100) if total_trades else 0.0,
        "total_pnl": total_pnl,
        "avg_win": float(latest.get("avg_win") or 0),
        "avg_loss": float(latest.get("avg_loss") or 0),
        "profit_factor": float(latest.get("profit_factor") or 0),
        "enabled": bool(latest.get("enabled", True)),
        "days_tracked": len(rows),
    }


def _error_snapshot(msg: str) -> dict:
    return {
        "connected": {"ibkr": False, "database": False, "news": False},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "error": msg,
        "account": {},
        "today": {},
        "positions": [],
        "strategies": {},
        "news": {},
        "activity": [],
        "active_scans": [],
    }


def _parse_log_lines(n: int = 20) -> list[dict]:
    """
    Read the last N relevant log lines and return structured activity items.

    Each item: {"timestamp": str, "message": str, "type": "info"|"success"|"warning"|"error"}
    """
    log_path = _ROOT / config.LOG_FILE
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()

        keywords = (
            "executing", "trade closed", "trade saved", "signal",
            "position opened", "restored", "error", "warning", "critical",
            "strategy cycle", "entry", "exit", "news analysis",
        )
        relevant = [ln.rstrip() for ln in lines if any(kw in ln.lower() for kw in keywords)]
        relevant = relevant[-n:]

        items = []
        for line in relevant:
            # Loguru format: "2024-01-15 14:32:05.123 | LEVEL    | module:func:N - message"
            ts = ""
            message = line
            level = "info"

            parts = line.split(" | ", 2)
            if len(parts) == 3:
                ts = parts[0].strip()
                level_raw = parts[1].strip().upper()
                # Strip "module:func:N - " prefix from message part
                msg_part = parts[2]
                dash = msg_part.find(" - ")
                message = msg_part[dash + 3:] if dash != -1 else msg_part

                if level_raw in ("ERROR", "CRITICAL"):
                    level = "error"
                elif level_raw == "WARNING":
                    level = "warning"
                elif any(kw in message.lower() for kw in ("executing", "trade closed", "position opened", "win")):
                    level = "success"

            items.append({"timestamp": ts, "message": message, "type": level})

        return items
    except Exception as exc:
        logger.warning(f"Could not parse log file: {exc}")
        return []


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _run_async_loop() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(_refresh_loop())


if __name__ == "__main__":
    from src.utils.logger import setup_logging
    setup_logging(level=config.LOG_LEVEL)

    # Start background refresh thread
    t = threading.Thread(target=_run_async_loop, daemon=True)
    t.start()
    logger.info("Dashboard data refresh thread started")

    # Start Flask
    logger.info("Starting Flask server on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
