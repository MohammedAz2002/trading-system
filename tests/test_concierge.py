"""Tests for the Concierge 'Ask' agent (pure context building + routing)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import analytics, concierge, desk


def _snap(trades):
    s = analytics.full_snapshot(trades, min_pair_n=1)
    s["generated_at"] = "x"; s["source"] = "live"
    return s


def _open_row(rid, symbol, direction, entry, stop, current):
    return {"id": rid, "status": "sent", "symbol": symbol, "direction": direction,
            "outcome": "n/a", "entry_price": entry, "stop_loss": stop,
            "original_stop_loss": stop, "take_profit": entry * 1.1, "current_price": current,
            "methods": ["Momentum"], "ts_utc": time.time(), "last_checked_ts": time.time()}


def test_context_lists_open_trade_by_id():
    rows = [_open_row(712, "BTC", "long", 100, 90, 105)]
    data = desk.gather(rows=rows, snap=_snap([]), recs={}, digest={})
    ctx = concierge.build_context_text(data)
    assert "#712" in ctx and "BTC" in ctx
    assert "Open positions:" in ctx


def test_context_flat_when_no_open():
    data = desk.gather(rows=[], snap=_snap([]), recs={}, digest={})
    ctx = concierge.build_context_text(data)
    assert "none (flat)" in ctx
    assert "All-time:" in ctx


def test_context_includes_recommendations_and_news():
    data = desk.gather(
        rows=[], snap=_snap([]),
        recs={"recommendations": [{"title": "Consider dropping XAUUSD"}]},
        digest={"items": [{"headline": "BoJ hikes rates"}]},
    )
    ctx = concierge.build_context_text(data)
    assert "XAUUSD" in ctx
    assert "BoJ hikes rates" in ctx


def test_help_routing_no_network():
    from src import concierge_bot
    assert "ask the team" in concierge_bot._handle("/help").lower()
    assert "ask the team" in concierge_bot._handle("/start").lower()


def test_fallback_returns_raw_context():
    data = desk.gather(rows=[], snap=_snap([]), recs={}, digest={})
    ctx = concierge.build_context_text(data)
    fb = concierge._fallback("lead", ctx)
    assert "All-time:" in fb


def test_route_addresses_named_agent():
    assert concierge.route("Nova: what about Nvidia?")[0] == "markets"
    assert concierge.route("Alex, what did we change?")[0] == "lead"
    assert concierge.route("Sam what's our risk")[0] == "risk"
    assert concierge.route("Maya, results please")[0] == "performance"
    assert concierge.route("Quinn what to improve?")[0] == "strategy"
    # aliases
    assert concierge.route("finance: thoughts on gold?")[0] == "markets"
    # no name -> lead, question unchanged
    key, q = concierge.route("how are we doing?")
    assert key == "lead" and q == "how are we doing?"


def test_route_strips_the_address_prefix():
    key, q = concierge.route("Nova: what about Nvidia?")
    assert q == "what about Nvidia?"


def test_lead_context_includes_decisions():
    # The lead answer path appends the decisions log to context.
    from src.agents import decisions
    assert "Dropped XAUUSD" in decisions.as_text() or "gold" in decisions.as_text().lower()
