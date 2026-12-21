"""Tests for the Desk agent (src/agents/desk.py) — pure, injected data only."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import analytics, desk


def _closed_row(rid, symbol, direction, outcome, entry, stop, tp, rr, ts):
    return {
        "id": rid, "status": "sent", "symbol": symbol, "direction": direction,
        "outcome": outcome, "entry_price": entry, "stop_loss": stop,
        "original_stop_loss": stop, "take_profit": tp, "rr": rr,
        "methods": ["MeanReversion"], "score": 15, "tier": "⭐⭐",
        "ts_utc": ts, "last_checked_ts": ts, "daily_trend": "up",
    }


def _open_row(rid, symbol, direction, entry, stop, tp, current, ts):
    return {
        "id": rid, "status": "sent", "symbol": symbol, "direction": direction,
        "outcome": "n/a", "entry_price": entry, "stop_loss": stop,
        "original_stop_loss": stop, "take_profit": tp, "current_price": current,
        "methods": ["Momentum"], "ts_utc": ts, "last_checked_ts": ts,
    }


def test_open_r_long_and_short():
    assert desk._open_r({"entry_price": 100, "original_stop_loss": 90,
                         "current_price": 105, "direction": "long"}) == 0.5
    assert desk._open_r({"entry_price": 100, "original_stop_loss": 110,
                         "current_price": 95, "direction": "short"}) == 0.5
    assert desk._open_r({"entry_price": 100, "original_stop_loss": 100,
                         "current_price": 105, "direction": "long"}) == 0.0  # zero risk


def _snap(trades):
    s = analytics.full_snapshot(trades, min_pair_n=1)
    s["generated_at"] = "x"; s["source"] = "live"
    return s


def test_gather_today_and_streak():
    now = time.time()
    rows = [
        _closed_row(1, "BTC", "long", "hit_tp", 100, 95, 115, 3.0, now),     # +3.0R win today
        _closed_row(2, "ETH", "long", "hit_sl", 100, 90, 130, 3.0, now),     # -1.0R loss today
        _open_row(3, "XRP", "long", 1.0, 0.9, 1.3, 1.1, now),                # open, +1.0R
    ]
    trades = analytics.from_live_rows([r for r in rows if r["outcome"] in desk._CLOSED])
    data = desk.gather(rows=rows, snap=_snap(trades), recs={}, digest={})
    assert len(data["open_rows"]) == 1
    assert len(data["closed_today"]) == 2
    assert data["today_r"] == 2.0            # +3 and -1
    assert data["losing_streak"] == 0        # newest closed is a win (ordering by ts equal→stable)


def test_brief_risk_lists_open_by_id():
    now = time.time()
    rows = [_open_row(42, "EURUSD", "short", 1.1, 1.12, 1.05, 1.08, now)]
    data = desk.gather(rows=rows, snap=_snap([]), recs={}, digest={})
    lines = desk.brief_risk(data)
    assert any("#42" in ln and "EURUSD" in ln for ln in lines)


def test_brief_strategy_surfaces_recommendations():
    recs = {"recommendations": [
        {"severity": "medium", "title": "Consider dropping XAUUSD", "evidence": "x", "action": "y"},
        {"severity": "low", "title": "minor", "evidence": "x", "action": "y"},
    ]}
    data = desk.gather(rows=[], snap=_snap([]), recs=recs, digest={})
    lines = desk.brief_strategy(data)
    assert any("XAUUSD" in ln for ln in lines)


def test_brief_macro_uses_digest_items():
    data = desk.gather(rows=[], snap=_snap([]), recs={},
                       digest={"items": [{"headline": "BoJ hike"}, {"headline": "CPI"}]})
    lines = desk.brief_macro(data)
    assert any("BoJ hike" in ln for ln in lines)


def test_render_has_all_roles():
    data = desk.gather(rows=[], snap=_snap([]), recs={}, digest={})
    msg = desk.render_telegram(desk.build_briefing(data=data, include_ai=False))
    for name in ("Alex", "Maya", "Sam", "Quinn", "Nova"):
        assert name in msg
    assert "Daily Desk Briefing" in msg


def test_build_briefing_fallback_no_ai():
    data = desk.gather(rows=[], snap=_snap([]), recs={}, digest={})
    b = desk.build_briefing(data=data, include_ai=False)
    assert b["conclusion"] and isinstance(b["conclusion"], str)
    assert set(b) >= {"conclusion", "performance", "risk", "strategy", "macro", "date"}


def test_tracker_filters_retired_symbols(monkeypatch):
    from src.agents import tracker
    now = time.time()
    rows = [
        _closed_row(1, "BTC", "long", "hit_tp", 100, 95, 115, 3.0, now),
        _closed_row(2, "GOOGL", "long", "hit_sl", 100, 90, 130, 3.0, now),  # retired
    ]
    monkeypatch.setattr(tracker.signal_log, "get_recent", lambda limit=5000: rows)
    monkeypatch.setattr(tracker, "_current_live_symbols", lambda: {"BTC"})
    trades = tracker.live_trades()
    assert [t["symbol"] for t in trades] == ["BTC"]
