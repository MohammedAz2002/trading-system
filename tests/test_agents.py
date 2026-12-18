"""Tests for src/agents/analytics.py and src/agents/tracker.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import analytics, tracker, reporter, optimizer
from src.utils import signal_log


def _t(symbol="BTC", direction="long", methods=("A",), r=1.0,
       outcome="hit_tp", score=14.0, tier="⭐⭐", ts=0.0, daily_trend="uptrend"):
    return {"symbol": symbol, "direction": direction, "methods": list(methods),
            "r_multiple": r, "outcome": outcome, "score": score, "tier": tier,
            "ts": ts, "daily_trend": daily_trend}


# ---------------------------------------------------------------------------
# analytics.aggregate
# ---------------------------------------------------------------------------

class TestAggregate:
    def test_empty(self):
        a = analytics.aggregate([])
        assert a["trades"] == 0 and a["expectancy_r"] == 0.0

    def test_basic_metrics(self):
        trades = [_t(r=2.0), _t(r=2.0), _t(r=-1.0, outcome="hit_sl"), _t(r=-1.0, outcome="hit_sl")]
        a = analytics.aggregate(trades)
        assert a["trades"] == 4
        assert a["win_rate"] == pytest.approx(0.5)
        assert a["expectancy_r"] == pytest.approx(0.5)      # (2+2-1-1)/4
        assert a["total_r"] == pytest.approx(2.0)
        assert a["avg_win"] == pytest.approx(2.0)
        assert a["avg_loss"] == pytest.approx(-1.0)
        assert a["profit_factor"] == pytest.approx(2.0)     # 4 / 2

    def test_max_r_drawdown_uses_time_order(self):
        # win, then two losses, then win -> peak 2 at t1, trough 0 at t3 -> dd 2
        trades = [_t(r=2.0, ts=1), _t(r=-1.0, outcome="hit_sl", ts=2),
                  _t(r=-1.0, outcome="hit_sl", ts=3), _t(r=2.0, ts=4)]
        assert analytics.aggregate(trades)["max_r_drawdown"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# grouping / attribution
# ---------------------------------------------------------------------------

class TestGrouping:
    def test_per_strategy_credits_every_method(self):
        trades = [_t(methods=["A", "B"], r=1.0), _t(methods=["B"], r=-1.0, outcome="hit_sl")]
        edge = analytics.per_strategy_edge(trades)
        assert edge["A"]["trades"] == 1
        assert edge["B"]["trades"] == 2       # B credited on both
        assert edge["A"]["expectancy_r"] == pytest.approx(1.0)
        assert edge["B"]["expectancy_r"] == pytest.approx(0.0)

    def test_per_pair_edge_keys_by_symbol_strategy(self):
        trades = [_t(symbol="BTC", methods=["A"], r=1.0),
                  _t(symbol="ETH", methods=["A"], r=-1.0, outcome="hit_sl")]
        edge = analytics.per_pair_edge(trades)
        assert ("BTC", "A") in edge and ("ETH", "A") in edge
        assert edge[("BTC", "A")]["expectancy_r"] == pytest.approx(1.0)

    def test_group_edge_min_n(self):
        trades = [_t(symbol="BTC"), _t(symbol="ETH"), _t(symbol="ETH")]
        edge = analytics.group_edge(trades, lambda t: t["symbol"], min_n=2)
        assert "ETH" in edge and "BTC" not in edge


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------

class TestDrift:
    def test_insufficient_data(self):
        assert analytics.drift([_t(ts=1), _t(ts=2)])["status"] == "insufficient_data"

    def test_degrading(self):
        older = [_t(r=1.0, ts=i) for i in range(12)]                         # +1R each
        newer = [_t(r=-1.0, outcome="hit_sl", ts=100 + i) for i in range(12)]  # -1R each
        d = analytics.drift(older + newer)
        assert d["status"] == "degrading"
        assert d["delta_expectancy_r"] < 0

    def test_stable(self):
        trades = [_t(r=0.5, ts=i) for i in range(24)]
        assert analytics.drift(trades)["status"] == "stable"


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def test_calibration_buckets_by_tier_and_score():
    trades = [_t(tier="⭐", score=9.0, r=-0.5, outcome="hit_sl"),
              _t(tier="⭐⭐⭐", score=22.0, r=1.5)]
    cal = analytics.calibration(trades)
    assert "⭐" in cal["by_tier"] and "⭐⭐⭐" in cal["by_tier"]
    assert any("20" in k for k in cal["by_score_bucket"])


# ---------------------------------------------------------------------------
# full_snapshot shape
# ---------------------------------------------------------------------------

def test_full_snapshot_shape():
    trades = [_t(symbol="BTC", r=1.0), _t(symbol="ETH", r=-1.0, outcome="hit_sl")]
    snap = analytics.full_snapshot(trades, min_pair_n=1)
    for key in ("overall", "by_symbol", "by_strategy", "by_pair", "calibration", "drift"):
        assert key in snap
    assert isinstance(snap["by_symbol"], list)
    # sorted worst-expectancy first
    exps = [r["expectancy_r"] for r in snap["by_symbol"]]
    assert exps == sorted(exps)


# ---------------------------------------------------------------------------
# tracker over a live (isolated) DB
# ---------------------------------------------------------------------------

def _log_closed(symbol, direction, entry, sl, tp, rr, outcome):
    rid = signal_log.log_signal(
        symbol=symbol, direction=direction, methods=["TrendFollowing"],
        score=14.0, score_breakdown={"symbol": 14.0}, tier="⭐⭐",
        entry_price=entry, stop_loss=sl, take_profit=tp, rr=rr,
        regime="trending_up", session_quality="optimal", daily_trend="uptrend",
        reason="t", status="sent",
    )
    signal_log.update_price(rid, tp if outcome == "hit_tp" else sl, outcome=outcome)
    return rid


def test_tracker_snapshot_over_live_db(isolated_signal_db):
    _log_closed("BTC", "long", 100, 95, 115, 3.0, "hit_tp")   # +3R
    _log_closed("BTC", "long", 100, 95, 115, 3.0, "hit_sl")   # -1R
    _log_closed("ETH", "long", 100, 95, 115, 3.0, "hit_sl")   # -1R
    snap = tracker.snapshot(min_pair_n=1)
    assert snap["overall"]["trades"] == 3
    assert snap["source"] == "live"
    syms = {r["key"]: r for r in snap["by_symbol"]}
    assert syms["BTC"]["trades"] == 2
    assert syms["BTC"]["expectancy_r"] == pytest.approx(1.0)   # (3-1)/2
    assert syms["ETH"]["expectancy_r"] == pytest.approx(-1.0)


def test_tracker_history_roundtrip(isolated_signal_db, tmp_path):
    _log_closed("BTC", "long", 100, 95, 115, 3.0, "hit_tp")
    path = tmp_path / "hist.json"
    row = tracker.record_daily_snapshot(path=path)
    assert row["overall"]["trades"] == 1
    hist = tracker.load_history(path=path)
    assert len(hist) == 1 and hist[0]["date"] == row["date"]
    # same-day re-run overwrites rather than duplicating
    tracker.record_daily_snapshot(path=path)
    assert len(tracker.load_history(path=path)) == 1


# ---------------------------------------------------------------------------
# reporter (pure formatting)
# ---------------------------------------------------------------------------

class TestReporter:
    def _snap(self):
        trades = ([_t(symbol="EURUSD", r=1.0) for _ in range(6)]
                  + [_t(symbol="XAUUSD", r=-1.0, outcome="hit_sl") for _ in range(6)])
        return analytics.full_snapshot(trades, min_pair_n=1)

    def test_summary_mentions_best_and_worst(self):
        msg = reporter.build_summary(self._snap())
        assert "Bot performance" in msg
        assert "EURUSD" in msg and "XAUUSD" in msg

    def test_summary_empty(self):
        snap = analytics.full_snapshot([])
        assert "No closed trades" in reporter.build_summary(snap)

    def test_calibration_note_flags_non_predictive(self):
        trades = [_t(tier="⭐", r=1.0), _t(tier="⭐⭐⭐", r=-1.0, outcome="hit_sl")]
        snap = analytics.full_snapshot(trades, min_pair_n=1)
        assert "⚠️" in reporter.calibration_note(snap)

    def test_recommendations_message_empty(self):
        msg = reporter.build_recommendations_message({"trades_analyzed": 100, "recommendations": []})
        assert "No changes recommended" in msg

    def test_recommendations_message_lists_items(self):
        recs = {"trades_analyzed": 500, "recommendations": [
            {"kind": "symbol_drop", "severity": "high", "title": "Consider dropping XAUUSD",
             "evidence": "XAUUSD: -0.20R over 300 trades.", "action": "Remove XAUUSD."}]}
        msg = reporter.build_recommendations_message(recs)
        assert "XAUUSD" in msg and "Optimizer recommendations" in msg


# ---------------------------------------------------------------------------
# optimizer.analyze (pure)
# ---------------------------------------------------------------------------

class TestOptimizerAnalyze:
    def test_recommends_dropping_negative_live_symbol(self):
        trades = [_t(symbol="XAUUSD", methods=["TrendFollowing"], r=-1.0, outcome="hit_sl", ts=i)
                  for i in range(60)]
        recs = optimizer.analyze(trades, current_symbols=["XAUUSD", "EURUSD"])
        kinds = {r["kind"] for r in recs}
        assert "symbol_drop" in kinds
        drop = next(r for r in recs if r["kind"] == "symbol_drop")
        assert drop["data"]["symbol"] == "XAUUSD"
        assert drop["severity"] == "high"   # <= -0.15R

    def test_recommends_adding_positive_non_live_symbol(self):
        trades = [_t(symbol="SOL", methods=["Momentum"], r=2.0, ts=i) for i in range(60)]
        recs = optimizer.analyze(trades, current_symbols=["EURUSD"])
        assert any(r["kind"] == "symbol_add" and r["data"]["symbol"] == "SOL" for r in recs)

    def test_no_recommendation_below_sample_floor(self):
        trades = [_t(symbol="XAUUSD", r=-1.0, outcome="hit_sl", ts=i) for i in range(10)]
        recs = optimizer.analyze(trades, current_symbols=["XAUUSD"])
        assert not any(r["kind"] == "symbol_drop" for r in recs)

    def test_flags_worst_pair(self):
        trades = [_t(symbol="BTC", methods=["MeanReversion"], r=-1.0, outcome="hit_sl", ts=i)
                  for i in range(25)]
        recs = optimizer.analyze(trades, current_symbols=["BTC"])
        assert any(r["kind"] == "pair_restrict" for r in recs)
