"""
Unit tests for src/utils/signal_log.py.
Run:  python -m pytest tests/ -v

All tests use the isolated_signal_db fixture (see conftest.py) — none of them
touch the real project-root signals.db.
"""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import signal_log


def _log_row(status="sent", symbol="BTC", direction="long", score=70.0,
             entry=100.0, sl=95.0, tp=115.0, rr=3.0, ts_offset=0.0):
    row_id = signal_log.log_signal(
        symbol=symbol, direction=direction, methods=["TrendFollowing", "MeanReversion"],
        score=score, score_breakdown={"confluence": 24.0, "rr": 15.0}, tier="⭐⭐",
        entry_price=entry, stop_loss=sl, take_profit=tp, rr=rr,
        regime="trending_up", session_quality="optimal", daily_trend="uptrend",
        reason="test row", status=status,
    )
    if ts_offset:
        # Backdate the row so cooldown/expiry-window tests can exercise real timing.
        with signal_log._connect() as conn:
            conn.execute(
                "UPDATE signals SET ts_utc = ? WHERE id = ?",
                (time.time() - ts_offset, row_id),
            )
    return row_id


class TestLogSignal:
    def test_insert_and_read_back(self, isolated_signal_db):
        row_id = _log_row()
        rows = signal_log.get_recent(limit=10)
        assert len(rows) == 1
        row = rows[0]
        assert row["id"] == row_id
        assert row["symbol"] == "BTC"
        assert row["direction"] == "long"
        assert row["methods"] == ["TrendFollowing", "MeanReversion"]
        assert row["score_breakdown"] == {"confluence": 24.0, "rr": 15.0}
        assert row["status"] == "sent"
        assert row["outcome"] == "open"

    def test_rejected_status_gets_na_outcome(self, isolated_signal_db):
        _log_row(status="rejected")
        row = signal_log.get_recent(limit=1)[0]
        assert row["status"] == "rejected"
        assert row["outcome"] == "n/a"

    def test_get_recent_orders_newest_first(self, isolated_signal_db):
        _log_row(symbol="AAA")
        _log_row(symbol="BBB")
        rows = signal_log.get_recent(limit=10)
        assert rows[0]["symbol"] == "BBB"
        assert rows[1]["symbol"] == "AAA"

    def test_get_open_sent_excludes_rejected_and_closed(self, isolated_signal_db):
        open_id = _log_row(status="sent")
        _log_row(status="rejected")
        closed_id = _log_row(status="sent")
        signal_log.update_price(closed_id, 120.0, outcome="hit_tp")

        open_rows = signal_log.get_open_sent()
        ids = {r["id"] for r in open_rows}
        assert ids == {open_id}

    def test_update_price_without_outcome_leaves_outcome_unchanged(self, isolated_signal_db):
        row_id = _log_row(status="sent")
        signal_log.update_price(row_id, 101.0)
        row = signal_log.get_recent(limit=1)[0]
        assert row["current_price"] == 101.0
        assert row["outcome"] == "open"

    def test_stop_updated_at_set_at_creation(self, isolated_signal_db):
        """A never-managed row's stop_updated_at should equal its ts_utc — the
        scan-window floor used by dashboard_server.py's outcome checker must
        default to "since creation" until a stop is ever actually moved."""
        row_id = _log_row()
        row = signal_log.get_recent(limit=1)[0]
        assert row["id"] == row_id
        assert row["stop_updated_at"] == pytest.approx(row["ts_utc"])


class TestUpdateManagement:
    """Regression coverage for the 2026-07-22 lookahead fix: dashboard_server.py's
    outcome-checker used to always scan bars since the signal's ts_utc, even after
    trade_management.py moved the stop — meaning a historical price dip from
    before a breakeven/trailing move could retroactively "hit" a stop level that
    didn't exist yet at that point in time. stop_updated_at now tracks when the
    stop last actually changed, so the scan window can be anchored there instead."""

    def test_moving_stop_loss_refreshes_stop_updated_at(self, isolated_signal_db):
        row_id = _log_row()
        original = signal_log.get_recent(limit=1)[0]
        time.sleep(0.01)
        signal_log.update_management(row_id, stop_loss=100.0)
        updated = signal_log.get_recent(limit=1)[0]
        assert updated["stop_loss"] == 100.0
        assert updated["stop_updated_at"] > original["stop_updated_at"]

    def test_update_without_stop_loss_leaves_stop_updated_at_untouched(self, isolated_signal_db):
        row_id = _log_row()
        original = signal_log.get_recent(limit=1)[0]
        time.sleep(0.01)
        signal_log.update_management(row_id, management_note="thesis check only")
        updated = signal_log.get_recent(limit=1)[0]
        assert updated["stop_updated_at"] == pytest.approx(original["stop_updated_at"])
        assert updated["management_note"] == "thesis check only"

    def test_time_tighten_at_set_once(self, isolated_signal_db):
        row_id = _log_row()
        row = signal_log.get_recent(limit=1)[0]
        assert row["time_tighten_at"] is None
        signal_log.update_management(row_id, stop_loss=97.5, time_tighten_at=12345.0)
        row = signal_log.get_recent(limit=1)[0]
        assert row["time_tighten_at"] == pytest.approx(12345.0)
        assert row["stop_loss"] == pytest.approx(97.5)


class TestCheckOutcome:
    def _row(self, direction="long", tp=115.0, sl=95.0, ts_offset=0.0):
        return {"direction": direction, "take_profit": tp, "stop_loss": sl,
                "ts_utc": time.time() - ts_offset}

    def test_long_hits_take_profit(self):
        row = self._row(direction="long")
        assert signal_log.check_outcome(row, bar_high=116.0, bar_low=110.0) == "hit_tp"

    def test_long_hits_stop_loss(self):
        row = self._row(direction="long")
        assert signal_log.check_outcome(row, bar_high=98.0, bar_low=94.0) == "hit_sl"

    def test_long_still_open(self):
        row = self._row(direction="long")
        assert signal_log.check_outcome(row, bar_high=105.0, bar_low=100.0) is None

    def test_short_hits_take_profit(self):
        row = self._row(direction="short", tp=95.0, sl=115.0)
        assert signal_log.check_outcome(row, bar_high=100.0, bar_low=94.0) == "hit_tp"

    def test_short_hits_stop_loss(self):
        row = self._row(direction="short", tp=95.0, sl=115.0)
        assert signal_log.check_outcome(row, bar_high=116.0, bar_low=110.0) == "hit_sl"

    def test_both_in_range_favors_stop_loss(self):
        """OHLC alone can't tell which was touched first intrabar — assume the
        worse outcome (the stop) as the safe default for a risk system."""
        row = self._row(direction="long", tp=115.0, sl=95.0)
        assert signal_log.check_outcome(row, bar_high=120.0, bar_low=90.0) == "hit_sl"

    def test_expires_after_window_with_no_hit(self):
        row = self._row(direction="long", ts_offset=97 * 3600)
        assert signal_log.check_outcome(row, bar_high=105.0, bar_low=100.0) == "expired"

    def test_not_yet_expired(self):
        row = self._row(direction="long", ts_offset=10 * 3600)
        assert signal_log.check_outcome(row, bar_high=105.0, bar_low=100.0) is None


class TestResolveOutcome:
    """Chronological bar-by-bar resolution — the fix for the whole-window
    aggregation bias that labelled every oscillating trade a loss."""

    def _row(self, direction="long", tp=115.0, sl=95.0, ts_offset=0.0):
        return {"direction": direction, "take_profit": tp, "stop_loss": sl,
                "ts_utc": time.time() - ts_offset}

    def test_tp_touched_first_is_a_win_even_if_sl_touched_later(self):
        """A long that reaches target, then later dips to the stop, is a WIN —
        the bar that hit TP came first. The old max/min aggregation booked this
        a loss because the cumulative range engulfed both levels."""
        row = self._row(direction="long")
        highs = [110.0, 116.0, 112.0, 100.0]   # bar 2 hits TP (>=115)
        lows  = [108.0, 112.0, 100.0, 94.0]    # bar 4 hits SL (<=95), but later
        assert signal_log.resolve_outcome(row, highs, lows) == "hit_tp"

    def test_sl_touched_first_is_a_loss_even_if_tp_touched_later(self):
        row = self._row(direction="long")
        highs = [100.0, 101.0, 116.0]          # bar 3 hits TP, but later
        lows  = [98.0, 94.0, 110.0]            # bar 2 hits SL (<=95) first
        assert signal_log.resolve_outcome(row, highs, lows) == "hit_sl"

    def test_same_bar_straddle_is_conservative_stop(self):
        """Only genuine ambiguity: one bar whose own range covers both levels."""
        row = self._row(direction="long")
        assert signal_log.resolve_outcome(row, [120.0], [90.0]) == "hit_sl"

    def test_short_tp_first_is_a_win(self):
        row = self._row(direction="short", tp=95.0, sl=115.0)
        highs = [100.0, 101.0, 116.0]          # bar 3 hits SL (>=115), but later
        lows  = [98.0, 94.0, 110.0]            # bar 2 hits TP (<=95) first
        assert signal_log.resolve_outcome(row, highs, lows) == "hit_tp"

    def test_no_touch_still_open(self):
        row = self._row(direction="long")
        assert signal_log.resolve_outcome(row, [105.0, 106.0], [100.0, 101.0]) is None

    def test_no_touch_past_window_expires(self):
        row = self._row(direction="long", ts_offset=97 * 3600)
        assert signal_log.resolve_outcome(row, [105.0], [100.0]) == "expired"

    def test_empty_bars_is_open(self):
        row = self._row(direction="long")
        assert signal_log.resolve_outcome(row, [], []) is None
