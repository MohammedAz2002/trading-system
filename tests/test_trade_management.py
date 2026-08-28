"""
Unit tests for src/utils/trade_management.py.
Run:  python -m pytest tests/ -v

Tests that touch signal_log use the isolated_signal_db fixture (see conftest.py)
so they never write into the real project-root signals.db. Tests that would
otherwise hit the network (yahoo_data.fetch_1h) or send a real Telegram message
(tg.send) monkeypatch those out.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import signal_log
from src.utils import trade_management as tm


def _row(direction="long", entry=100.0, stop=95.0, original_stop=None, tp=115.0,
         breakeven_at=None, tier="⭐⭐", ts_utc=None, time_tighten_at=None):
    return {
        "id": 1, "symbol": "BTC", "direction": direction, "entry_price": entry,
        "stop_loss": stop, "original_stop_loss": original_stop if original_stop is not None else stop,
        "take_profit": tp, "rr": 3.0, "methods": ["TrendFollowing"],
        "breakeven_at": breakeven_at, "early_exit_flagged_at": None,
        "tier": tier, "ts_utc": ts_utc if ts_utc is not None else time.time(),
        "time_tighten_at": time_tighten_at,
    }


class TestFavorableMoveR:
    def test_long_favorable_move(self):
        row = _row(direction="long", entry=100.0, stop=95.0)
        # risk = 5.0; price at 105 -> +5 move = 1.0R
        assert tm._favorable_move_r(row, 105.0) == pytest.approx(1.0)

    def test_long_adverse_move_is_negative(self):
        row = _row(direction="long", entry=100.0, stop=95.0)
        assert tm._favorable_move_r(row, 97.5) == pytest.approx(-0.5)

    def test_short_favorable_move(self):
        row = _row(direction="short", entry=100.0, stop=105.0)
        assert tm._favorable_move_r(row, 95.0) == pytest.approx(1.0)

    def test_zero_risk_returns_zero(self):
        row = _row(entry=100.0, stop=100.0)
        assert tm._favorable_move_r(row, 110.0) == 0.0


class TestApplyStopManagement:
    def test_below_breakeven_threshold_no_change(self):
        row = _row(direction="long", entry=100.0, stop=95.0)
        assert tm._apply_stop_management(row, 102.0) is None  # only 0.4R

    def test_reaches_breakeven_threshold_moves_to_entry(self):
        row = _row(direction="long", entry=100.0, stop=95.0)
        new_stop = tm._apply_stop_management(row, 105.0)  # exactly 1.0R
        # entry + a small cost buffer (2026-07-27), not exactly entry — a real
        # exit at exactly entry loses the spread.
        assert new_stop == pytest.approx(100.0 + 100.0 * tm.BREAKEVEN_COST_BUFFER_PCT)

    def test_already_at_breakeven_does_not_move_again_below_trail_threshold(self):
        row = _row(direction="long", entry=100.0, stop=100.0, original_stop=95.0,
                    breakeven_at=1000.0)
        # risk=5.0; favorable_r just under TRAIL_START_R — above breakeven
        # threshold but below trail-start — already-moved guard should
        # suppress a redundant re-trigger.
        below_trail_price = 100.0 + (tm.TRAIL_START_R - 0.1) * 5.0
        assert tm._apply_stop_management(row, below_trail_price) is None

    def test_trailing_activates_past_trail_start(self):
        row = _row(direction="long", entry=100.0, stop=100.0, original_stop=95.0,
                    breakeven_at=1000.0)
        # risk=5.0; price exactly at TRAIL_START_R favorable — should trail to
        # price - TRAIL_DISTANCE_R * risk
        price = 100.0 + tm.TRAIL_START_R * 5.0
        new_stop = tm._apply_stop_management(row, price)
        assert new_stop == pytest.approx(price - tm.TRAIL_DISTANCE_R * 5.0)

    def test_trailing_never_loosens(self):
        price = 100.0 + tm.TRAIL_START_R * 5.0
        would_trail_to = price - tm.TRAIL_DISTANCE_R * 5.0
        row = _row(direction="long", entry=100.0, stop=would_trail_to + 3.0, original_stop=95.0,
                    breakeven_at=1000.0)
        # Stop already tighter than what this move would trail to — a pullback
        # to just trail-start favorable must not loosen it.
        assert tm._apply_stop_management(row, price) is None

    def test_short_trailing_direction(self):
        row = _row(direction="short", entry=100.0, stop=100.0, original_stop=105.0,
                    breakeven_at=1000.0)
        # risk = 5.0; price at TRAIL_START_R favorable; trail to price + TRAIL_DISTANCE_R*risk
        price = 100.0 - tm.TRAIL_START_R * 5.0
        new_stop = tm._apply_stop_management(row, price)
        assert new_stop == pytest.approx(price + tm.TRAIL_DISTANCE_R * 5.0)


class TestApplyTimeBasedTighten:
    """2026-07-25: user-requested middle ground — if a top-confidence signal
    hasn't reached full breakeven after a couple hours, lock in part of the
    (still modest) favorable move rather than waiting for the 1R trigger."""

    _old_ts = time.time() - tm.TIME_TIGHTEN_HOURS * 3600 - 60  # just past the threshold

    def test_fires_for_top_tier_after_time_with_modest_profit(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐", ts_utc=self._old_ts)
        # risk=5.0; price=102 -> 0.4R favorable (between 0 and BREAKEVEN_R=1.0)
        new_stop = tm._apply_time_based_tighten(row, 102.0)
        # halfway from 95 to 100 (entry) = 97.5
        assert new_stop == pytest.approx(97.5)

    def test_does_not_fire_below_top_tier(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐", ts_utc=self._old_ts)
        assert tm._apply_time_based_tighten(row, 102.0) is None

    def test_does_not_fire_before_time_threshold(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐", ts_utc=time.time())
        assert tm._apply_time_based_tighten(row, 102.0) is None

    def test_does_not_fire_on_a_losing_trade(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐", ts_utc=self._old_ts)
        # price below entry -> negative favorable_r — must not tighten a losing trade
        assert tm._apply_time_based_tighten(row, 98.0) is None

    def test_does_not_fire_once_breakeven_already_reached(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐", ts_utc=self._old_ts)
        # price=106 -> 2.2R favorable, past BREAKEVEN_R -> outside the (0, BREAKEVEN_R) window
        assert tm._apply_time_based_tighten(row, 106.0) is None

    def test_does_not_fire_twice(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐",
                    ts_utc=self._old_ts, time_tighten_at=1000.0)
        assert tm._apply_time_based_tighten(row, 102.0) is None

    def test_does_not_fire_if_breakeven_already_set(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tier="⭐⭐⭐",
                    ts_utc=self._old_ts, breakeven_at=1000.0)
        assert tm._apply_time_based_tighten(row, 102.0) is None

    def test_short_direction(self):
        row = _row(direction="short", entry=100.0, stop=105.0, tier="⭐⭐⭐", ts_utc=self._old_ts)
        # risk=5.0; price=98 -> 0.4R favorable
        new_stop = tm._apply_time_based_tighten(row, 98.0)
        # halfway from 105 to 100 (entry) = 102.5
        assert new_stop == pytest.approx(102.5)


class TestThesisInvalidationGuard:
    """Regression coverage for the 2026-07-21 bug: an ordinary stop/target hit
    was getting reported as a 'thesis invalidated' warning because the
    strategy-specific check ran on data that disagreed with the real
    outcome-checker about whether the level had been crossed yet."""

    def test_long_stop_hit_is_detected(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tp=115.0)
        assert tm._current_stop_or_target_hit(row, 94.0) is True

    def test_long_target_hit_is_detected(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tp=115.0)
        assert tm._current_stop_or_target_hit(row, 116.0) is True

    def test_long_still_inside_range_not_flagged(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tp=115.0)
        assert tm._current_stop_or_target_hit(row, 105.0) is False

    def test_short_stop_hit_is_detected(self):
        row = _row(direction="short", entry=100.0, stop=105.0, tp=85.0)
        assert tm._current_stop_or_target_hit(row, 106.0) is True

    def test_check_thesis_invalidation_skips_when_stop_already_hit(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tp=115.0)
        idx = pd.date_range("2024-01-01", periods=5, freq="1h")
        df = pd.DataFrame(
            {"open": [94.0] * 5, "high": [94.5] * 5, "low": [93.5] * 5,
             "close": [94.0] * 5, "volume": [1000.0] * 5},
            index=idx,
        )
        # Even with a strategy registered, the guard should return None before
        # ever calling check_exit_signal — a real stop hit is the outcome
        # checker's job, not a thesis-invalidation event.
        class _AlwaysExit:
            def check_exit_signal(self, position, df):
                return True, "Stop loss hit"

        result = tm._check_thesis_invalidation(row, df, {"TrendFollowing": _AlwaysExit()})
        assert result is None


class TestRunManagementCycle:
    def test_moves_to_breakeven_and_notifies(self, isolated_signal_db, monkeypatch):
        row_id = signal_log.log_signal(
            symbol="BTC", direction="long", methods=["TrendFollowing"],
            score=70.0, score_breakdown={}, tier="⭐⭐",
            entry_price=100.0, stop_loss=95.0, take_profit=115.0, rr=3.0,
            regime="trending_up", session_quality="optimal", daily_trend="uptrend",
            reason="test", status="sent",
        )

        idx = pd.date_range("2024-01-01", periods=30, freq="1h")
        df = pd.DataFrame(
            {"open": [100.0] * 29 + [105.0], "high": [100.5] * 29 + [105.5],
             "low": [99.5] * 29 + [104.5], "close": [100.0] * 29 + [105.0],
             "volume": [1000.0] * 30},
            index=idx,
        )
        monkeypatch.setattr(tm.yahoo_data, "fetch_1h", lambda symbol, bars=500: df)
        monkeypatch.setattr(tm, "apply_all_indicators", lambda d: d)
        sent_messages = []
        monkeypatch.setattr(tm.tg, "send", lambda msg: sent_messages.append(msg) or True)

        tm.run_management_cycle({})

        row = signal_log.get_recent(limit=1)[0]
        assert row["id"] == row_id
        assert row["stop_loss"] == pytest.approx(100.0 + 100.0 * tm.BREAKEVEN_COST_BUFFER_PCT)
        assert row["breakeven_at"] is not None
        assert "breakeven" in (row["management_note"] or "").lower()
        assert len(sent_messages) == 1
        assert "BTC" in sent_messages[0]
        assert f"#{row_id}" in sent_messages[0]

    def test_no_open_signals_is_a_noop(self, isolated_signal_db, monkeypatch):
        calls = []
        monkeypatch.setattr(tm.yahoo_data, "fetch_1h", lambda *a, **k: calls.append(1))
        tm.run_management_cycle({})
        assert calls == []

    def test_trailing_update_notifies_even_though_not_the_first_breakeven_move(
        self, isolated_signal_db, monkeypatch
    ):
        """2026-07-27: previously only the FIRST move to breakeven sent a Telegram
        notice — every subsequent trailing-stop tightening was silent. The user
        manually mirrors every stop change on a real broker, so each one must
        notify now."""
        row_id = signal_log.log_signal(
            symbol="BTC", direction="long", methods=["TrendFollowing"],
            score=70.0, score_breakdown={}, tier="⭐⭐",
            entry_price=100.0, stop_loss=100.0, take_profit=200.0, rr=3.0,
            regime="trending_up", session_quality="optimal", daily_trend="uptrend",
            reason="test", status="sent",
        )
        # Already past breakeven (breakeven_at set) so this cycle's move is a pure
        # trailing tighten, not the first breakeven transition.
        with signal_log._connect() as conn:
            conn.execute(
                "UPDATE signals SET breakeven_at = ?, original_stop_loss = ? WHERE id = ?",
                (1000.0, 95.0, row_id),
            )

        idx = pd.date_range("2024-01-01", periods=30, freq="1h")
        df = pd.DataFrame(
            {"open": [100.0] * 29 + [110.0], "high": [100.5] * 29 + [110.5],
             "low": [99.5] * 29 + [109.5], "close": [100.0] * 29 + [110.0],
             "volume": [1000.0] * 30},
            index=idx,
        )
        monkeypatch.setattr(tm.yahoo_data, "fetch_1h", lambda symbol, bars=500: df)
        monkeypatch.setattr(tm, "apply_all_indicators", lambda d: d)
        sent_messages = []
        monkeypatch.setattr(tm.tg, "send", lambda msg: sent_messages.append(msg) or True)

        tm.run_management_cycle({})

        row = signal_log.get_recent(limit=1)[0]
        assert row["id"] == row_id
        assert row["stop_loss"] > 100.0  # trailed up past the old breakeven level
        assert len(sent_messages) == 1
        assert "Trailing" in sent_messages[0]
        assert "<code>" in sent_messages[0]

    def test_time_based_tighten_end_to_end(self, isolated_signal_db, monkeypatch):
        """A top-tier signal, sent well past TIME_TIGHTEN_HOURS ago, sitting at a
        modest (sub-breakeven) profit: run_management_cycle should tighten the
        stop partway to entry, notify once, and record time_tighten_at — without
        ever reaching the (stronger) breakeven trigger."""
        row_id = signal_log.log_signal(
            symbol="BTC", direction="long", methods=["TrendFollowing"],
            score=85.0, score_breakdown={}, tier="⭐⭐⭐",
            entry_price=100.0, stop_loss=95.0, take_profit=115.0, rr=3.0,
            regime="trending_up", session_quality="optimal", daily_trend="uptrend",
            reason="test", status="sent",
        )
        old_ts = time.time() - tm.TIME_TIGHTEN_HOURS * 3600 - 60
        with signal_log._connect() as conn:
            conn.execute("UPDATE signals SET ts_utc = ? WHERE id = ?", (old_ts, row_id))

        idx = pd.date_range("2024-01-01", periods=30, freq="1h")
        df = pd.DataFrame(
            {"open": [100.0] * 29 + [102.0], "high": [100.5] * 29 + [102.5],
             "low": [99.5] * 29 + [101.5], "close": [100.0] * 29 + [102.0],
             "volume": [1000.0] * 30},
            index=idx,
        )
        monkeypatch.setattr(tm.yahoo_data, "fetch_1h", lambda symbol, bars=500: df)
        monkeypatch.setattr(tm, "apply_all_indicators", lambda d: d)
        sent_messages = []
        monkeypatch.setattr(tm.tg, "send", lambda msg: sent_messages.append(msg) or True)

        tm.run_management_cycle({})

        row = signal_log.get_recent(limit=1)[0]
        assert row["id"] == row_id
        assert row["stop_loss"] == pytest.approx(97.5)  # halfway from 95 to entry 100
        assert row["time_tighten_at"] is not None
        assert row["breakeven_at"] is None
        assert len(sent_messages) == 1
        assert "BTC" in sent_messages[0]
        assert f"#{row_id}" in sent_messages[0]

    def test_thesis_invalidation_notice_escapes_html_breaking_reason_text(
        self, isolated_signal_db, monkeypatch
    ):
        """Regression for a real 2026-07-23 bug: strategy exit reasons routinely
        contain raw comparison text like 'close=1.34 <= lower=1.34' — embedded
        unescaped in an HTML-parse-mode Telegram message, Telegram rejects the
        whole message with 'Unsupported start tag "="' (since '<' starts tag
        parsing and '=' isn't a valid tag-name character), silently dropping
        the notice. The message sent to Telegram must escape the reason text."""
        row_id = signal_log.log_signal(
            symbol="BTC", direction="long", methods=["TrendFollowing"],
            score=70.0, score_breakdown={}, tier="⭐⭐",
            entry_price=100.0, stop_loss=95.0, take_profit=115.0, rr=3.0,
            regime="trending_up", session_quality="optimal", daily_trend="uptrend",
            reason="test", status="sent",
        )
        idx = pd.date_range("2024-01-01", periods=30, freq="1h")
        df = pd.DataFrame(
            {"open": [100.0] * 30, "high": [100.5] * 30,
             "low": [99.5] * 30, "close": [100.0] * 30,
             "volume": [1000.0] * 30},
            index=idx,
        )
        monkeypatch.setattr(tm.yahoo_data, "fetch_1h", lambda symbol, bars=500: df)
        monkeypatch.setattr(tm, "apply_all_indicators", lambda d: d)
        sent_messages = []
        monkeypatch.setattr(tm.tg, "send", lambda msg: sent_messages.append(msg) or True)

        class _HtmlBreakingExit:
            def check_exit_signal(self, position, df):
                return True, "close=1.3366 <= lower=1.3361, RSI=35.1 (< 40)"

        tm.run_management_cycle({"TrendFollowing": _HtmlBreakingExit()})

        assert len(sent_messages) == 1
        assert "<=" not in sent_messages[0]
        assert "&lt;=" in sent_messages[0]
        row = signal_log.get_recent(limit=1)[0]
        assert row["id"] == row_id
        # DB/dashboard copy stays as plain, unescaped text — only the
        # Telegram-bound copy is escaped.
        assert "<=" in (row["management_note"] or "")
