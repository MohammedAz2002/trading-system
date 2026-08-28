"""
Unit tests for src/dashboard_server.py's _build_close_notification().

Added 2026-07-27 alongside a real gap: the bot never sent a Telegram message
when a trade actually closed (hit target, hit stop, or expired) — the user
only found out by opening the dashboard, but manually mirrors every real
position on a broker and needs to know the moment it closes.
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dashboard_server import _build_close_notification


def _row(direction="long", entry=100.0, stop=95.0, original_stop=None, tp=115.0, rr=3.0):
    return {
        "id": 1, "symbol": "BTC", "direction": direction, "entry_price": entry,
        "stop_loss": stop, "original_stop_loss": original_stop if original_stop is not None else stop,
        "take_profit": tp, "rr": rr,
    }


class TestBuildCloseNotification:
    def test_expired_message(self):
        row = _row()
        msg = _build_close_notification(row, "expired", 105.0)
        assert "expired" in msg.lower()
        assert "BTC" in msg

    def test_includes_trade_id(self):
        """2026-07-28: every message about a trade must reference its ID so the
        user can tie messages back to a specific trade, especially after
        checking in hours later to a wall of notifications."""
        row = _row()
        row["id"] = 42
        msg = _build_close_notification(row, "hit_tp", 115.0)
        assert "#42" in msg

    def test_hit_take_profit_is_a_win(self):
        row = _row(direction="long", entry=100.0, stop=95.0, tp=115.0, rr=3.0)
        msg = _build_close_notification(row, "hit_tp", 115.0)
        assert "WIN" in msg
        assert "<code>115.00000</code>" in msg

    def test_hit_stop_never_moved_is_a_loss(self):
        row = _row(direction="long", entry=100.0, stop=95.0)
        msg = _build_close_notification(row, "hit_sl", 95.0)
        assert "LOSS" in msg

    def test_hit_stop_at_breakeven_level_is_a_scratch(self):
        # stop moved to entry (breakeven) before being hit -> real R ~ 0
        row = _row(direction="long", entry=100.0, stop=100.0, original_stop=95.0)
        msg = _build_close_notification(row, "hit_sl", 100.0)
        assert "Breakeven" in msg
        assert "WIN" not in msg and "LOSS" not in msg

    def test_hit_stop_after_trailing_locked_profit_is_a_win(self):
        # stop trailed well past entry before being hit -> real R > 0
        row = _row(direction="long", entry=100.0, stop=108.0, original_stop=95.0)
        msg = _build_close_notification(row, "hit_sl", 108.0)
        assert "WIN" in msg

    def test_short_direction_label(self):
        row = _row(direction="short", entry=100.0, stop=105.0, tp=85.0)
        msg = _build_close_notification(row, "hit_tp", 85.0)
        assert "SHORT" in msg
