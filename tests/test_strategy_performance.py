"""
Unit tests for src/utils/strategy_performance.py.
Run:  python -m pytest tests/ -v

All tests use the isolated_signal_db fixture (see conftest.py) — none of them
touch the real project-root signals.db.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import signal_log
from src.utils import strategy_performance as sp


def _seed_trade(strategy: str, outcome: str, rr: float = 3.0, seq: int = 0,
                 methods: list[str] | None = None) -> int:
    """Insert one closed 'sent' signal contributed to by `strategy`, backdated
    deterministically by `seq` so ordering (and consecutive-loss detection) is
    predictable regardless of wall-clock timing."""
    methods = methods or [strategy]
    row_id = signal_log.log_signal(
        symbol="BTC", direction="long", methods=methods,
        score=70.0, score_breakdown={}, tier="⭐⭐",
        entry_price=100.0, stop_loss=95.0, take_profit=100.0 + rr * 5,
        rr=rr, regime="trending_up", session_quality="optimal",
        daily_trend="uptrend", reason="seed", status="sent",
    )
    signal_log.update_price(row_id, 100.0, outcome=outcome)
    with signal_log._connect() as conn:
        conn.execute("UPDATE signals SET ts_utc = ? WHERE id = ?", (1000.0 + seq, row_id))
    return row_id


class TestGetPerformance:
    def test_below_min_sample_is_neutral(self, isolated_signal_db):
        for i in range(5):
            _seed_trade("TrendFollowing", "hit_tp", rr=2.0, seq=i)
        perf = sp.get_performance("TrendFollowing")
        assert perf.trades == 5
        assert perf.multiplier == 1.0
        assert perf.should_warn is False

    def test_unseen_strategy_is_neutral(self, isolated_signal_db):
        perf = sp.get_performance("NeverFiredYet")
        assert perf.trades == 0
        assert perf.multiplier == 1.0

    def test_strong_positive_expectancy_boosts_multiplier_to_cap(self, isolated_signal_db):
        for i in range(sp.MIN_SAMPLE_SIZE + 5):
            _seed_trade("MeanReversion", "hit_tp", rr=3.0, seq=i)
        perf = sp.get_performance("MeanReversion")
        assert perf.expectancy_r == 3.0
        assert perf.multiplier == sp.MULTIPLIER_MAX

    def test_strong_negative_expectancy_lowers_multiplier_to_floor(self, isolated_signal_db):
        for i in range(sp.MIN_SAMPLE_SIZE + 5):
            _seed_trade("Breakout", "hit_sl", seq=i)
        perf = sp.get_performance("Breakout")
        assert perf.expectancy_r == -1.0
        assert perf.multiplier == sp.MULTIPLIER_MIN

    def test_should_warn_on_consecutive_losses(self, isolated_signal_db):
        for i in range(10):
            _seed_trade("LiquiditySweep", "hit_tp", rr=1.0, seq=i)
        for i in range(10, 15):
            _seed_trade("LiquiditySweep", "hit_sl", seq=i)
        perf = sp.get_performance("LiquiditySweep")
        assert perf.should_warn is True
        assert "consecutive" in perf.warn_reason.lower()

    def test_no_warn_when_within_limits(self, isolated_signal_db):
        for i in range(sp.MIN_SAMPLE_SIZE):
            outcome = "hit_tp" if i % 2 == 0 else "hit_sl"
            _seed_trade("MACDCrossover", outcome, rr=2.0, seq=i)
        perf = sp.get_performance("MACDCrossover")
        assert perf.should_warn is False

    def test_only_counts_trades_this_strategy_contributed_to(self, isolated_signal_db):
        for i in range(sp.MIN_SAMPLE_SIZE + 5):
            _seed_trade("MarketStructure", "hit_tp", rr=2.0, seq=i,
                        methods=["MarketStructure", "MACDCrossover"])
        for i in range(sp.MIN_SAMPLE_SIZE + 5, sp.MIN_SAMPLE_SIZE + 10):
            _seed_trade("unrelated", "hit_sl", seq=i, methods=["SomeOtherStrategy"])
        perf = sp.get_performance("MarketStructure")
        assert perf.trades == sp.MIN_SAMPLE_SIZE + 5

    def test_rejected_and_open_rows_are_excluded(self, isolated_signal_db):
        for i in range(sp.MIN_SAMPLE_SIZE):
            _seed_trade("Momentum", "hit_tp", rr=2.0, seq=i)
        # a rejected near-miss and a still-open sent signal for the same strategy
        signal_log.log_signal(
            symbol="ETH", direction="long", methods=["Momentum"], score=30.0,
            score_breakdown={}, tier="⭐", entry_price=100.0, stop_loss=95.0,
            take_profit=110.0, rr=2.0, regime="ranging", session_quality="normal",
            daily_trend="unknown", reason="near-miss", status="rejected",
        )
        signal_log.log_signal(
            symbol="SOL", direction="long", methods=["Momentum"], score=70.0,
            score_breakdown={}, tier="⭐⭐", entry_price=100.0, stop_loss=95.0,
            take_profit=110.0, rr=2.0, regime="ranging", session_quality="normal",
            daily_trend="unknown", reason="still open", status="sent",
        )
        perf = sp.get_performance("Momentum")
        assert perf.trades == sp.MIN_SAMPLE_SIZE


class TestGetAllPerformance:
    def test_returns_entry_for_every_requested_name(self, isolated_signal_db):
        result = sp.get_all_performance(["TrendFollowing", "Momentum", "Breakout"])
        assert set(result.keys()) == {"TrendFollowing", "Momentum", "Breakout"}
        assert all(isinstance(v, sp.StrategyPerformance) for v in result.values())
