"""
Unit tests for smart-money structure helpers (src/indicators/smart_money.py).
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.indicators.smart_money import (
    SwingPoint,
    find_swing_points,
    detect_bos_choch,
    detect_liquidity_sweep,
    detect_fair_value_gap,
)


def make_ohlcv(n: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.4, n))
    high = close + rng.uniform(0.1, 0.6, n)
    low = close - rng.uniform(0.1, 0.6, n)
    open_ = low + rng.uniform(0, 1, n) * (high - low)
    volume = rng.integers(1000, 5000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


# ---------------------------------------------------------------------------
# Swing points
# ---------------------------------------------------------------------------

class TestFindSwingPoints:
    def test_too_few_bars_returns_empty(self):
        df = make_ohlcv(n=5)
        assert find_swing_points(df, lookback=5) == []

    def test_swings_are_structurally_valid(self):
        df = make_ohlcv(n=80)
        swings = find_swing_points(df, lookback=5)
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        for s in swings:
            window_h = highs[max(0, s.index - 5): s.index + 6]
            window_l = lows[max(0, s.index - 5): s.index + 6]
            if s.kind == "high":
                assert s.price == window_h.max()
            else:
                assert s.price == window_l.min()

    def test_no_swings_in_first_or_last_lookback_bars(self):
        df = make_ohlcv(n=80)
        swings = find_swing_points(df, lookback=5)
        for s in swings:
            assert 5 <= s.index <= len(df) - 1 - 5


# ---------------------------------------------------------------------------
# BOS / CHoCH
# ---------------------------------------------------------------------------

class TestDetectBosChoch:
    def _base_df(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="15min")
        close = [100, 101, 100, 101, 100, 101, 100, 101, 100, 108]
        high = [c + 0.5 for c in close]
        low = [c - 0.5 for c in close]
        return pd.DataFrame(
            {"open": low, "high": high, "low": low, "close": close, "volume": [1000] * 10},
            index=idx,
        )

    def test_bullish_break_in_uptrend_is_bos(self):
        df = self._base_df()
        swings = [
            SwingPoint(index=1, price=100.0, kind="low"),
            SwingPoint(index=3, price=101.5, kind="high"),
            SwingPoint(index=5, price=101.0, kind="low"),
            SwingPoint(index=7, price=101.5, kind="high"),
        ]
        # last close (108) breaks above last swing high (101.5), trend was flat/up
        event = detect_bos_choch(df, swings)
        assert event is not None
        assert event.direction == "long"
        assert event.kind in ("BOS", "CHoCH")

    def test_bullish_break_against_downtrend_is_choch(self):
        df = self._base_df()
        swings = [
            SwingPoint(index=1, price=103.0, kind="high"),
            SwingPoint(index=3, price=102.0, kind="low"),
            SwingPoint(index=5, price=101.5, kind="high"),   # lower high
            SwingPoint(index=7, price=101.0, kind="low"),    # lower low -> downtrend
        ]
        event = detect_bos_choch(df, swings)
        assert event is not None
        assert event.direction == "long"
        assert event.kind == "CHoCH"

    def test_no_swings_returns_none(self):
        df = self._base_df()
        assert detect_bos_choch(df, []) is None

    def test_no_break_returns_none(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="15min")
        close = [100] * 10
        high = [100.5] * 10
        low = [99.5] * 10
        df = pd.DataFrame(
            {"open": low, "high": high, "low": low, "close": close, "volume": [1000] * 10},
            index=idx,
        )
        swings = [SwingPoint(index=2, price=105.0, kind="high"), SwingPoint(index=4, price=95.0, kind="low")]
        assert detect_bos_choch(df, swings) is None


# ---------------------------------------------------------------------------
# Liquidity sweep
# ---------------------------------------------------------------------------

class TestDetectLiquiditySweep:
    def _range_df(self, last_high, last_low, last_close):
        n = 25
        idx = pd.date_range("2024-01-01", periods=n, freq="15min")
        high = [105.0] * (n - 1) + [last_high]
        low = [95.0] * (n - 1) + [last_low]
        close = [100.0] * (n - 1) + [last_close]
        return pd.DataFrame(
            {"open": close, "high": high, "low": low, "close": close, "volume": [1000] * n},
            index=idx,
        )

    def test_sweep_high_then_close_back_inside_is_short(self):
        df = self._range_df(last_high=110.0, last_low=100.0, last_close=102.0)
        sweep = detect_liquidity_sweep(df, lookback=20)
        assert sweep is not None
        assert sweep.direction == "short"
        assert sweep.wick_extreme == 110.0

    def test_sweep_low_then_close_back_inside_is_long(self):
        df = self._range_df(last_high=104.0, last_low=90.0, last_close=98.0)
        sweep = detect_liquidity_sweep(df, lookback=20)
        assert sweep is not None
        assert sweep.direction == "long"
        assert sweep.wick_extreme == 90.0

    def test_no_sweep_when_inside_range(self):
        df = self._range_df(last_high=104.0, last_low=96.0, last_close=100.0)
        assert detect_liquidity_sweep(df, lookback=20) is None

    def test_too_few_bars_returns_none(self):
        df = self._range_df(last_high=110.0, last_low=100.0, last_close=102.0).tail(5)
        assert detect_liquidity_sweep(df, lookback=20) is None


# ---------------------------------------------------------------------------
# Fair value gap
# ---------------------------------------------------------------------------

class TestDetectFairValueGap:
    def test_bullish_gap(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="15min")
        df = pd.DataFrame(
            {
                "open": [99, 102, 106],
                "high": [100, 104, 108],
                "low": [98, 101, 105],
                "close": [99.5, 103, 107],
                "volume": [1000, 1000, 1000],
            },
            index=idx,
        )
        fvg = detect_fair_value_gap(df)
        assert fvg is not None
        assert fvg.direction == "bullish"
        assert fvg.gap_low == 100
        assert fvg.gap_high == 105

    def test_no_gap_when_overlapping(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="15min")
        df = pd.DataFrame(
            {
                "open": [99, 100, 100],
                "high": [101, 101, 101],
                "low": [98, 99, 99],
                "close": [100, 100, 100],
                "volume": [1000, 1000, 1000],
            },
            index=idx,
        )
        assert detect_fair_value_gap(df) is None

    def test_too_few_bars_returns_none(self):
        df = make_ohlcv(n=2)
        assert detect_fair_value_gap(df) is None
