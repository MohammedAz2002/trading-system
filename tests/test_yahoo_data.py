"""
Unit tests for src/data/yahoo_data.py's crypto zero-volume correction.

Added 2026-07-22: confirmed live that Yahoo's free crypto feed genuinely
returns literal 0 (not NaN) for roughly half of BTC/ETH/SOL/XRP's hourly
volume bars, silently corrupting every volume-weighted calculation for those
symbols (VWAP bands, OBV, the has_volume() gate). These tests don't hit the
network — they exercise the pure correction helper directly.
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import yahoo_data as yd


def _df_with_volume(volumes: list[float]) -> pd.DataFrame:
    n = len(volumes)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.linspace(100.0, 100.0 + n, n)
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close,
         "volume": volumes},
        index=idx,
    )


class TestFixCryptoZeroVolume:
    def test_forward_fills_zero_bars_for_crypto_ticker(self):
        df = _df_with_volume([100.0, 0.0, 0.0, 200.0, 0.0])
        fixed = yd._fix_crypto_zero_volume(df, "BTC-USD")
        assert list(fixed["volume"]) == [100.0, 100.0, 100.0, 200.0, 200.0]

    def test_leading_zero_bars_fall_back_to_zero(self):
        """No prior real value to forward-fill from — falls back to 0, only
        affects warm-up bars before the first real volume reading."""
        df = _df_with_volume([0.0, 0.0, 150.0])
        fixed = yd._fix_crypto_zero_volume(df, "ETH-USD")
        assert list(fixed["volume"]) == [0.0, 0.0, 150.0]

    def test_non_crypto_ticker_is_left_untouched(self):
        df = _df_with_volume([100.0, 0.0, 0.0, 200.0])
        fixed = yd._fix_crypto_zero_volume(df, "GC=F")
        assert list(fixed["volume"]) == [100.0, 0.0, 0.0, 200.0]

    def test_empty_dataframe_passthrough(self):
        df = pd.DataFrame()
        assert yd._fix_crypto_zero_volume(df, "BTC-USD").empty

    def test_has_volume_is_stable_after_fix(self):
        """Before this fix, has_volume()'s >50% nonzero threshold could flip
        cycle-to-cycle for crypto purely from Yahoo's random zero-fill gaps —
        after forward-filling, a real crypto feed should always read True."""
        volumes = [100.0 if i % 2 == 0 else 0.0 for i in range(40)]
        df = _df_with_volume(volumes)
        fixed = yd._fix_crypto_zero_volume(df, "SOL-USD")
        assert yd.has_volume(fixed) is True
