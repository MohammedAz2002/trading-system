"""
Unit tests for technical indicators.
Run:  python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.indicators.technical import (
    calculate_ema,
    calculate_rsi,
    calculate_adx,
    calculate_bollinger_bands,
    calculate_donchian_channels,
    calculate_atr,
    calculate_volume_avg,
    apply_all_indicators,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.1, 2.0, n)
    low = close - rng.uniform(0.1, 2.0, n)
    open_ = low + rng.uniform(0, 1, n) * (high - low)
    volume = rng.integers(1000, 10000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def df():
    return make_ohlcv()


@pytest.fixture
def df_small():
    return make_ohlcv(n=10)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class TestEMA:
    def test_adds_column(self, df):
        result = calculate_ema(df, 50)
        assert "ema_50" in result.columns

    def test_first_n_minus_1_are_nan(self, df):
        result = calculate_ema(df, 50)
        assert result["ema_50"].iloc[:49].isna().all()

    def test_values_are_finite(self, df):
        result = calculate_ema(df, 20)
        assert result["ema_20"].dropna().apply(np.isfinite).all()

    def test_original_df_unchanged(self, df):
        original = df.copy()
        calculate_ema(df, 50)
        pd.testing.assert_frame_equal(df, original)

    def test_multiple_periods(self, df):
        df = calculate_ema(df, 50)
        df = calculate_ema(df, 200)
        assert "ema_50" in df.columns
        assert "ema_200" in df.columns

    def test_invalid_period(self, df):
        with pytest.raises(ValueError):
            calculate_ema(df, 0)


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

class TestRSI:
    def test_adds_column(self, df):
        result = calculate_rsi(df)
        assert "rsi_14" in result.columns

    def test_range_0_to_100(self, df):
        result = calculate_rsi(df)
        vals = result["rsi_14"].dropna()
        assert (vals >= 0).all() and (vals <= 100).all()

    def test_custom_period(self, df):
        result = calculate_rsi(df, period=21)
        assert "rsi_21" in result.columns


# ---------------------------------------------------------------------------
# ADX
# ---------------------------------------------------------------------------

class TestADX:
    def test_adds_all_columns(self, df):
        result = calculate_adx(df)
        assert "adx_14" in result.columns
        assert "plus_di_14" in result.columns
        assert "minus_di_14" in result.columns

    def test_adx_non_negative(self, df):
        result = calculate_adx(df)
        vals = result["adx_14"].dropna()
        assert (vals >= 0).all()


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

class TestBollingerBands:
    def test_adds_all_columns(self, df):
        result = calculate_bollinger_bands(df)
        assert "bb_upper_20" in result.columns
        assert "bb_middle_20" in result.columns
        assert "bb_lower_20" in result.columns
        assert "bb_width_20" in result.columns

    def test_upper_above_lower(self, df):
        result = calculate_bollinger_bands(df)
        valid = result.dropna(subset=["bb_upper_20", "bb_lower_20"])
        assert (valid["bb_upper_20"] >= valid["bb_lower_20"]).all()

    def test_middle_between_bands(self, df):
        result = calculate_bollinger_bands(df)
        valid = result.dropna(subset=["bb_upper_20", "bb_lower_20", "bb_middle_20"])
        assert (valid["bb_middle_20"] <= valid["bb_upper_20"]).all()
        assert (valid["bb_middle_20"] >= valid["bb_lower_20"]).all()


# ---------------------------------------------------------------------------
# Donchian Channels
# ---------------------------------------------------------------------------

class TestDonchianChannels:
    def test_adds_all_columns(self, df):
        result = calculate_donchian_channels(df)
        assert "dc_upper_20" in result.columns
        assert "dc_lower_20" in result.columns
        assert "dc_middle_20" in result.columns

    def test_upper_above_lower(self, df):
        result = calculate_donchian_channels(df)
        valid = result.dropna()
        assert (valid["dc_upper_20"] >= valid["dc_lower_20"]).all()

    def test_middle_is_mean_of_bands(self, df):
        result = calculate_donchian_channels(df)
        valid = result.dropna()
        expected_middle = (valid["dc_upper_20"] + valid["dc_lower_20"]) / 2
        pd.testing.assert_series_equal(valid["dc_middle_20"], expected_middle, check_names=False)


# ---------------------------------------------------------------------------
# ATR
# ---------------------------------------------------------------------------

class TestATR:
    def test_adds_column(self, df):
        result = calculate_atr(df)
        assert "atr_14" in result.columns

    def test_non_negative(self, df):
        result = calculate_atr(df)
        vals = result["atr_14"].dropna()
        assert (vals >= 0).all()


# ---------------------------------------------------------------------------
# Volume Average
# ---------------------------------------------------------------------------

class TestVolumeAvg:
    def test_adds_column(self, df):
        result = calculate_volume_avg(df)
        assert "vol_avg_20" in result.columns

    def test_matches_pandas_rolling(self, df):
        result = calculate_volume_avg(df, period=20)
        expected = df["volume"].rolling(20, min_periods=20).mean()
        pd.testing.assert_series_equal(result["vol_avg_20"], expected, check_names=False)


# ---------------------------------------------------------------------------
# apply_all_indicators
# ---------------------------------------------------------------------------

class TestApplyAll:
    def test_all_columns_present(self, df):
        result = apply_all_indicators(df)
        expected_cols = [
            "ema_50", "ema_200", "rsi_14", "adx_14", "plus_di_14", "minus_di_14",
            "bb_upper_20", "bb_middle_20", "bb_lower_20", "bb_width_20",
            "dc_upper_20", "dc_lower_20", "dc_middle_20",
            "atr_14", "vol_avg_20",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_no_crash_on_minimum_data(self, df_small):
        # Should not raise even with very few bars
        result = apply_all_indicators(df_small)
        assert result is not None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_missing_column_raises(self):
        df = pd.DataFrame({"close": [1, 2, 3]})
        with pytest.raises(ValueError, match="missing required columns"):
            calculate_ema(df, 2)

    def test_empty_df_raises(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError, match="empty"):
            calculate_ema(df, 10)

    def test_nan_in_input_handled(self):
        df = make_ohlcv(n=100)
        df.loc[df.index[10:20], "close"] = np.nan
        result = calculate_rsi(df)
        # Should not raise — NaN propagates cleanly
        assert "rsi_14" in result.columns
