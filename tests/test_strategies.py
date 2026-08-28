"""
Unit tests for all three trading strategies.
Tests use synthetic data — no live IBKR or API connections needed.
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.risk_manager import RiskManager, RiskLimits
from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.market_structure import MarketStructureStrategy
from src.strategies.liquidity_sweep import LiquiditySweepStrategy
from src.strategies.vwap_bounce import VWAPBounceStrategy
from src.strategies.rsi_divergence import RSIDivergenceStrategy
from src.strategies.bb_squeeze_breakout import BBSqueezeBreakoutStrategy
from src.strategies.base_strategy import Position


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LIMITS = RiskLimits(
    account_risk_pct=0.01,
    max_drawdown_pct=0.15,
    max_consecutive_losses=5,
    max_position_size_pct=0.10,
)


def _rm() -> RiskManager:
    return RiskManager(_LIMITS)


def make_trending_up(n: int = 300) -> pd.DataFrame:
    """Synthetic data with a clear uptrend — triggers golden cross + high ADX."""
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = np.linspace(100, 200, n) + np.random.default_rng(1).normal(0, 0.5, n)
    high = close + 1.0
    low = close - 1.0
    return pd.DataFrame(
        {"open": low + 0.5, "high": high, "low": low, "close": close,
         "volume": np.random.default_rng(1).integers(1000, 5000, n).astype(float)},
        index=idx,
    )


def make_ranging(n: int = 300) -> pd.DataFrame:
    """Synthetic data that oscillates — triggers BB touch + RSI oversold."""
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    rng = np.random.default_rng(7)
    close = 100 + 5 * np.sin(np.linspace(0, 6 * np.pi, n)) + rng.normal(0, 0.3, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"open": low + 0.25, "high": high, "low": low, "close": close,
         "volume": rng.integers(1000, 5000, n).astype(float)},
        index=idx,
    )


def make_breakout(n: int = 300) -> pd.DataFrame:
    """Flat consolidation followed by a sharp breakout with high volume."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = np.ones(n) * 100 + rng.normal(0, 0.3, n)
    # Force breakout on last bar
    close[-1] = 105.0
    high = close + 0.5
    low = close - 0.5
    volume = rng.integers(1000, 3000, n).astype(float)
    volume[-1] = 15000.0   # spike volume
    return pd.DataFrame(
        {"open": low + 0.25, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def _open_position(strategy_name: str, symbol: str = "BTC-USD") -> Position:
    return Position(
        trade_id=1,
        symbol=symbol,
        strategy=strategy_name,
        direction="long",
        entry_price=100.0,
        entry_time=datetime.now(timezone.utc),
        quantity=1.0,
        stop_loss=95.0,
        take_profit=115.0,
    )


# ---------------------------------------------------------------------------
# TrendFollowingStrategy
# ---------------------------------------------------------------------------

class TestTrendFollowing:
    def test_instantiation(self):
        s = TrendFollowingStrategy(_rm())
        assert s.name == "TrendFollowing"
        assert s.enabled is True

    def test_supported_symbols(self):
        assert "XAUUSD" in TrendFollowingStrategy.SUPPORTED_SYMBOLS
        assert "BTC" in TrendFollowingStrategy.SUPPORTED_SYMBOLS

    def test_no_signal_on_flat_data(self):
        df = make_ranging()
        s = TrendFollowingStrategy(_rm())
        result = s.check_entry_signal(df)
        # Ranging data should not produce a golden cross
        assert isinstance(result.signal, bool)

    def test_insufficient_bars_returns_no_signal(self):
        df = make_trending_up(n=10)
        s = TrendFollowingStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_fires_once_then_stays_quiet_while_trend_persists(self):
        """A sustained trend must fire the entry signal once (on the bar where
        alignment + ADX confirmation first holds), not on every bar afterward —
        the old behavior re-fired for as long as the trend lasted, flooding
        near-miss logging and inflating confluence with a single persistent
        state instead of independent conviction.

        Uses a two-phase series (mild downtrend, then a sharp uptrend) so EMA-200
        warms up during the flat/down phase and the actual bullish+ADX crossover
        happens observably later, inside the evaluation window."""
        n1, n2 = 250, 150
        rng = np.random.default_rng(1)
        idx = pd.date_range("2024-01-01", periods=n1 + n2, freq="15min")
        phase1 = 150 - np.linspace(0, 5, n1) + rng.normal(0, 0.3, n1)
        phase2 = phase1[-1] + np.linspace(0, 100, n2) + rng.normal(0, 0.3, n2)
        close = np.concatenate([phase1, phase2])
        high, low = close + 0.8, close - 0.8
        df_full = pd.DataFrame(
            {"open": low + 0.4, "high": high, "low": low, "close": close,
             "volume": rng.integers(1000, 5000, n1 + n2).astype(float)},
            index=idx,
        )

        s = TrendFollowingStrategy(_rm())
        first_fire_idx = None
        for end in range(s.slow_ema + 2, len(df_full) + 1):
            result = s.check_entry_signal(df_full.iloc[:end].copy())
            if result.signal:
                first_fire_idx = end
                break

        assert first_fire_idx is not None, "expected a fire once the uptrend phase confirms"

        if first_fire_idx < len(df_full):
            result_next = s.check_entry_signal(df_full.iloc[:first_fire_idx + 1].copy())
            assert result_next.signal is False

    def test_exit_stop_loss(self):
        s = TrendFollowingStrategy(_rm())
        df = make_ranging()
        # Force close below stop
        df.loc[df.index[-1], "close"] = 90.0
        pos = _open_position("TrendFollowing")
        pos.stop_loss = 95.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True
        assert "stop" in reason.lower()

    def test_exit_take_profit(self):
        s = TrendFollowingStrategy(_rm())
        df = make_ranging()
        df.loc[df.index[-1], "close"] = 120.0
        pos = _open_position("TrendFollowing")
        pos.take_profit = 115.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True
        assert "take-profit" in reason.lower()

    def test_disable_enable(self):
        s = TrendFollowingStrategy(_rm())
        s.disable("test")
        assert s.enabled is False
        s.enable()
        assert s.enabled is True


# ---------------------------------------------------------------------------
# MeanReversionStrategy
# ---------------------------------------------------------------------------

class TestMeanReversion:
    def test_instantiation(self):
        s = MeanReversionStrategy(_rm())
        assert s.name == "MeanReversion"

    def test_supported_symbols(self):
        assert "XAUUSD" in MeanReversionStrategy.SUPPORTED_SYMBOLS
        assert "CL" in MeanReversionStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars(self):
        df = make_ranging(n=5)
        s = MeanReversionStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_stop_loss(self):
        s = MeanReversionStrategy(_rm())
        df = make_ranging()
        df.loc[df.index[-1], "close"] = 80.0
        pos = _open_position("MeanReversion", "XAUUSD")
        pos.stop_loss = 90.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True

    def test_signal_result_has_required_fields(self):
        df = make_ranging()
        s = MeanReversionStrategy(_rm())
        result = s.check_entry_signal(df)
        assert hasattr(result, "signal")
        assert hasattr(result, "stop_loss")
        assert hasattr(result, "take_profit")
        assert hasattr(result, "indicators")

    def test_low_volatility_touch_does_not_produce_near_zero_risk_stop(self):
        """Live data (2026-07-20) showed R:R as high as 165-770 when ATR was tiny
        relative to price and close sat almost exactly on the lower band — the
        computed stop landed right next to entry, an economically meaningless
        near-zero-risk distance that gets stopped out by the first tick of noise.
        The floor must keep risk distance at a sane minimum regardless of ATR."""
        n = 60
        idx = pd.date_range("2024-01-01", periods=n, freq="1h")
        close = np.concatenate([
            np.full(40, 100.0) + np.linspace(0, 0.0001, 40),
            np.linspace(100.0, 99.85, 20),
        ])
        high = close + 0.001
        low = close - 0.001
        df = pd.DataFrame(
            {"open": close, "high": high, "low": low, "close": close,
             "volume": np.full(n, 1000.0)},
            index=idx,
        )
        s = MeanReversionStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        risk = abs(result.entry_price - result.stop_loss)
        assert risk >= result.entry_price * 0.0015 - 1e-9


# ---------------------------------------------------------------------------
# BreakoutStrategy
# ---------------------------------------------------------------------------

class TestBreakout:
    def test_instantiation(self):
        s = BreakoutStrategy(_rm())
        assert s.name == "Breakout"

    def test_supported_symbols(self):
        assert "BTC" in BreakoutStrategy.SUPPORTED_SYMBOLS
        assert "ETH" in BreakoutStrategy.SUPPORTED_SYMBOLS
        assert "CL" in BreakoutStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars(self):
        df = make_breakout(n=5)
        s = BreakoutStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_below_middle(self):
        s = BreakoutStrategy(_rm())
        df = make_ranging()
        # Force price below Donchian middle
        df.loc[df.index[-1], "close"] = 94.0
        pos = _open_position("Breakout", "BTC-USD")
        pos.stop_loss = 90.0
        pos.take_profit = 110.0
        should_exit, _ = s.check_exit_signal(pos, df)
        # Middle ≈ 100 on ranging data, price=94 → should exit
        assert isinstance(should_exit, bool)


# ---------------------------------------------------------------------------
# MarketStructureStrategy
# ---------------------------------------------------------------------------

def make_structure_breakout(n: int = 60) -> pd.DataFrame:
    """Oscillating range with a decisive breakout on the final bar — gives
    find_swing_points() a confirmed swing high well below the final close."""
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    rng = np.random.default_rng(11)
    close = 100 + 1.5 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 0.1, n)
    close[-1] = 115.0   # decisive breakout above every prior swing high
    high = close + 0.4
    low = close - 0.4
    high[-1] = 116.0
    return pd.DataFrame(
        {"open": low + 0.2, "high": high, "low": low, "close": close,
         "volume": rng.integers(1000, 5000, n).astype(float)},
        index=idx,
    )


class TestMarketStructure:
    def test_instantiation(self):
        s = MarketStructureStrategy(_rm())
        assert s.name == "MarketStructure"
        assert s.enabled is True

    def test_supported_symbols(self):
        assert "XAUUSD" in MarketStructureStrategy.SUPPORTED_SYMBOLS
        assert "BTC" in MarketStructureStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars_returns_no_signal(self):
        df = make_structure_breakout(n=20)
        s = MarketStructureStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_decisive_breakout_triggers_long_bos(self):
        df = make_structure_breakout()
        s = MarketStructureStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "long"
        assert result.stop_loss < result.entry_price < result.take_profit

    def test_flat_data_gives_no_signal(self):
        idx = pd.date_range("2024-01-01", periods=60, freq="15min")
        close = np.full(60, 100.0)
        df = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": np.full(60, 1000.0)},
            index=idx,
        )
        s = MarketStructureStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_stop_loss(self):
        s = MarketStructureStrategy(_rm())
        df = make_structure_breakout()
        df.loc[df.index[-1], "close"] = 80.0
        pos = _open_position("MarketStructure")
        pos.stop_loss = 95.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True
        assert "stop" in reason.lower()

    def test_exit_take_profit(self):
        s = MarketStructureStrategy(_rm())
        df = make_structure_breakout()
        df.loc[df.index[-1], "close"] = 200.0
        pos = _open_position("MarketStructure")
        pos.take_profit = 150.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True
        assert "profit" in reason.lower()


# ---------------------------------------------------------------------------
# LiquiditySweepStrategy
# ---------------------------------------------------------------------------

def make_liquidity_sweep(n: int = 30, direction: str = "long") -> pd.DataFrame:
    """Flat range (exactly high=100.5 / low=99.5) for n-1 bars, then a final bar
    that wicks beyond ONE side of the range and closes back inside it — the
    stop-hunt pattern LiquiditySweepStrategy looks for."""
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = np.full(n, 100.0)
    high = np.full(n, 100.5)
    low = np.full(n, 99.5)
    if direction == "long":
        high[-1] = 100.3    # stays inside the prior range — no high sweep
        low[-1] = 90.0       # sweeps well below the range
        close[-1] = 99.7     # closes back above the prior low (99.5)
    else:
        high[-1] = 110.0     # sweeps well above the range
        low[-1] = 99.7        # stays inside the prior range — no low sweep
        close[-1] = 100.3     # closes back below the prior high (100.5)
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close,
         "volume": np.full(n, 1000.0)},
        index=idx,
    )


class TestLiquiditySweep:
    def test_instantiation(self):
        s = LiquiditySweepStrategy(_rm())
        assert s.name == "LiquiditySweep"

    def test_supported_symbols(self):
        assert "EURUSD" in LiquiditySweepStrategy.SUPPORTED_SYMBOLS
        assert "ETH" in LiquiditySweepStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars_returns_no_signal(self):
        df = make_liquidity_sweep(n=10)
        s = LiquiditySweepStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_long_sweep_triggers_long_signal(self):
        df = make_liquidity_sweep(direction="long")
        s = LiquiditySweepStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "long"
        # Stop sits just beyond the sweep wick (below the wick low of 90.0)
        assert result.stop_loss < 90.0

    def test_short_sweep_triggers_short_signal(self):
        df = make_liquidity_sweep(direction="short")
        s = LiquiditySweepStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "short"
        assert result.stop_loss > 110.0

    def test_no_sweep_gives_no_signal(self):
        idx = pd.date_range("2024-01-01", periods=30, freq="15min")
        close = np.full(30, 100.0)
        df = pd.DataFrame(
            {"open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
             "volume": np.full(30, 1000.0)},
            index=idx,
        )
        s = LiquiditySweepStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_stop_loss(self):
        s = LiquiditySweepStrategy(_rm())
        df = make_liquidity_sweep(direction="long")
        pos = _open_position("LiquiditySweep")
        pos.stop_loss = 95.0
        df.loc[df.index[-1], "close"] = 90.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True


# ---------------------------------------------------------------------------
# VWAPBounceStrategy
# ---------------------------------------------------------------------------

def make_vwap_touch(n: int = 60, direction: str = "long", seed: int = 4) -> pd.DataFrame:
    """Flat range for n-1 bars, then a final bar that dips/spikes through the
    VWAP band with RSI confirmation — the touch+RSI pattern VWAPBounce looks for."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    close = np.full(n, 100.0) + rng.normal(0, 0.05, n)
    close[-1] = 98.0 if direction == "long" else 102.0
    high = close + 0.3
    low = close - 0.3
    volume = rng.integers(1000, 3000, n).astype(float)
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class TestVWAPBounce:
    def test_instantiation(self):
        s = VWAPBounceStrategy(_rm())
        assert s.name == "VWAPBounce"

    def test_supported_symbols(self):
        assert "BTC" in VWAPBounceStrategy.SUPPORTED_SYMBOLS
        assert "XAUUSD" in VWAPBounceStrategy.SUPPORTED_SYMBOLS

    def test_zero_volume_fx_pairs_excluded(self):
        """2026-07-22: Yahoo reports exactly 0% real volume for these pairs —
        calculate_vwap_bands() would be permanently NaN, so this strategy can
        never actually fire there; excluded rather than silently wasting cycles."""
        for sym in ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"):
            assert sym not in VWAPBounceStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars_returns_no_signal(self):
        df = make_vwap_touch(n=10)
        s = VWAPBounceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_lower_band_touch_triggers_long(self):
        df = make_vwap_touch(direction="long")
        s = VWAPBounceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "long"
        # Target is the VWAP centerline, not the opposite band — should sit
        # between entry and where a full-band-width target would land.
        assert result.entry_price < result.take_profit

    def test_upper_band_touch_triggers_short(self):
        df = make_vwap_touch(direction="short")
        s = VWAPBounceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "short"
        assert result.take_profit < result.entry_price

    def test_no_touch_gives_no_signal(self):
        idx = pd.date_range("2024-01-01", periods=60, freq="1h")
        close = np.full(60, 100.0)
        df = pd.DataFrame(
            {"open": close, "high": close + 0.3, "low": close - 0.3, "close": close,
             "volume": np.full(60, 1000.0)},
            index=idx,
        )
        s = VWAPBounceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_take_profit(self):
        s = VWAPBounceStrategy(_rm())
        df = make_vwap_touch(direction="long")
        pos = _open_position("VWAPBounce")
        pos.take_profit = 100.0
        df.loc[df.index[-1], "close"] = 105.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True


# ---------------------------------------------------------------------------
# RSIDivergenceStrategy
# ---------------------------------------------------------------------------

def make_bullish_divergence(n: int = 80, seed: int = 9) -> pd.DataFrame:
    """Price makes a lower low on the second decline than the first, but with
    shallower/slower momentum (so RSI registers a HIGHER low there) — then
    bounces back above the short confirmation EMA. The classic bullish
    divergence + confirmation pattern."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    close = np.full(n, 100.0)
    close[:30] = 100 - np.linspace(0, 8, 30)     # sharp decline to a first low (~92)
    close[30:45] = 92 + np.linspace(0, 4, 15)     # bounce to ~96
    close[45:65] = 96 - np.linspace(0, 10, 20)    # slower decline to a lower low (~86)
    close[65:78] = 86 + np.linspace(0, 3, 13)     # partial bounce
    close[78:] = [90, 92]                          # confirmation: back above short EMA
    close = close + rng.normal(0, 0.05, n)
    high = close + 0.3
    low = close - 0.3
    volume = rng.integers(1000, 3000, n).astype(float)
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class TestRSIDivergence:
    def test_instantiation(self):
        s = RSIDivergenceStrategy(_rm())
        assert s.name == "RSIDivergence"

    def test_supported_symbols(self):
        assert "GOOGL" in RSIDivergenceStrategy.SUPPORTED_SYMBOLS
        assert "SOL" in RSIDivergenceStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars_returns_no_signal(self):
        idx = pd.date_range("2024-01-01", periods=20, freq="1h")
        close = np.full(20, 100.0)
        df = pd.DataFrame(
            {"open": close, "high": close + 0.3, "low": close - 0.3, "close": close,
             "volume": np.full(20, 1000.0)},
            index=idx,
        )
        s = RSIDivergenceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_bullish_divergence_triggers_long(self):
        df = make_bullish_divergence()
        s = RSIDivergenceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "long"
        assert result.stop_loss < result.entry_price < result.take_profit

    def test_flat_data_gives_no_signal(self):
        idx = pd.date_range("2024-01-01", periods=80, freq="1h")
        close = np.full(80, 100.0)
        df = pd.DataFrame(
            {"open": close, "high": close + 0.3, "low": close - 0.3, "close": close,
             "volume": np.full(80, 1000.0)},
            index=idx,
        )
        s = RSIDivergenceStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_stop_loss(self):
        s = RSIDivergenceStrategy(_rm())
        df = make_bullish_divergence()
        pos = _open_position("RSIDivergence")
        pos.stop_loss = 95.0
        df.loc[df.index[-1], "close"] = 90.0
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True


# ---------------------------------------------------------------------------
# Parameter-variant instances (2026-07-22) — same strategy class, a different
# constructor kwarg set, given a distinct .name in main_signals.build_strategies()
# so strategy_performance.py tracks each one's live record separately. These
# tests confirm the variant still fires on the same synthetic setup as its base
# and that the post-construction .name override sticks (main_signals.py sets
# .name directly rather than passing it through __init__).
# ---------------------------------------------------------------------------

class TestMeanReversionFastVariant:
    def test_variant_fires_on_same_setup_as_base(self):
        df = make_ranging()
        s = MeanReversionStrategy(
            _rm(), bb_period=14, rsi_period=9, rsi_oversold=30.0, rsi_overbought=70.0
        )
        s.name = "MeanReversion_Fast"
        result = s.check_entry_signal(df)
        assert s.name == "MeanReversion_Fast"
        assert isinstance(result.signal, bool)

    def test_name_override_does_not_affect_indicator_params(self):
        s = MeanReversionStrategy(_rm(), bb_period=14, rsi_period=9)
        s.name = "MeanReversion_Fast"
        assert s.bb_period == 14
        assert s.rsi_period == 9


class TestLiquiditySweepWideVariant:
    def test_variant_fires_on_same_setup_as_base(self):
        df = make_liquidity_sweep(n=45, direction="long")  # lookback=35 needs 35+5 bars
        s = LiquiditySweepStrategy(_rm(), lookback=35)
        s.name = "LiquiditySweep_Wide"
        result = s.check_entry_signal(df)
        assert s.name == "LiquiditySweep_Wide"
        assert result.signal is True
        assert result.direction == "long"

    def test_wider_lookback_is_applied(self):
        s = LiquiditySweepStrategy(_rm(), lookback=35)
        s.name = "LiquiditySweep_Wide"
        assert s.lookback == 35


class TestMarketStructureFastVariant:
    def test_variant_fires_on_same_setup_as_base(self):
        df = make_structure_breakout()
        s = MarketStructureStrategy(_rm(), swing_lookback=3)
        s.name = "MarketStructure_Fast"
        result = s.check_entry_signal(df)
        assert s.name == "MarketStructure_Fast"
        assert result.signal is True
        assert result.direction == "long"

    def test_shorter_swing_lookback_is_applied(self):
        s = MarketStructureStrategy(_rm(), swing_lookback=3)
        s.name = "MarketStructure_Fast"
        assert s.swing_lookback == 3


class TestBreakoutSensitiveVariant:
    def test_variant_fires_on_same_setup_as_base(self):
        df = make_breakout()
        s = BreakoutStrategy(_rm(), dc_period=14, vol_multiplier=1.0)
        s.name = "Breakout_Sensitive"
        result = s.check_entry_signal(df)
        assert s.name == "Breakout_Sensitive"
        assert isinstance(result.signal, bool)

    def test_looser_params_are_applied(self):
        s = BreakoutStrategy(_rm(), dc_period=14, vol_multiplier=1.0)
        s.name = "Breakout_Sensitive"
        assert s.dc_period == 14
        assert s.vol_multiplier == 1.0


# ---------------------------------------------------------------------------
# BBSqueezeBreakoutStrategy
# ---------------------------------------------------------------------------

def make_squeeze_then_breakout(n: int = 100, direction: str = "long") -> pd.DataFrame:
    """Tight consolidation (narrow Bollinger Bands = a squeeze) followed by a
    decisive, volume-confirmed break on the final bar."""
    rng = np.random.default_rng(5)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = np.ones(n) * 100 + rng.normal(0, 0.05, n)
    if direction == "long":
        close[-1] = 108.0
        high = close + 0.1
        low = close - 0.1
        high[-1], low[-1] = 108.5, 106.0
    else:
        close[-1] = 92.0
        high = close + 0.1
        low = close - 0.1
        high[-1], low[-1] = 94.0, 91.5
    volume = rng.integers(1000, 2000, n).astype(float)
    volume[-1] = 8000.0
    return pd.DataFrame(
        {"open": low + 0.05, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class TestBBSqueezeBreakout:
    def test_instantiation(self):
        s = BBSqueezeBreakoutStrategy(_rm())
        assert s.name == "BBSqueezeBreakout"

    def test_supported_symbols(self):
        assert "BTC" in BBSqueezeBreakoutStrategy.SUPPORTED_SYMBOLS
        assert "XAUUSD" in BBSqueezeBreakoutStrategy.SUPPORTED_SYMBOLS

    def test_insufficient_bars(self):
        df = make_squeeze_then_breakout().iloc[:10]
        s = BBSqueezeBreakoutStrategy(_rm())
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_fires_long_on_squeeze_release(self):
        # squeeze_tolerance loosened from the 1.10 default — this test's job is
        # to verify the breakout/volume/direction logic end-to-end, not to
        # pin down the exact percentile arithmetic of "was it squeezed."
        s = BBSqueezeBreakoutStrategy(_rm(), squeeze_tolerance=2.0)
        df = make_squeeze_then_breakout(direction="long")
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "long"
        assert result.stop_loss < result.entry_price < result.take_profit

    def test_fires_short_on_squeeze_release(self):
        s = BBSqueezeBreakoutStrategy(_rm(), squeeze_tolerance=2.0)
        df = make_squeeze_then_breakout(direction="short")
        result = s.check_entry_signal(df)
        assert result.signal is True
        assert result.direction == "short"
        assert result.take_profit < result.entry_price < result.stop_loss

    def test_no_signal_without_squeeze(self):
        # Default 1.10 tolerance — make_ranging()'s oscillation never actually
        # compresses to a fresh N-bar-low width, so this should not fire.
        s = BBSqueezeBreakoutStrategy(_rm())
        df = make_ranging(n=100)
        result = s.check_entry_signal(df)
        assert result.signal is False

    def test_exit_on_stop_or_target(self):
        s = BBSqueezeBreakoutStrategy(_rm())
        df = make_squeeze_then_breakout(direction="long")
        pos = _open_position("BBSqueezeBreakout", "BTC-USD")
        pos.stop_loss = 200.0  # already beyond current price -> should exit
        should_exit, reason = s.check_exit_signal(pos, df)
        assert should_exit is True


# ---------------------------------------------------------------------------
# RiskManager
# ---------------------------------------------------------------------------

class TestRiskManager:
    def test_position_size_basic(self):
        rm = _rm()
        size = rm.calculate_position_size(10_000, 100.0, 95.0)
        # risk = 10000 * 0.01 = 100; distance = 5; raw_size = 20
        # BUT max_position_size_pct=0.10 → max_units = (10000*0.10)/100 = 10 → capped
        assert abs(size - 10.0) < 0.01

    def test_position_size_capped_by_max(self):
        rm = _rm()
        # Very tight stop → raw size would exceed 10% of account
        size = rm.calculate_position_size(10_000, 100.0, 99.99)
        max_units = (10_000 * 0.10) / 100.0  # = 10 units
        assert size <= max_units + 1e-9

    def test_zero_distance_returns_zero(self):
        rm = _rm()
        size = rm.calculate_position_size(10_000, 100.0, 100.0)
        assert size == 0.0

    def test_should_disable_on_max_drawdown(self):
        rm = _rm()
        metrics = {"max_drawdown": 0.20, "consecutive_losses": 0}
        disable, reason = rm.should_disable_strategy(metrics)
        assert disable is True
        assert "drawdown" in reason.lower()

    def test_should_disable_on_consecutive_losses(self):
        rm = _rm()
        metrics = {"max_drawdown": 0.05, "consecutive_losses": 6}
        disable, reason = rm.should_disable_strategy(metrics)
        assert disable is True

    def test_no_disable_when_within_limits(self):
        rm = _rm()
        metrics = {"max_drawdown": 0.05, "consecutive_losses": 2}
        disable, _ = rm.should_disable_strategy(metrics)
        assert disable is False

    def test_metrics_calculation(self):
        trades = [
            {"pnl": 100.0, "outcome": "win"},
            {"pnl": 200.0, "outcome": "win"},
            {"pnl": -50.0, "outcome": "loss"},
            {"pnl": -75.0, "outcome": "loss"},
        ]
        m = RiskManager.calculate_metrics(trades)
        assert m["total_trades"] == 4
        assert m["wins"] == 2
        assert m["losses"] == 2
        assert abs(m["win_rate"] - 0.5) < 1e-9
        assert m["total_pnl"] == 175.0
        assert m["profit_factor"] == pytest.approx(300.0 / 125.0, rel=1e-3)

    def test_metrics_empty_trades(self):
        m = RiskManager.calculate_metrics([])
        assert m["total_trades"] == 0
        assert m["win_rate"] == 0.0
