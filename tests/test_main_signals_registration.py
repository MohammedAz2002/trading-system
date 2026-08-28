"""
Guardrail tests for src/main_signals.py's strategy registration —
build_strategies() and STRATEGY_GROUPS must stay consistent with each other.

Added 2026-07-22 alongside the first parameter-variant strategy instances
(MeanReversion_Fast, LiquiditySweep_Wide, MarketStructure_Fast,
Breakout_Sensitive): every consumer (scoring.py, strategy_performance.py) looks
strategies up purely by their .name, so a name collision would silently merge
two strategies' track records, and a name missing from STRATEGY_GROUPS would
silently fall into scoring.py's "other" bucket — counted as a fully
independent diversity group from its own base strategy, reintroducing the
exact false-diversity bug fixed for VWAPBounce/MeanReversion on 2026-07-21.
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.main_signals import (
    build_strategies,
    STRATEGY_GROUPS,
    VOLUME_STRATEGIES,
    _is_counter_trend_mean_reversion,
    _MEAN_REVERSION_FAMILY,
)


class TestStrategyRegistration:
    def test_every_strategy_name_is_unique(self):
        strategies = build_strategies()
        names = [s.name for s in strategies]
        assert len(names) == len(set(names)), (
            f"duplicate strategy name(s) would merge their strategy_performance.py "
            f"track records: {[n for n in names if names.count(n) > 1]}"
        )

    def test_every_strategy_name_has_a_diversity_group(self):
        strategies = build_strategies()
        missing = [s.name for s in strategies if s.name not in STRATEGY_GROUPS]
        assert missing == [], (
            f"these strategy names are missing from STRATEGY_GROUPS and would "
            f"silently default to scoring.py's 'other' bucket: {missing}"
        )

    def test_volume_gated_names_are_real_strategy_names(self):
        """VOLUME_STRATEGIES should only ever reference names build_strategies()
        actually produces — a stale/typo'd entry would silently never match."""
        strategies = build_strategies()
        names = {s.name for s in strategies}
        assert VOLUME_STRATEGIES <= names


class TestCounterTrendMeanReversionFilter:
    """2026-07-25: traced every recent losing MeanReversion-family long on
    BTC/ETH/SOL/XRP and every one had daily_trend=downtrend already recorded,
    while shorts in that same downtrend won repeatedly — buying dips against a
    real, sustained trend instead of trading pullbacks WITH it. Blocked at the
    orchestration level, not inside the strategy classes.

    2026-08-19: briefly broadened to every strategy — REVERTED 2026-08-24
    after 5 live days showed it blocking 420 of ~527 raw long candidates
    (daily_trend sat on "downtrend" almost continuously) and collapsing
    signal output to ~0/day. See main_signals.py's docstring for the full
    postmortem. Back to reversal-family-only, where "don't fight the trend"
    is the strategy's own thesis rather than blocking a continuation
    strategy's whole job of catching a turn early."""

    def test_blocks_long_in_downtrend(self):
        for name in _MEAN_REVERSION_FAMILY:
            assert _is_counter_trend_mean_reversion(name, "long", "downtrend") is True

    def test_blocks_short_in_uptrend(self):
        for name in _MEAN_REVERSION_FAMILY:
            assert _is_counter_trend_mean_reversion(name, "short", "uptrend") is True

    def test_allows_long_in_uptrend_or_ranging_or_unknown(self):
        for name in _MEAN_REVERSION_FAMILY:
            for trend in ("uptrend", "ranging", "unknown"):
                assert _is_counter_trend_mean_reversion(name, "long", trend) is False

    def test_allows_short_in_downtrend_or_ranging_or_unknown(self):
        for name in _MEAN_REVERSION_FAMILY:
            for trend in ("downtrend", "ranging", "unknown"):
                assert _is_counter_trend_mean_reversion(name, "short", trend) is False

    def test_does_not_affect_other_strategies(self):
        assert _is_counter_trend_mean_reversion("TrendFollowing", "long", "downtrend") is False
        assert _is_counter_trend_mean_reversion("MarketStructure", "short", "uptrend") is False


class TestPerSymbolRestrictions:
    """2026-07-28: real per-(strategy, symbol) closed-trade data since the
    2026-07-20 reset (n>=5 each) showed the same strategy performing wildly
    differently by symbol — e.g. MeanReversion loses badly on XAUUSD (-0.72R
    avg) but MeanReversion_Fast is solidly profitable on that exact symbol
    (+0.20R avg). Restrictions applied as instance-level SUPPORTED_SYMBOLS
    overrides in build_strategies(), not in the strategy class files, since
    this is a live judgment call to revisit as more data arrives."""

    def _by_name(self, strategies, name):
        return next(s for s in strategies if s.name == name)

    def test_mean_reversion_drops_its_proven_bad_symbols(self):
        s = self._by_name(build_strategies(), "MeanReversion")
        for bad in ("SOL", "XAUUSD", "ETH", "XPTUSD", "USDJPY", "BTC"):
            assert bad not in s.SUPPORTED_SYMBOLS
        for good in ("EURUSD", "XRP"):
            assert good in s.SUPPORTED_SYMBOLS

    def test_mean_reversion_fast_keeps_xauusd_unlike_its_base(self):
        """The key differentiator: same edge, different parameters, opposite
        result on XAUUSD specifically."""
        s = self._by_name(build_strategies(), "MeanReversion_Fast")
        assert "XAUUSD" in s.SUPPORTED_SYMBOLS
        for bad in ("SOL", "ETH"):
            assert bad not in s.SUPPORTED_SYMBOLS
        for good in ("EURUSD", "XRP", "BTC"):
            assert good in s.SUPPORTED_SYMBOLS

    def test_vwap_bounce_drops_its_proven_bad_symbols(self):
        s = self._by_name(build_strategies(), "VWAPBounce")
        for bad in ("XPTUSD", "SOL", "XAUUSD", "ETH"):
            assert bad not in s.SUPPORTED_SYMBOLS
        assert "XRP" in s.SUPPORTED_SYMBOLS

    def test_fibonacci_pullback_drops_its_proven_bad_symbols(self):
        s = self._by_name(build_strategies(), "FibonacciPullback")
        for bad in ("BTC", "XPTUSD", "SOL"):
            assert bad not in s.SUPPORTED_SYMBOLS
        for good in ("EURUSD", "ETH"):
            assert good in s.SUPPORTED_SYMBOLS

    def test_liquidity_sweep_variants_drop_xptusd(self):
        for name in ("LiquiditySweep", "LiquiditySweep_Wide"):
            s = self._by_name(build_strategies(), name)
            assert "XPTUSD" not in s.SUPPORTED_SYMBOLS

    def test_liquidity_sweep_wide_keeps_its_proven_good_symbol(self):
        s = self._by_name(build_strategies(), "LiquiditySweep_Wide")
        assert "BTC" in s.SUPPORTED_SYMBOLS

    def test_untouched_strategies_keep_their_full_symbol_list(self):
        strategies = build_strategies()
        market_structure = self._by_name(strategies, "MarketStructure")
        market_structure_fast = self._by_name(strategies, "MarketStructure_Fast")
        for sym in ("BTC", "ETH", "XRP", "USDJPY"):
            assert sym in market_structure.SUPPORTED_SYMBOLS
            assert sym in market_structure_fast.SUPPORTED_SYMBOLS
