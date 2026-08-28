"""
Unit tests for the signal-scoring engine (src/utils/scoring.py).

2026-08-28: rewritten alongside the scoring strip-down (see that module's
docstring) — confluence/diversity/rr/trend/session/regime are zero-weighted
now, so tests asserting they move the score were testing a mechanism that no
longer exists. Only the symbol component and the stacking penalty are real
levers; this file tests those plus the general score-bookkeeping invariants
(never negative, never exceeds MAX_SCORE, tier/send/log thresholds ordered
correctly) that still apply regardless of which components are active.

Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.market_regime import MarketRegime
from src.utils.scoring import (
    score_signal,
    MIN_SCORE_TO_SEND,
    NEAR_MISS_LOG_THRESHOLD,
    MAX_SCORE,
)

_GROUPS = {
    "TrendFollowing": "trend",
    "Momentum": "momentum",
    "MACDCrossover": "momentum",
    "MeanReversion": "level",
    "Breakout": "breakout",
    "LiquiditySweep": "liquidity",
}


def _score(strat_names, **overrides):
    """score_signal() with fixed, irrelevant-by-design values for the
    zero-weighted components (rr/h4_status/session_quality/regime) — any
    value would produce the same total, since those components contribute
    nothing to it now. Only strat_names/symbol/symbol_multipliers actually
    matter to the result."""
    kwargs = dict(
        strategy_groups=_GROUPS, rr=2.0, h4_status="aligned",
        session_quality="optimal", regime=MarketRegime.TRENDING_UP,
    )
    kwargs.update(overrides)
    return score_signal(strat_names, **kwargs)


class TestZeroWeightedComponents:
    """These components are intentionally inert (see scoring.py's 2026-08-28
    docstring) — pin that down so a future edit can't silently re-enable one
    without a deliberate, documented decision."""

    def test_confluence_and_diversity_contribute_nothing(self):
        one = _score(["TrendFollowing"])
        three_diverse = _score(["TrendFollowing", "Momentum", "MeanReversion"])
        assert one.breakdown["confluence"] == 0.0
        assert three_diverse.breakdown["confluence"] == 0.0
        assert one.breakdown["diversity"] == 0.0
        assert three_diverse.breakdown["diversity"] == 0.0
        # No stacking penalty at 3 methods (threshold is 4), and confluence/
        # diversity contribute 0 either way — same symbol default, same total.
        assert one.total == three_diverse.total

    def test_rr_trend_session_regime_contribute_nothing(self):
        weak = _score(["TrendFollowing"], rr=0.1, h4_status="opposed",
                       session_quality="off-peak", regime=MarketRegime.RANGING)
        strong = _score(["TrendFollowing"], rr=8.0, h4_status="aligned",
                         session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert weak.total == strong.total
        for key in ("rr", "trend", "session", "regime"):
            assert weak.breakdown[key] == 0.0
            assert strong.breakdown[key] == 0.0


class TestStackingPenalty:
    _FIVE = ["TrendFollowing", "Momentum", "MACDCrossover", "MeanReversion", "Breakout"]

    def test_four_or_more_methods_incurs_penalty(self):
        result = _score(self._FIVE[:4])
        assert result.breakdown["stacking_penalty"] == -18.0

    def test_three_methods_incurs_no_penalty(self):
        result = _score(self._FIVE[:3])
        assert result.breakdown["stacking_penalty"] == 0.0

    def test_stacking_penalty_pulls_total_below_unstacked_total(self):
        three = _score(self._FIVE[:3])
        five = _score(self._FIVE)
        assert five.total < three.total

    def test_total_never_negative_even_with_penalty_on_worst_symbol(self):
        result = _score(
            self._FIVE, symbol="WeakSymbol", symbol_multipliers={"WeakSymbol": 0.3},
        )
        assert result.total >= 0.0


class TestSymbolPerformance:
    def test_no_symbol_uses_neutral_affinity(self):
        result = _score(["TrendFollowing"])
        assert result.breakdown["symbol"] == 12.0  # 0.5 default affinity * 24 max

    def test_unnamed_symbol_defaults_to_neutral_multiplier(self):
        baseline = _score(["TrendFollowing"], symbol="EURUSD")
        with_unrelated = _score(["TrendFollowing"], symbol="EURUSD",
                                 symbol_multipliers={"GOOGL": 0.3})
        assert baseline.breakdown["symbol"] == with_unrelated.breakdown["symbol"]

    def test_boosted_symbol_scores_higher(self):
        boosted = _score(["TrendFollowing"], symbol="EURUSD",
                          symbol_multipliers={"EURUSD": 1.5})
        neutral = _score(["TrendFollowing"], symbol="EURUSD",
                          symbol_multipliers={"EURUSD": 1.0})
        assert boosted.breakdown["symbol"] > neutral.breakdown["symbol"]

    def test_downweighted_symbol_scores_lower(self):
        downweighted = _score(["TrendFollowing"], symbol="GOOGL",
                               symbol_multipliers={"GOOGL": 0.3})
        neutral = _score(["TrendFollowing"], symbol="GOOGL",
                          symbol_multipliers={"GOOGL": 1.0})
        assert downweighted.breakdown["symbol"] < neutral.breakdown["symbol"]
        assert downweighted.breakdown["symbol"] == 0.0  # multiplier at MULTIPLIER_MIN floors to 0 pts

    def test_symbol_is_the_only_lever_on_total(self):
        boosted = _score(["TrendFollowing"], symbol="EURUSD",
                          symbol_multipliers={"EURUSD": 1.5})
        downweighted = _score(["TrendFollowing"], symbol="EURUSD",
                               symbol_multipliers={"EURUSD": 0.3})
        assert boosted.total > downweighted.total
        assert boosted.total == boosted.breakdown["symbol"]  # nothing else contributes


class TestScoreBookkeeping:
    def test_total_never_exceeds_max_score(self):
        result = _score(
            ["TrendFollowing", "Momentum", "MeanReversion", "Breakout", "LiquiditySweep"],
            symbol="EURUSD", symbol_multipliers={"EURUSD": 1.5},
        )
        assert result.total <= MAX_SCORE

    def test_total_never_negative(self):
        result = _score(["TrendFollowing"], symbol="WeakSymbol",
                         symbol_multipliers={"WeakSymbol": 0.3})
        assert result.total >= 0.0

    def test_thresholds_ordered_below_max(self):
        assert 0 < NEAR_MISS_LOG_THRESHOLD < MIN_SCORE_TO_SEND < MAX_SCORE

    def test_tier_thresholds(self):
        low = _score(["TrendFollowing"])  # neutral symbol, no penalty -> 12.0
        high = _score(["TrendFollowing"], symbol="EURUSD",
                       symbol_multipliers={"EURUSD": 1.5})  # best symbol -> 24.0
        assert low.tier == "⭐"
        assert high.tier == "⭐⭐⭐"

    def test_overstacked_call_cannot_clear_send_threshold_regardless_of_symbol(self):
        # Best possible symbol score (24) minus the stacking penalty (18) = 6,
        # still below MIN_SCORE_TO_SEND (8) — a 4+ stack can never send.
        result = _score(
            ["TrendFollowing", "Momentum", "MACDCrossover", "MeanReversion"],
            symbol="EURUSD", symbol_multipliers={"EURUSD": 1.5},
        )
        assert result.should_send is False

    def test_proven_good_symbol_alone_clears_send_threshold(self):
        result = _score(["TrendFollowing"], symbol="EURUSD",
                         symbol_multipliers={"EURUSD": 1.2})
        assert result.should_send is True
