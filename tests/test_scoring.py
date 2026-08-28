"""
Unit tests for the weighted signal-scoring engine (src/utils/scoring.py).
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
)

_GROUPS = {
    "TrendFollowing": "trend",
    "Momentum": "momentum",
    "MACDCrossover": "momentum",
    "MeanReversion": "level",
    "Breakout": "breakout",
    "LiquiditySweep": "liquidity",
}


class TestScoreSignal:
    def test_total_never_exceeds_100(self):
        result = score_signal(
            ["TrendFollowing", "Momentum", "MeanReversion", "Breakout", "LiquiditySweep"],
            _GROUPS, rr=10.0, h4_status="aligned", session_quality="optimal",
            regime=MarketRegime.TRENDING_UP,
        )
        assert result.total <= 100.0

    def test_total_never_negative(self):
        result = score_signal(
            ["TrendFollowing"], _GROUPS, rr=0.1, h4_status="opposed",
            session_quality="off-peak", regime=MarketRegime.RANGING,
        )
        assert result.total >= 0.0

    def test_more_agreement_scores_higher(self):
        one = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                            session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        two = score_signal(["TrendFollowing", "Momentum"], _GROUPS, rr=2.0, h4_status="aligned",
                            session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert two.total > one.total

    def test_diverse_groups_score_higher_than_same_group(self):
        # Momentum and MACDCrossover are both in the "momentum" group
        same_group = score_signal(["Momentum", "MACDCrossover"], _GROUPS, rr=2.0,
                                   h4_status="aligned", session_quality="optimal",
                                   regime=MarketRegime.TRENDING_UP)
        # TrendFollowing ("trend") and MeanReversion ("level") are different groups
        diverse = score_signal(["TrendFollowing", "MeanReversion"], _GROUPS, rr=2.0,
                                h4_status="aligned", session_quality="optimal",
                                regime=MarketRegime.TRENDING_UP)
        assert diverse.breakdown["diversity"] > same_group.breakdown["diversity"]

    def test_rr_floor_scores_zero(self):
        result = score_signal(["TrendFollowing"], _GROUPS, rr=1.0, h4_status="aligned",
                               session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert result.breakdown["rr"] == 0.0

    def test_rr_above_ceiling_caps_at_max(self):
        at_ceiling = score_signal(["TrendFollowing"], _GROUPS, rr=3.0, h4_status="aligned",
                                   session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        above_ceiling = score_signal(["TrendFollowing"], _GROUPS, rr=8.0, h4_status="aligned",
                                      session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert at_ceiling.breakdown["rr"] == above_ceiling.breakdown["rr"]

    def test_trend_unavailable_is_not_punished_like_opposed(self):
        unavailable = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="unavailable",
                                    session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        opposed = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="opposed",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert unavailable.breakdown["trend"] > opposed.breakdown["trend"]

    def test_session_quality_ordering(self):
        optimal = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        off_peak = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                 session_quality="off-peak", regime=MarketRegime.TRENDING_UP)
        assert optimal.breakdown["session"] > off_peak.breakdown["session"]

    def test_regime_fit_beats_regime_mismatch(self):
        fit = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                            session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        mismatch = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                 session_quality="optimal", regime=MarketRegime.RANGING)
        assert fit.breakdown["regime"] > mismatch.breakdown["regime"]

    def test_unknown_regime_uses_neutral_affinity(self):
        result = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                               session_quality="optimal", regime=None)
        assert result.breakdown["regime"] == 4.0  # 0.5 default affinity * 8 max

    def test_single_strong_signal_can_clear_send_threshold(self):
        # One method, but everything else lines up — this is the case the old hard
        # AND-gates (confluence>=2) made impossible.
        result = score_signal(
            ["LiquiditySweep"], _GROUPS, rr=2.5, h4_status="aligned",
            session_quality="optimal", regime=MarketRegime.RANGING,
        )
        assert result.should_send is True

    def test_weak_signal_stays_below_near_miss_threshold(self):
        # Weak on every component, including a poorly-performing symbol — the
        # new symbol component (2026-08-05) defaults to a neutral 5.0/10 when
        # no symbol is given, which is the right default elsewhere but would
        # mask this test's "everything about this signal is bad" intent.
        result = score_signal(
            ["TrendFollowing"], _GROUPS, rr=1.0, h4_status="opposed",
            session_quality="off-peak", regime=MarketRegime.RANGING,
            symbol="WeakSymbol", symbol_multipliers={"WeakSymbol": 0.3},
        )
        assert result.total < NEAR_MISS_LOG_THRESHOLD
        assert result.should_log is False
        assert result.should_send is False

    def test_tier_thresholds(self):
        low = score_signal(["TrendFollowing"], _GROUPS, rr=1.2, h4_status="unavailable",
                            session_quality="normal", regime=None)
        # 2026-08-19: the trend component alone no longer carries enough weight
        # to push a signal into the top tier (see scoring.py's _TREND_ALIGNED
        # comment) — reaching ⭐⭐⭐ now also needs a proven symbol edge, which
        # is exactly the intent (the old "high" example here reached ⭐⭐⭐ on
        # confluence+trend+session alone, the same shape as the trades that
        # turned out to be the worst performers in the 671-trade audit).
        high = score_signal(
            ["TrendFollowing", "Momentum", "MACDCrossover"], _GROUPS, rr=1.5,
            h4_status="aligned", session_quality="optimal", regime=MarketRegime.TRENDING_UP,
            symbol="EURUSD", symbol_multipliers={"EURUSD": 1.5},
        )
        assert low.tier == "⭐"
        assert high.tier == "⭐⭐⭐"

    def test_min_score_to_send_is_reachable_and_below_max(self):
        assert 0 < MIN_SCORE_TO_SEND < 100
        assert 0 < NEAR_MISS_LOG_THRESHOLD < MIN_SCORE_TO_SEND


class TestWeightedConfluence:
    def test_no_multipliers_matches_unweighted_baseline(self):
        with_none = score_signal(["TrendFollowing", "Momentum"], _GROUPS, rr=2.0,
                                  h4_status="aligned", session_quality="optimal",
                                  regime=MarketRegime.TRENDING_UP)
        with_empty = score_signal(["TrendFollowing", "Momentum"], _GROUPS, rr=2.0,
                                   h4_status="aligned", session_quality="optimal",
                                   regime=MarketRegime.TRENDING_UP, strategy_multipliers={})
        assert with_none.total == with_empty.total
        assert with_none.breakdown["confluence"] == with_empty.breakdown["confluence"]

    def test_unnamed_strategy_defaults_to_neutral_multiplier(self):
        baseline = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                 session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        with_unrelated_multiplier = score_signal(
            ["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
            session_quality="optimal", regime=MarketRegime.TRENDING_UP,
            strategy_multipliers={"SomeOtherStrategy": 1.5},
        )
        assert baseline.breakdown["confluence"] == with_unrelated_multiplier.breakdown["confluence"]

    def test_boosted_strategy_scores_higher_confluence(self):
        boosted = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                strategy_multipliers={"TrendFollowing": 1.5})
        neutral = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                strategy_multipliers={"TrendFollowing": 1.0})
        assert boosted.breakdown["confluence"] > neutral.breakdown["confluence"]

    def test_downweighted_strategy_scores_lower_confluence(self):
        downweighted = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                     session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                     strategy_multipliers={"TrendFollowing": 0.5})
        neutral = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                strategy_multipliers={"TrendFollowing": 1.0})
        assert downweighted.breakdown["confluence"] < neutral.breakdown["confluence"]

    def test_confluence_still_capped_at_max_even_with_boosted_multipliers(self):
        result = score_signal(
            ["TrendFollowing", "Momentum", "MeanReversion"], _GROUPS, rr=2.0,
            h4_status="aligned", session_quality="optimal", regime=MarketRegime.TRENDING_UP,
            strategy_multipliers={"TrendFollowing": 1.5, "Momentum": 1.5, "MeanReversion": 1.5},
        )
        assert result.breakdown["confluence"] == 24.0


class TestStackingPenalty:
    _FIVE = ["TrendFollowing", "Momentum", "MACDCrossover", "MeanReversion", "Breakout"]

    def test_five_or_more_methods_incurs_penalty(self):
        result = score_signal(self._FIVE, _GROUPS, rr=2.0, h4_status="aligned",
                               session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert result.breakdown["stacking_penalty"] == -18.0

    # 2026-08-19: threshold lowered 5 -> 4 on a fuller 671-trade breakdown —
    # method_count==4 (n=120, -0.083R avg) was nearly as bad as 5+ (n=32,
    # -0.275R avg), both clearly worse than 1-2 methods. See scoring.py's
    # _STACKING_PENALTY_THRESHOLD comment.
    def test_four_methods_now_incurs_penalty(self):
        result = score_signal(self._FIVE[:4], _GROUPS, rr=2.0, h4_status="aligned",
                               session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert result.breakdown["stacking_penalty"] == -18.0

    def test_three_methods_incurs_no_penalty(self):
        result = score_signal(self._FIVE[:3], _GROUPS, rr=2.0, h4_status="aligned",
                               session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert result.breakdown["stacking_penalty"] == 0.0

    def test_stacking_penalty_can_pull_total_below_three_method_total(self):
        # 2026-08-15 audit: 5+ agreeing strategies replicated as *worse* than
        # fewer methods in both halves of a time-split — this must be
        # reflected as "more agreement" no longer meaning "higher score"
        # past that point.
        three = score_signal(self._FIVE[:3], _GROUPS, rr=2.0, h4_status="aligned",
                              session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        five = score_signal(self._FIVE, _GROUPS, rr=2.0, h4_status="aligned",
                             session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert five.total < three.total

    def test_total_never_negative_even_with_stacking_penalty(self):
        result = score_signal(
            self._FIVE, _GROUPS, rr=0.1, h4_status="opposed", session_quality="off-peak",
            regime=MarketRegime.RANGING, symbol="WeakSymbol",
            symbol_multipliers={"WeakSymbol": 0.3},
        )
        assert result.total >= 0.0


class TestSymbolPerformance:
    def test_no_symbol_uses_neutral_affinity(self):
        result = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                               session_quality="optimal", regime=MarketRegime.TRENDING_UP)
        assert result.breakdown["symbol"] == 12.0  # 0.5 default affinity * 24 max

    def test_unnamed_symbol_defaults_to_neutral_multiplier(self):
        baseline = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                 session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                 symbol="EURUSD")
        with_unrelated = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                       session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                       symbol="EURUSD", symbol_multipliers={"GOOGL": 0.3})
        assert baseline.breakdown["symbol"] == with_unrelated.breakdown["symbol"]

    def test_boosted_symbol_scores_higher(self):
        boosted = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                symbol="EURUSD", symbol_multipliers={"EURUSD": 1.5})
        neutral = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                symbol="EURUSD", symbol_multipliers={"EURUSD": 1.0})
        assert boosted.breakdown["symbol"] > neutral.breakdown["symbol"]

    def test_downweighted_symbol_scores_lower(self):
        downweighted = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                     session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                     symbol="GOOGL", symbol_multipliers={"GOOGL": 0.3})
        neutral = score_signal(["TrendFollowing"], _GROUPS, rr=2.0, h4_status="aligned",
                                session_quality="optimal", regime=MarketRegime.TRENDING_UP,
                                symbol="GOOGL", symbol_multipliers={"GOOGL": 1.0})
        assert downweighted.breakdown["symbol"] < neutral.breakdown["symbol"]
        assert downweighted.breakdown["symbol"] == 0.0  # multiplier at MULTIPLIER_MIN floors to 0 pts

    def test_total_still_never_exceeds_100_with_symbol_boost(self):
        result = score_signal(
            ["TrendFollowing", "Momentum", "MeanReversion", "Breakout", "LiquiditySweep"],
            _GROUPS, rr=10.0, h4_status="aligned", session_quality="optimal",
            regime=MarketRegime.TRENDING_UP,
            symbol="EURUSD", symbol_multipliers={"EURUSD": 1.5},
        )
        assert result.total <= 100.0
