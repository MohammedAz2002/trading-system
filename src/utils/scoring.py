"""
Weighted 0-100 signal scoring engine.

Replaces the old pass/fail gate cascade (confluence>=2 AND diversity>=2 groups AND
4H-EMA-aligned AND R:R>=1.5) with a transparent score. Each component below is a soft
contribution instead of an all-or-nothing gate, so a single very strong setup can still
clear MIN_SCORE_TO_SEND without needing a crowd of strategies to agree.

Freshness, session-open, cooldown, and crypto-sentiment-suppress remain hard gates in
main_signals.py (data integrity / spam control, not opinion) — only confluence, diversity,
4H alignment, and R:R quality moved into this score. R:R still has one minimal hard floor
(MIN_RR_HARD_FLOOR) applied by the caller before scoring, since a sub-1.0 R:R is
structurally a bad trade no matter what else lines up.
"""

from dataclasses import dataclass
from typing import Optional

from src.models.market_regime import MarketRegime
from src.utils.symbol_performance import MULTIPLIER_MAX as _SYMBOL_MULT_MAX
from src.utils.symbol_performance import MULTIPLIER_MIN as _SYMBOL_MULT_MIN

# ---------------------------------------------------------------------------
# Tunable knobs — watch signals.db / the dashboard for a few days and adjust
# these two first. Lower MIN_SCORE_TO_SEND for more signals, raise it for fewer
# but higher-conviction ones.
#
# 2026-07-19: raised 45 -> 60 (the ⭐⭐ tier boundary) after the first real batch
# of closed trades showed the ⭐ tier (45-59) wasn't earning its keep and the
# user asked to see fewer, higher-confidence signals. Sample was small (12
# closed trades) — revisit once there's more data rather than trusting this
# number forever.
# 2026-07-22: lowered 60 -> 50 — that decision predated trade management
# (breakeven/trailing), the degenerate-stop-floor fix, and the diversity-group
# correlation fix, all of which changed what a given score actually means.
# User wants more signal volume to learn from while the system is still being
# validated; reopening the ⭐ tier under today's more correct pipeline rather
# than trusting the old verdict forever.
#
# 2026-08-15: full component-vs-outcome correlation audit on 645 closed 'sent'
# trades (signals.db). Every existing component was within noise of zero
# correlation with realized R — confluence -0.05, diversity -0.04, rr -0.00,
# trend -0.04, session +0.02, regime +0.02 — and this held even after
# simulating the 2026-08-12 RR-curve fix on the same historical rows (-0.08,
# still flat/negative). A first-half-vs-second-half split showed most
# per-symbol and per-strategy "edges" reverse sign between halves (noise, not
# a real edge) — except two things that replicated in BOTH halves:
#   (1) method_count>=5 (many strategies stacking on one call) was reliably
#       bad — 31.6% win/-0.328R first half, 31.2% win/-0.393R second half,
#       vs ~37-45% for 1-4 methods in the same halves. Nothing in the old
#       formula penalized this (confluence/diversity only saturate, never go
#       negative), even though it's the one pattern that held up out-of-sample.
#   (2) the live-adaptive symbol component (added 2026-08-05) was the only
#       component with a positive-sign correlation (+0.08, n=63 — small but
#       not negative like everything else), consistent with it re-deriving
#       from rolling real results instead of a fixed assumption.
# Rebalanced accordingly: added an explicit stacking penalty for the one
# replicated bad pattern, shrank the weight of every component that showed
# flat/unstable correlation (trend, session, regime, diversity, the RR curve
# shape) rather than removing them outright (still directionally reasonable
# priors, just not proven enough to carry heavy weight), and grew the
# live-adaptive symbol component's weight since it's the one mechanism that
# self-corrects from real results rather than a static belief. Max achievable
# total dropped from ~100 to ~90 as a result — MIN_SCORE_TO_SEND, tier cutoffs,
# and NEAR_MISS_LOG_THRESHOLD below are rescaled to match the same percentile
# of the new max, not left as absolute numbers tuned for the old ceiling.
# Cannot promise this raises win rate — the audit found no strong recoverable
# edge in this sample at all, only one thing worth actively penalizing and one
# worth trusting slightly more. Re-run this same audit once enough post-fix
# trades close to see whether the picture holds.
# ---------------------------------------------------------------------------
MIN_SCORE_TO_SEND = 45.0
NEAR_MISS_LOG_THRESHOLD = 22.0
MIN_RR_HARD_FLOOR = 1.0
# 2026-07-20: real closed-trade data showed a MeanReversion edge case (near-zero
# ATR relative to price) producing R:R as high as 165-770 — a degenerate, meaningless
# risk calc, not a genuinely great setup, and it lost (guaranteed near-instant
# stop-out from a stop sitting almost on entry). No legitimate ATR/band/swing-based
# stop should produce R:R this extreme, so treat it as a data-integrity failure and
# reject it rather than let "highest nominal R:R" selection trust it.
MAX_RR_SANITY_CEILING = 20.0

_CONFLUENCE_PER_METHOD = 10.0
# 2026-08-05: was 35 — cut to 25 (and the freed 10 points handed to the new
# "symbol" component below) after a score-vs-outcome breakdown on ~500 closed
# trades showed confluence depth was flatly NOT predictive of win rate
# (methods=1: 39%, =2: 41%, =4: 37%, =5: 35%) while symbol identity was one of
# the biggest spreads in the whole dataset (EURUSD 54% vs GOOGL 21%, similar
# sample sizes) despite the score having zero symbol awareness. Confluence was
# the single largest weight in the formula for a signal that turned out not to
# carry its weight; still capped (not removed) since >=2 strategies agreeing is
# still a reasonable floor-level sanity check, just not a strong edge signal.
# 2026-08-15: cut 25 -> 24 as part of the broader rebalance below — see
# MIN_SCORE_TO_SEND's comment. The real fix for over-stacking is
# _STACKING_PENALTY, not shrinking this cap further; this cap still exists as
# a floor-level "some agreement" sanity check.
_CONFLUENCE_MAX = 24.0
_DIVERSITY_PER_GROUP = 4.0
_DIVERSITY_MAX = 8.0
_RR_MAX = 8.0
_RR_FLOOR_FOR_SCORE = 1.0
_RR_SWEET_SPOT = 1.5
_RR_CEIL_FOR_SCORE = 3.0
# 2026-08-19: full win/loss breakdown on 671 closed 'sent' trades found this
# component isn't just flat/unpredictive (like the 2026-08-15 audit found for
# several others) — it's backwards. 4H-"aligned" trades (n=477) averaged
# -0.092R; 4H-"opposed" trades (n=193) averaged +0.007R, i.e. better. Same
# story from two other angles in the same dataset: LONG trades overall
# (n=308, -0.143R avg) badly lagged SHORT (n=363, +0.002R avg) across nearly
# every individual strategy's direction split, and buying deep-oversold RSI
# (<40, the classic "4H aligned long" setup) was one of the worst RSI buckets
# (-0.228R avg). All three point at the same mechanism: a short-term 4H
# uptick inside a bigger, still-intact daily downtrend (daily_trend=
# 'downtrend' on 78% of this dataset's rows) reads as "4H aligned" and scores
# well, but is actually a bounce getting sold back into the real trend — see
# _is_counter_trend_mean_reversion below, now broadened for the same reason.
# Not flipping the sign outright (that would just overfit the opposite way to
# one bear-leaning multi-week window) — shrinking the weight and flattening
# the spread so this component can no longer meaningfully swing a signal into
# score-70+ territory on its own, matching precedent for other components the
# 2026-08-15 audit found unreliable. Revisit once there's data spanning a
# genuine uptrend to see whether "aligned" starts earning its old weight back.
_TREND_ALIGNED = 4.0
_TREND_NEUTRAL = 3.0
_TREND_OPPOSED = 2.0
_SESSION_POINTS = {"optimal": 8.0, "normal": 5.0, "off-peak": 2.0}
_REGIME_MAX = 8.0
_DEFAULT_AFFINITY = 0.5
# 2026-08-05: new component (src/utils/symbol_performance.py) — same
# down-weight-only, MIN_SAMPLE_SIZE-gated multiplier pattern as confluence's
# per-strategy weighting above, just keyed by symbol instead of strategy.
# 2026-08-15: raised 10 -> 24 — the only component whose correlation with
# realized R was positive rather than flat/negative in the 2026-08-15 audit
# (see MIN_SCORE_TO_SEND's comment), and the only one that's live-adaptive
# rather than a fixed assumption.
_SYMBOL_MAX = 24.0

# 2026-08-15: method_count>=5 (many strategies stacking on one call) was the
# one pattern that replicated in both halves of a time-split audit — reliably
# worse than 1-4 methods in both halves, not just noise in one slice. Nothing
# in confluence/diversity above can express this since they only saturate,
# never go negative — this is a real penalty, not a cap.
# 2026-08-19: lowered 5 -> 4 on a fuller 671-trade breakdown by method_count —
# 4-method trades (n=120, -0.083R avg) are nearly as bad as 5+ (n=32,
# -0.275R avg), both clearly worse than 1-2 methods (n=514, -0.015 to
# -0.054R avg). The threshold was drawn at the old audit's sample boundary,
# not a real cliff in the data — 4 belongs on the penalized side too.
_STACKING_PENALTY_THRESHOLD = 4
_STACKING_PENALTY = 18.0

# Per-strategy regime affinity (0.0-1.0). Missing strategy/regime pairs default to
# _DEFAULT_AFFINITY (neutral). Trend strategies favor trending regimes, mean-reversion
# and liquidity-sweep favor ranging/volatile, breakout strategies favor volatile.
STRATEGY_REGIME_AFFINITY: dict[str, dict[MarketRegime, float]] = {
    "TrendFollowing": {
        MarketRegime.TRENDING_UP: 1.0, MarketRegime.TRENDING_DOWN: 1.0,
        MarketRegime.VOLATILE: 0.3, MarketRegime.RANGING: 0.1,
    },
    "Momentum": {
        MarketRegime.TRENDING_UP: 0.9, MarketRegime.TRENDING_DOWN: 0.9,
        MarketRegime.VOLATILE: 0.5, MarketRegime.RANGING: 0.2,
    },
    "MACDCrossover": {
        MarketRegime.TRENDING_UP: 0.9, MarketRegime.TRENDING_DOWN: 0.9,
        MarketRegime.VOLATILE: 0.4, MarketRegime.RANGING: 0.2,
    },
    "MarketStructure": {
        MarketRegime.TRENDING_UP: 0.9, MarketRegime.TRENDING_DOWN: 0.9,
        MarketRegime.VOLATILE: 0.6, MarketRegime.RANGING: 0.3,
    },
    "MeanReversion": {
        MarketRegime.RANGING: 1.0, MarketRegime.VOLATILE: 0.4,
        MarketRegime.TRENDING_UP: 0.2, MarketRegime.TRENDING_DOWN: 0.2,
    },
    "FibonacciPullback": {
        MarketRegime.RANGING: 0.7, MarketRegime.TRENDING_UP: 0.8,
        MarketRegime.TRENDING_DOWN: 0.8, MarketRegime.VOLATILE: 0.3,
    },
    "LiquiditySweep": {
        MarketRegime.RANGING: 0.9, MarketRegime.VOLATILE: 0.9,
        MarketRegime.TRENDING_UP: 0.5, MarketRegime.TRENDING_DOWN: 0.5,
    },
    "Breakout": {
        MarketRegime.VOLATILE: 1.0, MarketRegime.RANGING: 0.3,
        MarketRegime.TRENDING_UP: 0.6, MarketRegime.TRENDING_DOWN: 0.6,
    },
    "VolumeBreakout": {
        MarketRegime.VOLATILE: 1.0, MarketRegime.RANGING: 0.3,
        MarketRegime.TRENDING_UP: 0.6, MarketRegime.TRENDING_DOWN: 0.6,
    },
    "SmartMoneyFlow": {
        MarketRegime.TRENDING_UP: 0.7, MarketRegime.TRENDING_DOWN: 0.7,
        MarketRegime.VOLATILE: 0.6, MarketRegime.RANGING: 0.4,
    },
}


@dataclass
class ScoreResult:
    """Result of score_signal(). total is 0-100, breakdown maps component -> points."""
    total: float
    breakdown: dict
    tier: str  # "⭐" | "⭐⭐" | "⭐⭐⭐"

    @property
    def should_send(self) -> bool:
        return self.total >= MIN_SCORE_TO_SEND

    @property
    def should_log(self) -> bool:
        return self.total >= NEAR_MISS_LOG_THRESHOLD


def _tier(total: float) -> str:
    # 2026-08-15: cutoffs rescaled from 60/80 to the same percentile (60%/80%)
    # of the new ~90-point max after the component rebalance — see
    # MIN_SCORE_TO_SEND's comment.
    if total >= 72:
        return "⭐⭐⭐"
    if total >= 54:
        return "⭐⭐"
    return "⭐"


def tier_for_score(total: float) -> str:
    """Public wrapper around _tier() for callers that re-derive a tier after
    adjusting a technical score post-hoc (e.g. main_signals.py's AI news
    check) rather than computing one fresh via score_signal()."""
    return _tier(total)


def _confluence_points(strat_names: list[str], multipliers: dict[str, float]) -> float:
    """
    Each agreeing strategy contributes _CONFLUENCE_PER_METHOD points, scaled by its
    own live-performance multiplier (src/utils/strategy_performance.py) — a strategy
    that's actually been hitting target counts for more, one quietly losing counts
    for less. `multipliers` defaults every strategy to 1.0 (today's flat behavior)
    when a name isn't present, so callers that don't pass real multipliers get
    identical output to the unweighted version.
    """
    total = sum(_CONFLUENCE_PER_METHOD * multipliers.get(name, 1.0) for name in strat_names)
    return round(min(_CONFLUENCE_MAX, total), 2)


def _diversity_points(distinct_groups: int) -> float:
    return min(_DIVERSITY_MAX, distinct_groups * _DIVERSITY_PER_GROUP)


def _stacking_penalty(method_count: int) -> float:
    """Negative points when too many strategies stack onto one call at once.
    See _STACKING_PENALTY_THRESHOLD's comment — this is the one pattern from
    the 2026-08-15 audit that held up out-of-sample, so unlike every other
    component here it's allowed to actively subtract, not just saturate."""
    return -_STACKING_PENALTY if method_count >= _STACKING_PENALTY_THRESHOLD else 0.0


def _rr_points(rr: float) -> float:
    """
    2026-08-12: was a straight linear ramp up to max points at RR=3.0, i.e. the
    formula assumed wider reward:risk is strictly better. A score-vs-outcome
    breakdown on ~600 closed trades showed the opposite: win rate falls
    monotonically as RR widens (47.6% at RR~1.0 -> 4.5% at RR~3.0 -> 2.3% at
    RR~4.0), well below the breakeven win rate at every bucket past ~1.5 RR.
    A farther take-profit is mechanically less likely to be reached before the
    stop, and this system's setups don't have enough directional persistence
    to overcome that. Points now peak at _RR_SWEET_SPOT (empirically the least
    bad bucket) and decay back to 0 by _RR_CEIL_FOR_SCORE instead of climbing
    to it — so a 3.0+ RR setup gets no RR credit at all rather than the max.
    """
    if rr <= _RR_FLOOR_FOR_SCORE:
        return 0.0
    if rr <= _RR_SWEET_SPOT:
        frac = (rr - _RR_FLOOR_FOR_SCORE) / (_RR_SWEET_SPOT - _RR_FLOOR_FOR_SCORE)
    else:
        frac = 1.0 - (rr - _RR_SWEET_SPOT) / (_RR_CEIL_FOR_SCORE - _RR_SWEET_SPOT)
    return round(_clamp01(frac) * _RR_MAX, 2)


def _trend_points(h4_status: str) -> float:
    """h4_status: 'aligned' | 'opposed' | 'unavailable'."""
    return {
        "aligned": _TREND_ALIGNED,
        "unavailable": _TREND_NEUTRAL,
        "opposed": _TREND_OPPOSED,
    }.get(h4_status, _TREND_NEUTRAL)


def _session_points(session_quality: str) -> float:
    return _SESSION_POINTS.get(session_quality, 5.0)


def _regime_points(strat_names: list[str], regime: Optional[MarketRegime]) -> float:
    if regime is None or not strat_names:
        return round(_REGIME_MAX * _DEFAULT_AFFINITY, 2)
    affinities = [
        STRATEGY_REGIME_AFFINITY.get(name, {}).get(regime, _DEFAULT_AFFINITY)
        for name in strat_names
    ]
    avg = sum(affinities) / len(affinities)
    return round(avg * _REGIME_MAX, 2)


def _symbol_points(symbol: Optional[str], symbol_multipliers: dict[str, float]) -> float:
    """
    Score contribution from this symbol's own live win/loss record
    (src/utils/symbol_performance.py) — down-weight only, same shape as
    _confluence_points()'s per-strategy weighting. A symbol not yet in
    `symbol_multipliers` (no data, or under MIN_SAMPLE_SIZE) defaults to the
    neutral multiplier (1.0), which maps to the midpoint of the range below —
    identical behavior to omitting the component entirely for that symbol.
    """
    if symbol is None:
        return round(_SYMBOL_MAX * _DEFAULT_AFFINITY, 2)
    mult = symbol_multipliers.get(symbol, 1.0)
    frac = (mult - _SYMBOL_MULT_MIN) / (_SYMBOL_MULT_MAX - _SYMBOL_MULT_MIN)
    return round(_clamp01(frac) * _SYMBOL_MAX, 2)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_signal(
    strat_names: list[str],
    strategy_groups: dict[str, str],
    rr: float,
    h4_status: str,
    session_quality: str,
    regime: Optional[MarketRegime],
    strategy_multipliers: Optional[dict[str, float]] = None,
    symbol: Optional[str] = None,
    symbol_multipliers: Optional[dict[str, float]] = None,
) -> ScoreResult:
    """
    Compute a 0-100 conviction score for a candidate signal.

    Args:
        strat_names:     Names of strategies that agreed on this symbol+direction.
        strategy_groups: Mapping strategy name -> diversity group
                          (main_signals.STRATEGY_GROUPS).
        rr:               Reward:risk ratio of the best signal among the agreeing
                          strategies.
        h4_status:        'aligned' | 'opposed' | 'unavailable'.
        session_quality:  'optimal' | 'normal' | 'off-peak'.
        regime:           MarketRegime of the symbol (daily chart), or None if
                          undetermined.
        strategy_multipliers: Optional strategy name -> live-performance multiplier
                          (src/utils/strategy_performance.py). Any name not present
                          defaults to 1.0 (neutral) — omitting this entirely gives
                          identical output to the unweighted confluence score.
        symbol:           The symbol this signal is on, or None to score the
                          symbol component neutrally (e.g. in tests that don't care).
        symbol_multipliers: Optional symbol -> live-performance multiplier
                          (src/utils/symbol_performance.py). Same default-neutral
                          behavior as strategy_multipliers.

    Returns:
        ScoreResult with total score, per-component breakdown, and star tier.
    """
    distinct_groups = len({strategy_groups.get(n, "other") for n in strat_names})
    multipliers = strategy_multipliers or {}
    sym_multipliers = symbol_multipliers or {}

    breakdown = {
        "confluence": _confluence_points(strat_names, multipliers),
        "diversity": _diversity_points(distinct_groups),
        "rr": _rr_points(rr),
        "trend": _trend_points(h4_status),
        "session": _session_points(session_quality),
        "regime": _regime_points(strat_names, regime),
        "symbol": _symbol_points(symbol, sym_multipliers),
        "stacking_penalty": _stacking_penalty(len(strat_names)),
    }
    total = round(max(0.0, sum(breakdown.values())), 2)
    return ScoreResult(total=total, breakdown=breakdown, tier=_tier(total))
