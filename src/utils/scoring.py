"""
Signal scoring engine.

2026-08-28: stripped down to only the components with demonstrated predictive
value, per the 2026-08-15 audit already on record below. That audit checked
each component's correlation with realized R across 645 closed trades and
found confluence, diversity, RR shape, trend, session, and regime ALL within
noise of zero — some (trend, per the 2026-08-19 finding) were actively
backwards. Only two things replicated as real: the anti-stacking penalty
(method_count>=4 reliably worse, held up in both halves of a time-split) and
the live symbol-adaptive component (the only one with positive-sign
correlation, because it's the only one that re-derives from rolling real
results instead of a fixed prior belief).

Rather than deleting the other components' code outright, their weights are
zeroed (search MAX/POINTS constants below) — score_signal()'s signature and
breakdown-dict shape are unchanged so every caller, test, and dashboard field
keeps working, but they can no longer influence total, tier, or should_send.
This is a fundamentally smaller, more honest score: MAX_SCORE dropped from
~90 to 24 (see MAX_SCORE below), and it now measures two things — "is this a
symbol with a proven live edge" and "did too many strategies stack onto one
call" — not a simulated multi-factor confluence read. The real send/reject
decision has shifted correspondingly onto the hard gates in main_signals.py
and src/utils/pair_performance.py (see that module's 2026-08-28 fix: its
proven-edge gate was checking win_rate instead of expectancy_r, which is the
same class of mistake this file's old RR component made).

Freshness, session-open, cooldown, and crypto-sentiment-suppress remain hard
gates in main_signals.py (data integrity / spam control, not opinion) — R:R
still has hard floor/ceiling gates (MIN_RR_HARD_FLOOR, MAX_RR_SANITY_CEILING)
applied by the caller before scoring, unrelated to the (now zero-weighted)
RR score component below.
"""

from dataclasses import dataclass
from typing import Optional

from src.models.market_regime import MarketRegime
from src.utils.symbol_performance import MULTIPLIER_MAX as _SYMBOL_MULT_MAX
from src.utils.symbol_performance import MULTIPLIER_MIN as _SYMBOL_MULT_MIN

# ---------------------------------------------------------------------------
# Tunable knobs. History of MIN_SCORE_TO_SEND through 2026-08-15 (45->60->50->
# rebalanced to 45/~90) is preserved in git log for this file, not repeated
# here — it no longer applies now that MAX_SCORE is 24, not ~90.
#
# 2026-08-28: with only symbol (0-24) and stacking_penalty (0 or -18) left as
# real components, the score's job shrank from "rank conviction" to "block a
# proven-bad symbol or an overstacked call" — everything else about whether a
# signal is good enough to send now lives in main_signals.py's hard gates
# (freshness, RR floor/ceiling, counter-trend block, news veto) and, most
# importantly, src/utils/pair_performance.py's per-(symbol,strategy)
# proven-edge gate (fixed same day to require positive expectancy, not just
# win_rate — see that module). MIN_SCORE_TO_SEND=8.0 blocks a symbol whose
# live multiplier reads meaningfully below neutral (<~0.7x) and blocks any
# 4+-method stack outright (max post-penalty score is 6, always < 8) while
# leaving every non-stacked, non-proven-bad-symbol signal through to the real
# gates below. Tier cutoffs (54/72 -> 14/19) are the same 60%/80%-of-max split
# as before, just against the new max.
# ---------------------------------------------------------------------------
MIN_SCORE_TO_SEND = 8.0
NEAR_MISS_LOG_THRESHOLD = 4.0
MIN_RR_HARD_FLOOR = 1.0
# 2026-07-20: real closed-trade data showed a MeanReversion edge case (near-zero
# ATR relative to price) producing R:R as high as 165-770 — a degenerate, meaningless
# risk calc, not a genuinely great setup, and it lost (guaranteed near-instant
# stop-out from a stop sitting almost on entry). No legitimate ATR/band/swing-based
# stop should produce R:R this extreme, so treat it as a data-integrity failure and
# reject it rather than let "highest nominal R:R" selection trust it.
MAX_RR_SANITY_CEILING = 20.0

# --- Zeroed 2026-08-28 (see module docstring): flat/backwards correlation
# with realized outcome in the 2026-08-15/19 audits. Left at 0 rather than
# deleted so score_signal()'s signature and breakdown-dict shape stay stable
# for every caller — breakdown still reports these keys (as 0.0) for anyone
# inspecting it, they just no longer move total/tier/should_send.
_CONFLUENCE_PER_METHOD = 0.0
_CONFLUENCE_MAX = 0.0
_DIVERSITY_PER_GROUP = 0.0
_DIVERSITY_MAX = 0.0
_RR_MAX = 0.0
_RR_FLOOR_FOR_SCORE = 1.0
_RR_SWEET_SPOT = 1.5
_RR_CEIL_FOR_SCORE = 3.0
_TREND_ALIGNED = 0.0
_TREND_NEUTRAL = 0.0
_TREND_OPPOSED = 0.0
_SESSION_POINTS = {"optimal": 0.0, "normal": 0.0, "off-peak": 0.0}
_REGIME_MAX = 0.0
_DEFAULT_AFFINITY = 0.5

# --- The two components that survived the audit ---
# 2026-08-05: new component (src/utils/symbol_performance.py) — down-weight-
# only, MIN_SAMPLE_SIZE-gated multiplier keyed by symbol's own live record.
# 2026-08-15: raised 10 -> 24 as the only component with positive-sign
# correlation with realized R (+0.08, n=63) in that audit. 2026-08-28: now
# the only real driver of total/tier besides the stacking penalty below.
_SYMBOL_MAX = 24.0

# 2026-08-15: method_count>=5 (many strategies stacking on one call) was the
# one pattern that replicated in both halves of a time-split audit — reliably
# worse than 1-4 methods in both halves, not just noise in one slice.
# 2026-08-19: lowered 5 -> 4 on a fuller 671-trade breakdown by method_count —
# 4-method trades (n=120, -0.083R avg) are nearly as bad as 5+ (n=32,
# -0.275R avg), both clearly worse than 1-2 methods (n=514, -0.015 to
# -0.054R avg).
_STACKING_PENALTY_THRESHOLD = 4
_STACKING_PENALTY = 18.0

# Max total achievable = _SYMBOL_MAX (every other component zeroed, stacking
# penalty only ever subtracts). Used for tier cutoffs below and by callers
# that want to display "score X/MAX" instead of a hardcoded "/100" that no
# longer matches reality.
MAX_SCORE = _SYMBOL_MAX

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
    # 2026-08-28: cutoffs rescaled to the same 60%/80%-of-max split as before,
    # against the new MAX_SCORE=24 (was ~90) — see module docstring.
    if total >= 19:
        return "⭐⭐⭐"
    if total >= 14:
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
    # Default 0.0 (not 5.0): the session component is zeroed (see module
    # docstring), so an unrecognised quality label must not silently inject
    # phantom points that break the MAX_SCORE==_SYMBOL_MAX invariant.
    return _SESSION_POINTS.get(session_quality, 0.0)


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
