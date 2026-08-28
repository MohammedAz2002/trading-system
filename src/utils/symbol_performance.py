"""
Live per-symbol performance tracking, computed from closed trades already
recorded in signals.db. Feeds a "symbol edge" score component (src/utils/scoring.py)
so signals on symbols that are actually winning count for more, and symbols quietly
losing count for less — the same down-weight-only philosophy as
src/utils/strategy_performance.py, just sliced by symbol instead of by strategy.

2026-08-05: added after a score-vs-outcome breakdown showed the 0-100 score had
*zero* symbol awareness despite symbol being one of the largest predictors in the
data (EURUSD 54% vs GOOGL 21% win rate, similar sample sizes) — bigger spread than
most of the components the score already tracks. Mirrors strategy_performance.py's
structure deliberately: same MIN_SAMPLE_SIZE gate, same multiplier bounds, same
down-weight-only guarantee, reusing a pattern already validated in production
rather than inventing a new one.
"""

from dataclasses import dataclass

from src.utils import signal_log
from src.utils.risk_manager import RiskManager

# Same evidence bar as strategy_performance.py — below this many closed trades a
# symbol's live results are too noisy to act on for a BOOST; a DOWNSIDE penalty
# from an obvious bad streak can still apply early (see the consecutive-loss check).
MIN_SAMPLE_SIZE = 15

MULTIPLIER_MIN = 0.3
MULTIPLIER_MAX = 1.5
_EXPECTANCY_SENSITIVITY = 1.2

_WARN_CONSECUTIVE_LOSSES = 5
_WARN_MAX_R_DRAWDOWN = 8.0


@dataclass
class SymbolPerformance:
    symbol: str
    trades: int
    win_rate: float
    expectancy_r: float
    multiplier: float        # 0.3-1.5x, applied to this symbol's score component
    should_warn: bool
    warn_reason: str


def _closed_trades_for(symbol: str) -> list[dict]:
    """Every closed (hit_tp/hit_sl) sent signal on this symbol, oldest first,
    as {"pnl": r_multiple, "outcome": "win"|"loss"} dicts."""
    rows = signal_log.get_recent(limit=5000)
    trades = []
    for r in rows:
        if r["status"] != "sent" or r["outcome"] not in ("hit_tp", "hit_sl"):
            continue
        if r["symbol"] != symbol:
            continue
        r_multiple = signal_log.r_multiple(r)
        trades.append({
            "pnl": r_multiple,
            "outcome": "win" if r_multiple > 0 else "loss",
            "ts_utc": r["ts_utc"],
        })
    trades.sort(key=lambda t: t["ts_utc"])
    return trades


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _max_r_drawdown(trades: list[dict]) -> float:
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        cum += t["pnl"]
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    return max_dd


def get_performance(symbol: str) -> SymbolPerformance:
    """Compute one symbol's live performance and its resulting score multiplier."""
    trades = _closed_trades_for(symbol)
    n = len(trades)

    if n == 0:
        return SymbolPerformance(
            symbol=symbol, trades=0, win_rate=0.0, expectancy_r=0.0,
            multiplier=1.0, should_warn=False, warn_reason="no closed trades yet",
        )

    metrics = RiskManager.calculate_metrics(trades)
    expectancy = sum(t["pnl"] for t in trades) / n
    consec_losses = metrics["consecutive_losses"]
    r_dd = _max_r_drawdown(trades)

    reasons = []
    if consec_losses >= _WARN_CONSECUTIVE_LOSSES:
        reasons.append(f"{consec_losses} consecutive losses")
    if r_dd >= _WARN_MAX_R_DRAWDOWN:
        reasons.append(f"drawdown of {r_dd:.1f}R from peak")
    should_warn = bool(reasons)

    if n < MIN_SAMPLE_SIZE:
        early_multiplier = 1.0
        note = f"only {n}/{MIN_SAMPLE_SIZE} closed trades — neutral weighting"
        if consec_losses >= _WARN_CONSECUTIVE_LOSSES:
            early_multiplier = round(
                _clamp(1.0 + expectancy * _EXPECTANCY_SENSITIVITY, MULTIPLIER_MIN, 1.0), 3
            )
            note = (
                f"{n}/{MIN_SAMPLE_SIZE} closed trades but {consec_losses} consecutive "
                f"losses — early down-weight only, no boost yet"
            )
        return SymbolPerformance(
            symbol=symbol, trades=n, win_rate=round(metrics["win_rate"], 4),
            expectancy_r=round(expectancy, 3), multiplier=early_multiplier,
            should_warn=should_warn,
            warn_reason=(" and ".join(reasons) if should_warn else note),
        )

    multiplier = round(
        _clamp(1.0 + expectancy * _EXPECTANCY_SENSITIVITY, MULTIPLIER_MIN, MULTIPLIER_MAX), 3
    )
    return SymbolPerformance(
        symbol=symbol, trades=n, win_rate=round(metrics["win_rate"], 4),
        expectancy_r=round(expectancy, 3), multiplier=multiplier,
        should_warn=should_warn, warn_reason=" and ".join(reasons),
    )


def get_all_performance(symbols: list[str]) -> dict[str, SymbolPerformance]:
    return {symbol: get_performance(symbol) for symbol in symbols}
