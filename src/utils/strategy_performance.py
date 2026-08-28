"""
Live per-strategy performance tracking, computed from closed trades already
recorded in signals.db. Feeds an "edge multiplier" back into the scoring engine
(src/utils/scoring.py) so strategies that are actually winning count for more in
the confluence score, and strategies quietly losing count for less.

Down-weight only, by design — never fully disables a strategy automatically.
The warn check is surfaced for a human to act on (a one-time Telegram notice
from main_signals.py), not an automatic kill.

Reuses RiskManager.calculate_metrics() (src/utils/risk_manager.py) for win_rate
and consecutive_losses — but NOT its max_drawdown, which is computed as a
percentage of peak cumulative PnL and is meaningless at R-multiple scale: a
single -1R loss right after a small early peak registers as a "50%+ drawdown"
even in a healthy, profitable sequence, since that metric was built for larger
dollar-PnL series. The warn check here uses an absolute R-drawdown instead,
which is the correctly-scaled equivalent for R-multiple trade data.
"""

from dataclasses import dataclass

from src.utils import signal_log
from src.utils.risk_manager import RiskManager

# Below this many closed trades, a strategy's live results are too noisy to act
# on for a BOOST — stay neutral (1.0x) rather than overfitting to a handful of
# lucky outcomes. A DOWNSIDE penalty below this floor can still apply (see the
# early bad-streak check in get_performance()) — protecting capital from an
# obvious bad streak doesn't need the same evidence bar as awarding an edge.
MIN_SAMPLE_SIZE = 15

# 2026-07-30: raised from (0.5, 0.5) after 9 days / 405 closed live trades
# showed the old settings were too gentle to matter — persistently negative
# strategies (MeanReversion exp -0.26R, VWAPBounce -0.355R, SmartMoneyFlow
# -0.349R) were only cut to ~0.82-0.87x, nowhere near enough to move the
# confluence math when a signal needs just 2 strategies to agree. Overall book
# was -35.8R / -0.101R-per-trade and flat across the whole window (37.1% win
# rate in the first half vs 38.4% in the second) — the down-weighting wasn't
# doing its job.
MULTIPLIER_MIN = 0.3
MULTIPLIER_MAX = 1.5
_EXPECTANCY_SENSITIVITY = 1.2  # how many multiplier-points per 1R of expectancy

_WARN_CONSECUTIVE_LOSSES = 5
_WARN_MAX_R_DRAWDOWN = 8.0      # absolute R units down from the strategy's peak cumulative R


@dataclass
class StrategyPerformance:
    strategy: str
    trades: int
    win_rate: float          # 0-1
    expectancy_r: float      # average R multiple per trade
    multiplier: float        # 0.5-1.5x, applied to this strategy's confluence weight
    should_warn: bool
    warn_reason: str


def _closed_trades_for(strategy: str) -> list[dict]:
    """Every closed (hit_tp/hit_sl) sent signal this strategy contributed to,
    oldest first, as {"pnl": r_multiple, "outcome": "win"|"loss"} dicts —
    the shape RiskManager.calculate_metrics() expects."""
    rows = signal_log.get_recent(limit=5000)
    trades = []
    for r in rows:
        if r["status"] != "sent" or r["outcome"] not in ("hit_tp", "hit_sl"):
            continue
        if strategy not in (r["methods"] or []):
            continue
        # signal_log.r_multiple() accounts for any breakeven/trailing stop move
        # (src/utils/trade_management.py) — a managed exit reads as ~0 or
        # positive instead of a flat -1, same as a never-moved stop always did.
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
    """Largest peak-to-trough drop in cumulative R across the trade sequence,
    in absolute R units (not a percentage — correct at this scale)."""
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        cum += t["pnl"]
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    return max_dd


def get_performance(strategy: str) -> StrategyPerformance:
    """Compute one strategy's live performance and its resulting score multiplier."""
    trades = _closed_trades_for(strategy)
    n = len(trades)

    if n == 0:
        return StrategyPerformance(
            strategy=strategy, trades=0, win_rate=0.0, expectancy_r=0.0,
            multiplier=1.0, should_warn=False, warn_reason="no closed trades yet",
        )

    metrics = RiskManager.calculate_metrics(trades)
    expectancy = sum(t["pnl"] for t in trades) / n
    consec_losses = metrics["consecutive_losses"]
    r_dd = _max_r_drawdown(trades)

    # Consecutive-loss / drawdown warnings fire regardless of sample size — a
    # losing STREAK is worth flagging immediately (2026-07-21: found this was
    # wrongly gated behind MIN_SAMPLE_SIZE, so a strategy could rack up a bad
    # streak with zero warning until it happened to also cross 15 trades).
    # The multiplier below is the one thing that still waits for a real sample
    # before trusting the long-run expectancy number enough to act on it.
    reasons = []
    if consec_losses >= _WARN_CONSECUTIVE_LOSSES:
        reasons.append(f"{consec_losses} consecutive losses")
    if r_dd >= _WARN_MAX_R_DRAWDOWN:
        reasons.append(f"drawdown of {r_dd:.1f}R from peak")
    should_warn = bool(reasons)

    if n < MIN_SAMPLE_SIZE:
        # Below the sample floor we still won't award a BOOST off noisy early
        # results — but an obvious bad streak (e.g. TrendFollowing going 0-for-6)
        # shouldn't sit at full 1.0x weight just because it hasn't hit 15 trades
        # yet. consec_losses >= _WARN_CONSECUTIVE_LOSSES already implies enough
        # trades to trust the downside; clamp the top at 1.0 so a small hot
        # streak still can't buy an early boost the same way.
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
        return StrategyPerformance(
            strategy=strategy, trades=n, win_rate=round(metrics["win_rate"], 4),
            expectancy_r=round(expectancy, 3), multiplier=early_multiplier,
            should_warn=should_warn,
            warn_reason=(" and ".join(reasons) if should_warn else note),
        )

    multiplier = round(
        _clamp(1.0 + expectancy * _EXPECTANCY_SENSITIVITY, MULTIPLIER_MIN, MULTIPLIER_MAX), 3
    )
    return StrategyPerformance(
        strategy=strategy, trades=n, win_rate=round(metrics["win_rate"], 4),
        expectancy_r=round(expectancy, 3), multiplier=multiplier,
        should_warn=should_warn, warn_reason=" and ".join(reasons),
    )


def get_all_performance(strategy_names: list[str]) -> dict[str, StrategyPerformance]:
    return {name: get_performance(name) for name in strategy_names}
