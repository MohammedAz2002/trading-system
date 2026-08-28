"""
Live per-(symbol, strategy)-pair performance, computed from closed trades
already recorded in signals.db. Backs a HARD gate in main_signals.py — unlike
strategy_performance.py and symbol_performance.py (which only ever down-weight
a score, never block), this one can refuse to send a signal outright.

2026-08-05: user wants meaningfully fewer, higher-conviction signals (~3-10/day
at 50%+ win rate, not the ~32/day at 38% the system was running). A backtest
over ~500 closed trades showed no single lever (score alone, symbol alone,
direction alone) gets there — but requiring at least one contributing strategy
to have an actually-proven edge on THIS symbol specifically does: pairs with
n>=15 closed trades and win_rate>=PAIR_EDGE_MIN_WIN_RATE historically ran ~11
trades/day at ~52% (vs ~32/day at 38% unfiltered). A "score>=80 as a fallback"
was tested and REJECTED — the 80-100 score band was independently found to be
the worst-performing band in the whole dataset (18-23%), so using it to bypass
the pair-edge requirement would have let the exact signals this gate exists to
stop back in.

2026-08-28: found `is_proven_edge` was gating on win_rate alone while this
class's own `expectancy_r` field (computed right here, already used for the
multiplier) sat unused for the pass/fail decision — the exact same class of
mistake as the 2026-08-12 RR-curve fix (win rate without regard to reward:risk
isn't edge). Confirmed live against signals.db: 12 (symbol, strategy) pairs
with n>=10 were clearing win_rate>=0.42 while running NEGATIVE expectancy
(e.g. MarketStructure/BTC: 50% win, -0.216R avg; VolumeBreakout/BTC: 50% win,
-0.253R avg) — meaning this gate was letting money-losing pairs straight
through as "proven." Switched the criterion to expectancy_r itself, which is
what "edge" actually means; PAIR_EDGE_MIN_WIN_RATE is kept only as a
documented historical reference for the grid-search context above, no longer
read by get_performance().

Deliberately does NOT block on "no data yet" or "proven bad" alone — only
"never proven good" blocks a send. A symbol/strategy combo under
MIN_SAMPLE_SIZE trades is simply not asked to gate anything (same neutral
default as the other two multiplier systems); it keeps quietly accumulating
trades any time it co-occurs with a strategy that IS proven, so it isn't
permanently locked out for lack of a chance to prove itself. This also means
symbols with zero proven pairs (GOOGL, INTC, SOL, XPTUSD at the time this was
written — all independently identified as the weakest symbols) end up
excluded from sending almost entirely, which is the intended effect, not a
side effect to work around.
"""

from dataclasses import dataclass

from src.utils import signal_log
from src.utils.risk_manager import RiskManager

# 2026-08-07: dropped 15 -> 10. The 2026-08-05 launch (n>=15, wr>=0.45)
# predicted ~11 signals/day from a retrospective scan, but the REAL walk-
# forward rate over the next ~26h was only ~4/day — most (symbol, strategy)
# cells never reach 15 trades at all (11 symbols x ~16 strategies = a lot of
# thinly-populated cells), so the gate was starving itself by requiring proof
# from combos that rarely get the chance to accumulate it. 10 is still a real
# evidence bar (matches strategy_performance's own floor before it was raised
# for boosts), just not one so strict it blocks most of the book by default.
MIN_SAMPLE_SIZE = 10

# 2026-08-07: 0.45 -> 0.42, back when this was a win_rate bar. Kept only as a
# documented historical reference for the grid-search context above — no
# longer read by get_performance() as of the 2026-08-28 expectancy fix below.
PAIR_EDGE_MIN_WIN_RATE = 0.42

# 2026-08-28: the real proven-edge bar. A pair needs to have actually made
# money on average, not just cleared 50% of trades — a strategy can hit 50%+
# win rate and still lose (bigger losers than winners), which is exactly what
# was slipping through under the old win_rate-only gate (see module
# docstring). 0.10R is a deliberately modest bar — "meaningfully positive,
# not just barely above zero" — not a re-derived optimum; revisit with a
# fresh grid search once enough trades have closed under this criterion to
# judge it on its own terms, same as PAIR_EDGE_MIN_WIN_RATE originally was.
PAIR_EDGE_MIN_EXPECTANCY = 0.10

MULTIPLIER_MIN = 0.3
MULTIPLIER_MAX = 1.5
_EXPECTANCY_SENSITIVITY = 1.2


@dataclass
class PairPerformance:
    symbol: str
    strategy: str
    trades: int
    win_rate: float
    expectancy_r: float
    multiplier: float
    is_proven_edge: bool   # trades>=MIN_SAMPLE_SIZE and expectancy_r>=PAIR_EDGE_MIN_EXPECTANCY


def _closed_trades_for(symbol: str, strategy: str) -> list[dict]:
    rows = signal_log.get_recent(limit=5000)
    trades = []
    for r in rows:
        if r["status"] != "sent" or r["outcome"] not in ("hit_tp", "hit_sl"):
            continue
        if r["symbol"] != symbol or strategy not in (r["methods"] or []):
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


def get_performance(symbol: str, strategy: str) -> PairPerformance:
    trades = _closed_trades_for(symbol, strategy)
    n = len(trades)

    if n == 0:
        return PairPerformance(
            symbol=symbol, strategy=strategy, trades=0, win_rate=0.0,
            expectancy_r=0.0, multiplier=1.0, is_proven_edge=False,
        )

    metrics = RiskManager.calculate_metrics(trades)
    expectancy = sum(t["pnl"] for t in trades) / n
    win_rate = round(metrics["win_rate"], 4)

    if n < MIN_SAMPLE_SIZE:
        return PairPerformance(
            symbol=symbol, strategy=strategy, trades=n, win_rate=win_rate,
            expectancy_r=round(expectancy, 3), multiplier=1.0, is_proven_edge=False,
        )

    multiplier = round(
        _clamp(1.0 + expectancy * _EXPECTANCY_SENSITIVITY, MULTIPLIER_MIN, MULTIPLIER_MAX), 3
    )
    return PairPerformance(
        symbol=symbol, strategy=strategy, trades=n, win_rate=win_rate,
        expectancy_r=round(expectancy, 3), multiplier=multiplier,
        is_proven_edge=expectancy >= PAIR_EDGE_MIN_EXPECTANCY,
    )


def get_all_performance(symbols: list[str], strategies: list[str]) -> dict[tuple[str, str], PairPerformance]:
    """Bulk version for a once-per-day refresh (main_signals.py) — same
    daily-cache pattern as strategy_performance / symbol_performance, since
    each get_performance() call re-scans signals.db and doing that per
    candidate signal every 15-min cycle would be wasteful."""
    return {
        (symbol, strategy): get_performance(symbol, strategy)
        for symbol in symbols for strategy in strategies
    }


def has_proven_edge(
    symbol: str, strategies: list[str], pair_perf: dict[tuple[str, str], PairPerformance]
) -> bool:
    """True if at least one of `strategies` has a proven edge on `symbol`,
    reading from the daily-refreshed `pair_perf` cache (see
    get_all_performance) rather than hitting the DB."""
    return any(pair_perf.get((symbol, s), _NEUTRAL).is_proven_edge for s in strategies)


_NEUTRAL = PairPerformance(
    symbol="", strategy="", trades=0, win_rate=0.0, expectancy_r=0.0,
    multiplier=1.0, is_proven_edge=False,
)
