"""
Backtest / replay engine — the evaluation foundation the Optimizer agent is
built on.

Why it exists
-------------
Before this module, every tuning decision in the project (which symbols to drop,
which parameters to use, what the score bar should be) was made from a few
hundred *live* trades whose outcomes were themselves reconstructed from candles.
That is a tiny, noisy, biased sample, and there was no way to ask "what would
this change have done?" without shipping it live and waiting days. This engine
replays real historical 1h bars through the EXACT live strategies, gates, and
scoring (via src.main_signals.build_strategies / STRATEGY_GROUPS), so a change
can be measured on months of history in seconds.

Faithfulness and its limits (read before trusting a number)
-----------------------------------------------------------
Reused verbatim from the live system, so results track live behaviour:
  * the real strategy objects (including the parameter-variant instances and the
    per-(strategy, symbol) SUPPORTED_SYMBOLS restrictions build_strategies sets),
  * the counter-trend-mean-reversion daily block,
  * each strategy's own 4H-EMA MTF filter (validate_mtf),
  * the R:R hard floor / sanity ceiling,
  * score_signal() and the send-score bar,
  * the per-direction "only the stronger direction may fire" rule,
  * the per symbol:direction cooldown,
  * the same bar-by-bar outcome resolution as live (signal_log._bar_hit),
    including the conservative same-bar straddle rule.

Deliberately NOT modelled (all require live external calls or future knowledge):
  * the Gemini news-blackout gate, crypto-sentiment suppression, and the
    per-candidate AI news veto — a backtest cannot call them for a past bar, and
    they fail open live anyway, so omitting them is conservative (slightly MORE
    permissive than live),
  * the live per-(symbol, strategy) proven-edge gate — that is a *learning* gate
    that needs prior closed trades; the whole point of a backtest is to GENERATE
    the universe of technically-valid signals + outcomes so edge can be measured
    afterwards (see src.agents.tracker), not to pre-filter by it,
  * post-open trade management (breakeven / trailing / time-tighten) — v1 books a
    winner at +rr and a loser at -1.0R on the original stop. Trailing both shrinks
    winners and rescues some losers live, so absolute R here is an UPPER bound on
    winners and a slightly pessimistic read on losers; it is consistent across
    variants, which is what matters for RELATIVE comparison.

No lookahead: at each bar i a strategy only ever sees df.iloc[:i+1]; the daily
trend and 4H EMAs are taken from the last *completed* higher-timeframe bar at or
before bar i's timestamp; outcomes are resolved only from bars strictly after
entry.

Run:
    python -m src.backtest.engine                 # all live symbols, full history
    python -m src.backtest.engine BTC ETH         # specific symbols
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import time as dtime, timedelta
from typing import Optional

import pandas as pd

from src.data import yahoo_data
from src.indicators.technical import apply_all_indicators, calculate_ema
from src.utils import signal_log
from src.utils.logger import get_logger
from src.utils.scoring import (
    score_signal,
    MIN_SCORE_TO_SEND,
    MIN_RR_HARD_FLOOR,
    MAX_RR_SANITY_CEILING,
)
import src.main_signals as ms

logger = get_logger("backtest")

# A trailing window is passed to each strategy instead of the full growing slice:
# indicators are local (max lookback is EMA-200), so a fixed window keeps the
# replay O(bars) instead of O(bars^2) while still giving EMA-200 a valid last
# value. 400 comfortably warms up a 200-period EMA.
_TRAIL_WINDOW = 400
_WARMUP_BARS = 210          # don't evaluate until EMA-200 etc. can be non-NaN
_EXPIRE_SECONDS = signal_log._EXPIRE_SECONDS   # same 96h auto-expire as live

_ET = ms._ET


@dataclass
class BacktestTrade:
    symbol: str
    direction: str
    entry_ts: float               # unix seconds (bar close time)
    methods: list                 # every strategy that agreed (for edge analysis)
    best_strategy: str            # the one whose entry/stop/target was used
    entry: float
    stop: float
    target: float
    rr: float
    score: float
    tier: str
    daily_trend: str
    outcome: str                  # 'hit_tp' | 'hit_sl' | 'expired' | 'open'
    r_multiple: float
    exit_ts: Optional[float] = None

    @property
    def closed(self) -> bool:
        return self.outcome in ("hit_tp", "hit_sl", "expired")


@dataclass
class BacktestResult:
    trades: list[BacktestTrade] = field(default_factory=list)
    bars_evaluated: int = 0
    symbols: list[str] = field(default_factory=list)
    start_ts: Optional[float] = None
    end_ts: Optional[float] = None
    note: str = ""

    # ---- convenience roll-ups (closed trades only) ----
    def closed_trades(self) -> list[BacktestTrade]:
        return [t for t in self.trades if t.closed]

    def summary(self) -> dict:
        closed = self.closed_trades()
        n = len(closed)
        if n == 0:
            return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "total_r": 0.0}
        wins = [t for t in closed if t.r_multiple > 0]
        total_r = sum(t.r_multiple for t in closed)
        return {
            "trades": n,
            "win_rate": round(len(wins) / n, 4),
            "expectancy_r": round(total_r / n, 4),
            "total_r": round(total_r, 2),
            "sent_signals": len(self.trades),
        }


# ---------------------------------------------------------------------------
# Higher-timeframe context, aligned to the 1h index with no lookahead
# ---------------------------------------------------------------------------

def _aligned_daily_trend(df1h: pd.DataFrame, df_daily: Optional[pd.DataFrame]) -> pd.Series:
    """Series over df1h.index giving the daily trend ('uptrend'|'downtrend'|
    'ranging'|'unknown') from the last COMPLETED daily bar strictly before each
    1h bar's day — the same EMA-50/200 >0.5% rule as ms._daily_trend, but
    vectorised and shifted one day back so an in-progress day never leaks."""
    if df_daily is None or df_daily.empty or len(df_daily) < 5:
        return pd.Series("unknown", index=df1h.index)
    d = calculate_ema(df_daily, 50)
    d = calculate_ema(d, 200)
    diff_pct = (d["ema_50"] - d["ema_200"]) / d["ema_200"] * 100
    label = pd.Series("ranging", index=d.index)
    label[diff_pct > 0.5] = "uptrend"
    label[diff_pct < -0.5] = "downtrend"
    label[d["ema_50"].isna() | d["ema_200"].isna()] = "unknown"

    # Each daily label becomes valid only AFTER that day closes.
    valid_from = _to_utc_index(label.index) + timedelta(days=1)
    lookup = pd.DataFrame({"valid_from": valid_from, "label": label.values}).sort_values("valid_from")
    ts = _to_utc_index(df1h.index)
    target = pd.DataFrame({"ts": ts}).sort_values("ts")
    merged = pd.merge_asof(target, lookup, left_on="ts", right_on="valid_from", direction="backward")
    out = pd.Series(merged["label"].values, index=pd.DatetimeIndex(merged["ts"]))
    aligned = out.reindex(ts)
    aligned.index = df1h.index
    return aligned.fillna("unknown")


def _aligned_h4_emas(df1h: pd.DataFrame) -> pd.DataFrame:
    """DataFrame over df1h.index with columns ema_50 / ema_200 from the last
    COMPLETED 4H bar at or before each 1h bar (4H bar end <= bar time), for
    faithful validate_mtf() behaviour without resampling inside the bar loop."""
    idx = _to_utc_index(df1h.index)
    df = df1h.copy()
    df.index = idx
    df4 = df.resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna(subset=["close"])
    if len(df4) < 2:
        return pd.DataFrame({"ema_50": float("nan"), "ema_200": float("nan")}, index=df1h.index)
    df4 = calculate_ema(df4, 50)
    df4 = calculate_ema(df4, 200)
    bar_end = df4.index + timedelta(hours=4)      # a 4H bar is complete only at its end
    lookup = pd.DataFrame({
        "bar_end": bar_end, "ema_50": df4["ema_50"].values, "ema_200": df4["ema_200"].values,
    }).sort_values("bar_end")
    target = pd.DataFrame({"ts": idx}).sort_values("ts")
    merged = pd.merge_asof(target, lookup, left_on="ts", right_on="bar_end", direction="backward")
    out = pd.DataFrame(
        {"ema_50": merged["ema_50"].values, "ema_200": merged["ema_200"].values},
        index=pd.DatetimeIndex(merged["ts"]),
    )
    out = out.reindex(idx)
    out.index = df1h.index
    return out


def _to_utc_index(idx: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


# ---------------------------------------------------------------------------
# Session gate, parametrised by bar timestamp (live uses datetime.now)
# ---------------------------------------------------------------------------

def _session_ok(symbol: str, ts: pd.Timestamp) -> bool:
    """Would the live session gate have allowed a signal on `symbol` at UTC `ts`?
    Mirrors ms._is_market_open (US equities) + TradingFilters.check_trading_session
    (forex/metals 24/5, crypto 24/7), but off the bar time instead of wall clock."""
    if symbol in ms.US_EQUITIES:
        et = ts.tz_convert(_ET)
        if et.weekday() >= 5:
            return False
        return dtime(9, 30) <= et.time() <= dtime(16, 0)
    if symbol in ms.CRYPTO_SYMBOLS:
        return True
    # forex / metals: 24/5 — closed Saturday, and Sunday before 17:00 ET
    et = ts.tz_convert(_ET)
    wd = et.weekday()
    if wd == 5:
        return False
    if wd == 6 and et.time() < dtime(17, 0):
        return False
    return True


# ---------------------------------------------------------------------------
# Outcome simulation (same primitive as live, timestamp-based expiry)
# ---------------------------------------------------------------------------

def _simulate_outcome(
    direction: str, entry: float, stop: float, target: float,
    entry_ts: float, fwd: pd.DataFrame,
) -> tuple[str, Optional[float], float]:
    """Resolve a trade from the bars strictly after entry. Returns
    (outcome, exit_ts, r_multiple). Same first-touch, conservative-same-bar rule
    as signal_log.resolve_outcome, but expiry is judged by bar timestamp (not
    wall-clock) so it works on historical data."""
    row = {"direction": direction, "take_profit": target, "stop_loss": stop}
    risk = abs(entry - stop)
    rr = abs(target - entry) / risk if risk > 0 else 0.0
    for ts, hi, lo in zip(fwd.index, fwd["high"].values, fwd["low"].values):
        hit = signal_log._bar_hit(row, float(hi), float(lo))
        if hit == "hit_tp":
            return "hit_tp", ts.timestamp(), round(rr, 3)
        if hit == "hit_sl":
            return "hit_sl", ts.timestamp(), -1.0
        if ts.timestamp() - entry_ts > _EXPIRE_SECONDS:
            close = float(fwd.loc[ts, "close"])
            realized = (close - entry) if direction == "long" else (entry - close)
            return "expired", ts.timestamp(), round(realized / risk, 3) if risk > 0 else 0.0
    return "open", None, 0.0


# ---------------------------------------------------------------------------
# Per-symbol replay
# ---------------------------------------------------------------------------

def run_symbol(
    symbol: str,
    strategies: list,
    score_bar: float = MIN_SCORE_TO_SEND,
    cooldown_seconds: int = ms.COOLDOWN_SECONDS,
    symbol_multipliers: Optional[dict[str, float]] = None,
    strategy_multipliers: Optional[dict[str, float]] = None,
    history_bars: int = 2000,
) -> list[BacktestTrade]:
    """Replay one symbol over all available Yahoo 1h history. See module docstring
    for exactly which live gates are / are not reproduced.

    history_bars defaults to 2000 (not the 500 live entry logic tails) so the 4H
    resample has enough bars to warm a 200-period EMA — otherwise the strategies'
    own validate_mtf() 4H filter silently no-ops and the replay over-signals
    relative to live. Yahoo caps 1h history at ~90d (~1500 bars) anyway, so this
    just asks for all of it."""
    df = yahoo_data.fetch_1h(symbol, bars=history_bars)
    if df.empty or len(df) < _WARMUP_BARS + 5:
        logger.info(f"{symbol}: insufficient history ({len(df)} bars) — skipped")
        return []
    df = apply_all_indicators(df)
    df.index = _to_utc_index(df.index)

    has_vol = yahoo_data.has_volume(df)
    daily_trend = _aligned_daily_trend(df, yahoo_data.fetch_daily(symbol))
    h4 = _aligned_h4_emas(df)

    sym_mult = symbol_multipliers or {}
    strat_mult = strategy_multipliers or {}

    trades: list[BacktestTrade] = []
    last_sent: dict[str, float] = {}
    n = len(df)

    for i in range(_WARMUP_BARS, n - 1):      # need >=1 forward bar to resolve
        ts = df.index[i]
        if not _session_ok(symbol, ts):
            continue
        entry_ts = ts.timestamp()
        dtrend = daily_trend.iloc[i]
        window = df.iloc[max(0, i - _TRAIL_WINDOW + 1): i + 1]

        # Minimal 1-row 4H frame carrying the aligned EMAs — all validate_mtf reads.
        e50, e200 = h4["ema_50"].iloc[i], h4["ema_200"].iloc[i]
        df4 = pd.DataFrame({
            "open": [window["close"].iloc[-1]], "high": [window["close"].iloc[-1]],
            "low": [window["close"].iloc[-1]], "close": [window["close"].iloc[-1]],
            "volume": [0.0], "ema_50": [e50], "ema_200": [e200],
        })
        df4_arg = df4 if pd.notna(e50) and pd.notna(e200) else None

        raw: dict[str, list] = {"long": [], "short": []}
        for strat in strategies:
            if symbol not in strat.SUPPORTED_SYMBOLS:
                continue
            if strat.name in ms.VOLUME_STRATEGIES and not has_vol:
                continue
            try:
                sig = strat.check_entry_signal(window, "1h", df4_arg)
            except Exception:
                continue
            if sig.signal and sig.direction in ("long", "short"):
                if ms._is_counter_trend_mean_reversion(strat.name, sig.direction, dtrend):
                    continue
                raw[sig.direction].append((strat, sig))

        # Score each viable direction; only the stronger one may "fire".
        candidates = []
        for direction, entries in raw.items():
            if not entries:
                continue
            strat_names = [s.name for s, _ in entries]
            best_strat, best_sig = max(
                entries, key=lambda it: strat_mult.get(it[0].name, 1.0)
            )
            best_rr = ms._rr(best_sig.entry_price, best_sig.stop_loss, best_sig.take_profit)
            if best_rr < MIN_RR_HARD_FLOOR or best_rr > MAX_RR_SANITY_CEILING:
                continue
            h4_status = "aligned" if df4_arg is not None and (
                (direction == "long" and e50 > e200) or (direction == "short" and e50 < e200)
            ) else ("opposed" if df4_arg is not None else "unavailable")
            result = score_signal(
                strat_names, ms.STRATEGY_GROUPS, best_rr, h4_status, "normal", None,
                strategy_multipliers=strat_mult, symbol=symbol, symbol_multipliers=sym_mult,
            )
            candidates.append((direction, strat_names, best_strat, best_sig, best_rr, result))

        if not candidates:
            continue
        candidates.sort(key=lambda c: c[5].total, reverse=True)
        direction, strat_names, best_strat, best_sig, best_rr, result = candidates[0]

        if result.total < score_bar:
            continue
        key = f"{symbol}:{direction}"
        if entry_ts - last_sent.get(key, 0.0) < cooldown_seconds:
            continue
        last_sent[key] = entry_ts

        fwd = df.iloc[i + 1:]
        outcome, exit_ts, r = _simulate_outcome(
            direction, best_sig.entry_price, best_sig.stop_loss,
            best_sig.take_profit, entry_ts, fwd,
        )
        trades.append(BacktestTrade(
            symbol=symbol, direction=direction, entry_ts=entry_ts,
            methods=strat_names, best_strategy=best_strat.name,
            entry=best_sig.entry_price, stop=best_sig.stop_loss,
            target=best_sig.take_profit, rr=round(best_rr, 3),
            score=result.total, tier=result.tier, daily_trend=dtrend,
            outcome=outcome, r_multiple=r, exit_ts=exit_ts,
        ))

    logger.info(
        f"{symbol}: replayed {n - _WARMUP_BARS} bars -> {len(trades)} signals "
        f"({sum(1 for t in trades if t.closed)} closed)"
    )
    return trades


def run(
    symbols: Optional[list[str]] = None,
    score_bar: float = MIN_SCORE_TO_SEND,
    cooldown_seconds: int = ms.COOLDOWN_SECONDS,
    symbol_multipliers: Optional[dict[str, float]] = None,
    strategy_multipliers: Optional[dict[str, float]] = None,
) -> BacktestResult:
    """Replay every requested symbol (default: the live SYMBOLS list)."""
    symbols = symbols or list(ms.SYMBOLS)
    strategies = ms.build_strategies()
    result = BacktestResult(symbols=symbols, note="v1: news/AI/pair-edge gates and trade management not modelled")
    for symbol in symbols:
        try:
            result.trades.extend(run_symbol(
                symbol, strategies, score_bar, cooldown_seconds,
                symbol_multipliers, strategy_multipliers,
            ))
        except Exception as exc:
            logger.error(f"{symbol}: backtest failed: {exc}", exc_info=True)
    if result.trades:
        ents = [t.entry_ts for t in result.trades]
        result.start_ts, result.end_ts = min(ents), max(ents)
    return result


if __name__ == "__main__":
    # Quiet the per-signal strategy INFO spam for the CLI view (the full detail
    # still goes to the file sink). Programmatic callers are unaffected.
    from loguru import logger as _loguru
    _loguru.remove()
    _loguru.add(sys.stderr, level="WARNING")

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    res = run(symbols=args or None)
    print(f"\nBacktest — {', '.join(res.symbols)}")
    print(f"note: {res.note}\n")
    overall = res.summary()
    print(f"OVERALL: {overall}\n")
    # Per-symbol breakdown
    by_symbol: dict[str, list] = {}
    for t in res.closed_trades():
        by_symbol.setdefault(t.symbol, []).append(t)
    for sym, ts in sorted(by_symbol.items()):
        n = len(ts)
        wr = sum(1 for t in ts if t.r_multiple > 0) / n
        exp = sum(t.r_multiple for t in ts) / n
        print(f"  {sym:8s} n={n:4d}  win={wr:5.1%}  exp={exp:+.3f}R  total={sum(t.r_multiple for t in ts):+.1f}R")
