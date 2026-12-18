"""
Shared analytics core for the agents — pure functions, no I/O, no network.

Everything here operates on a list of normalised "closed trade" dicts so the
exact same edge / calibration / drift maths runs over both live trades
(signals.db, via from_live_rows) and simulated trades (the backtest engine, via
from_backtest). Keeping it pure and source-agnostic is what lets the Tracker
(live) and the Optimizer (backtest) report apples-to-apples numbers and be
unit-tested without a database or Yahoo.

Normalised trade schema (every function here expects this shape):
    {
      "symbol": str, "direction": "long"|"short", "methods": list[str],
      "r_multiple": float, "outcome": "hit_tp"|"hit_sl"|"expired",
      "score": float, "tier": str, "ts": float (unix secs),
      "daily_trend": str,
    }
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

_CLOSED = ("hit_tp", "hit_sl", "expired")


# ---------------------------------------------------------------------------
# Adapters: raw source -> normalised closed-trade dicts
# ---------------------------------------------------------------------------

def from_live_rows(rows: Iterable[dict]) -> list[dict]:
    """Normalise signal_log rows (sent + closed only) into the analytics schema.
    Imported lazily so this module stays import-light for pure-function callers."""
    from src.utils import signal_log
    out: list[dict] = []
    for r in rows:
        if r.get("status") != "sent" or r.get("outcome") not in _CLOSED:
            continue
        out.append({
            "symbol": r["symbol"],
            "direction": r["direction"],
            "methods": [m for m in (r.get("methods") or []) if m != "Mix"],
            "r_multiple": signal_log.r_multiple(r),
            "outcome": r["outcome"],
            "score": float(r.get("score") or 0.0),
            "tier": r.get("tier") or "",
            "ts": float(r.get("ts_utc") or 0.0),
            "daily_trend": r.get("daily_trend") or "unknown",
        })
    return out


def from_backtest(trades: Iterable) -> list[dict]:
    """Normalise backtest BacktestTrade objects (closed only) into the schema."""
    out: list[dict] = []
    for t in trades:
        if t.outcome not in _CLOSED:
            continue
        out.append({
            "symbol": t.symbol,
            "direction": t.direction,
            "methods": list(t.methods),
            "r_multiple": t.r_multiple,
            "outcome": t.outcome,
            "score": t.score,
            "tier": t.tier,
            "ts": t.entry_ts,
            "daily_trend": t.daily_trend,
        })
    return out


# ---------------------------------------------------------------------------
# Core aggregation
# ---------------------------------------------------------------------------

def aggregate(trades: list[dict]) -> dict:
    """Headline metrics for a set of closed trades."""
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "total_r": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
                "max_r_drawdown": 0.0}
    rs = [t["r_multiple"] for t in trades]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r < 0]
    total = sum(rs)
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "trades": n,
        "win_rate": round(len(wins) / n, 4),
        "expectancy_r": round(total / n, 4),
        "total_r": round(total, 3),
        "avg_win": round(gross_win / len(wins), 4) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 4) if losses else 0.0,
        "profit_factor": round(gross_win / gross_loss, 4) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
        "max_r_drawdown": round(_max_r_drawdown(sorted(trades, key=lambda t: t["ts"])), 3),
    }


def _max_r_drawdown(trades_time_sorted: list[dict]) -> float:
    cum = peak = max_dd = 0.0
    for t in trades_time_sorted:
        cum += t["r_multiple"]
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    return max_dd


def group_edge(
    trades: list[dict], key_fn: Callable[[dict], object], min_n: int = 1,
) -> dict:
    """Aggregate by an arbitrary key (symbol, direction, (symbol,strategy), ...).
    Returns {key: aggregate(...)} for every key with >= min_n trades, each dict
    carrying an added 'key' field for convenient sorting/serialising."""
    buckets: dict[object, list[dict]] = {}
    for t in trades:
        buckets.setdefault(key_fn(t), []).append(t)
    out = {}
    for k, ts in buckets.items():
        if len(ts) >= min_n:
            agg = aggregate(ts)
            agg["key"] = k
            out[k] = agg
    return out


def per_strategy_edge(trades: list[dict], min_n: int = 1) -> dict:
    """Edge per strategy, counting a trade toward EVERY method that contributed
    to it (mirrors how strategy_performance / pair_performance attribute credit),
    not just the one whose levels were used."""
    buckets: dict[str, list[dict]] = {}
    for t in trades:
        for m in t["methods"]:
            buckets.setdefault(m, []).append(t)
    out = {}
    for strat, ts in buckets.items():
        if len(ts) >= min_n:
            agg = aggregate(ts)
            agg["key"] = strat
            out[strat] = agg
    return out


def per_pair_edge(trades: list[dict], min_n: int = 1) -> dict:
    """Edge per (symbol, strategy) — the unit the live proven-edge gate uses."""
    buckets: dict[tuple, list[dict]] = {}
    for t in trades:
        for m in t["methods"]:
            buckets.setdefault((t["symbol"], m), []).append(t)
    out = {}
    for pair, ts in buckets.items():
        if len(ts) >= min_n:
            agg = aggregate(ts)
            agg["key"] = pair
            out[pair] = agg
    return out


# ---------------------------------------------------------------------------
# Calibration — does a higher score / tier actually predict higher R?
# ---------------------------------------------------------------------------

def calibration(trades: list[dict]) -> dict:
    """Expectancy by tier and by score bucket. If the score is informative, these
    should rise monotonically; if flat (as the 2026-08 audits found for the old
    score), that is itself the finding and the Reporter surfaces it."""
    by_tier = group_edge(trades, lambda t: t["tier"])
    def bucket(t):
        s = t["score"]
        lo = int(s // 5) * 5
        return f"{lo}-{lo + 5}"
    by_score = group_edge(trades, bucket)
    return {
        "by_tier": {str(k): v for k, v in by_tier.items()},
        "by_score_bucket": {str(k): v for k, v in by_score.items()},
    }


# ---------------------------------------------------------------------------
# Equity curve and drift
# ---------------------------------------------------------------------------

def equity_curve(trades: list[dict]) -> list[dict]:
    """Cumulative R over time, one point per closed trade (time-sorted)."""
    pts = []
    cum = 0.0
    for t in sorted(trades, key=lambda t: t["ts"]):
        cum += t["r_multiple"]
        pts.append({"ts": t["ts"], "cum_r": round(cum, 3), "symbol": t["symbol"]})
    return pts


def drift(trades: list[dict], min_half: int = 10) -> dict:
    """Compare the older half of the trade history to the newer half to flag a
    degrading (or improving) edge. Returns neutral when either half is too small
    to read."""
    ts_sorted = sorted(trades, key=lambda t: t["ts"])
    mid = len(ts_sorted) // 2
    older, newer = ts_sorted[:mid], ts_sorted[mid:]
    if len(older) < min_half or len(newer) < min_half:
        return {"status": "insufficient_data", "older": aggregate(older), "newer": aggregate(newer)}
    eo = aggregate(older)["expectancy_r"]
    en = aggregate(newer)["expectancy_r"]
    delta = round(en - eo, 4)
    if delta <= -0.10:
        status = "degrading"
    elif delta >= 0.10:
        status = "improving"
    else:
        status = "stable"
    return {"status": status, "delta_expectancy_r": delta,
            "older_expectancy_r": eo, "newer_expectancy_r": en,
            "older": aggregate(older), "newer": aggregate(newer)}


# ---------------------------------------------------------------------------
# One-call snapshot used by Tracker / Reporter / Optimizer
# ---------------------------------------------------------------------------

def full_snapshot(trades: list[dict], min_pair_n: int = 5) -> dict:
    """Everything the Reporter needs in one serialisable dict."""
    return {
        "overall": aggregate(trades),
        "by_symbol": _sorted_edge(group_edge(trades, lambda t: t["symbol"])),
        "by_direction": _sorted_edge(group_edge(trades, lambda t: t["direction"])),
        "by_strategy": _sorted_edge(per_strategy_edge(trades)),
        "by_pair": _sorted_edge(per_pair_edge(trades, min_n=min_pair_n), keyfmt=lambda k: f"{k[0]}:{k[1]}"),
        "by_daily_trend": _sorted_edge(group_edge(trades, lambda t: t["daily_trend"])),
        "calibration": calibration(trades),
        "drift": drift(trades),
    }


def _sorted_edge(edge: dict, keyfmt: Optional[Callable] = None) -> list[dict]:
    """Turn a {key: agg} edge dict into a list sorted worst-expectancy first
    (so the Reporter leads with what needs attention), keys stringified."""
    rows = []
    for k, agg in edge.items():
        a = dict(agg)
        a["key"] = keyfmt(k) if keyfmt else str(k)
        rows.append(a)
    rows.sort(key=lambda a: a["expectancy_r"])
    return rows
