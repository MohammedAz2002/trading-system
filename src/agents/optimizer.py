"""
Optimizer agent — the "improve" layer, in RECOMMEND-ONLY mode.

It replays months of history through the real engine (src.backtest), measures
edge with the same analytics core the Tracker uses, compares what it finds to the
CURRENT live configuration, and writes a ranked set of evidence-backed
recommendations. It never edits config, never disables a strategy, never changes
a live trade — by explicit design (the user chose "recommend, I approve"). The
output is a file the dashboard renders and, optionally, a Telegram message; a
human applies anything they agree with.

Why recommend-only is the right default here: every past tuning decision in this
project that was applied straight from a small sample (the per-pair symbol cuts,
the score-bar swings) later had to be partly reverted. A proposal the owner reads
and approves keeps that judgement where it belongs while still doing all the
analytical heavy lifting automatically.

Separation of concerns: the expensive backtest runs ONCE per invocation to
produce the trade universe; every recommendation below is then a cheap analytical
pass over that one trade list (filtering by symbol, score, pair, direction), so a
full tuning review is one replay, not one per question.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.agents import analytics
from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("optimizer")

RECOMMENDATIONS_FILE = data_path("optimizer_recommendations.json")

# Evidence bars for a recommendation to fire. Deliberately higher n than the live
# gates use, because a backtest produces far more trades and a config change
# deserves a sturdier sample than a per-cycle gate decision.
_SYMBOL_MIN_N = 40
_SYMBOL_DROP_EXPECTANCY = -0.05
_SYMBOL_STAR_EXPECTANCY = 0.10
_PAIR_MIN_N = 20
_PAIR_RESTRICT_EXPECTANCY = -0.15
_DIRECTION_MIN_N = 25
_DIRECTION_FLAG_EXPECTANCY = -0.15
_SCORE_BAR_CANDIDATES = (8.0, 10.0, 12.0, 14.0, 16.0, 19.0)


def _rec(kind, severity, title, evidence, action, data=None) -> dict:
    return {"kind": kind, "severity": severity, "title": title,
            "evidence": evidence, "action": action, "data": data or {}}


def analyze(trades: list[dict], current_symbols: list[str]) -> list[dict]:
    """Produce ranked recommendations from normalised backtest trades. Pure —
    no I/O — so it is fully unit-testable with synthetic trades."""
    recs: list[dict] = []
    current = set(current_symbols)

    # ---- 1. Per-symbol keep / drop / promote ----
    by_symbol = analytics.group_edge(trades, lambda t: t["symbol"], min_n=1)
    for sym, agg in by_symbol.items():
        n, exp = agg["trades"], agg["expectancy_r"]
        if n < _SYMBOL_MIN_N:
            continue
        ev = f"{sym}: {exp:+.3f}R expectancy over {n} simulated trades (win {agg['win_rate']:.0%}, total {agg['total_r']:+.1f}R)."
        if sym in current and exp <= _SYMBOL_DROP_EXPECTANCY:
            recs.append(_rec("symbol_drop", "high" if exp <= -0.15 else "medium",
                             f"Consider dropping {sym}", ev,
                             f"Remove {sym} from SYMBOLS in src/main_signals.py (negative edge).",
                             {"symbol": sym, **agg}))
        elif sym not in current and exp >= _SYMBOL_STAR_EXPECTANCY:
            recs.append(_rec("symbol_add", "medium",
                             f"Consider adding {sym}", ev,
                             f"Add {sym} to SYMBOLS — shows a positive edge in replay.",
                             {"symbol": sym, **agg}))

    # ---- 2. Worst (symbol, strategy) pairs ----
    by_pair = analytics.per_pair_edge(trades, min_n=_PAIR_MIN_N)
    worst_pairs = sorted(
        (a for a in by_pair.values() if a["expectancy_r"] <= _PAIR_RESTRICT_EXPECTANCY),
        key=lambda a: a["expectancy_r"],
    )[:6]
    for agg in worst_pairs:
        sym, strat = agg["key"]
        recs.append(_rec("pair_restrict", "medium",
                         f"Restrict {strat} on {sym}",
                         f"{strat}/{sym}: {agg['expectancy_r']:+.3f}R over {agg['trades']} trades (win {agg['win_rate']:.0%}).",
                         f"Drop {sym} from {strat}.SUPPORTED_SYMBOLS (via build_strategies override).",
                         {"symbol": sym, "strategy": strat, **{k: v for k, v in agg.items() if k != 'key'}}))

    # ---- 3. Direction skew per symbol ----
    by_sym_dir = analytics.group_edge(trades, lambda t: (t["symbol"], t["direction"]), min_n=_DIRECTION_MIN_N)
    for (sym, direction), agg in by_sym_dir.items():
        if agg["expectancy_r"] <= _DIRECTION_FLAG_EXPECTANCY:
            recs.append(_rec("direction_skew", "low",
                             f"{sym} {direction}s are weak",
                             f"{sym} {direction}: {agg['expectancy_r']:+.3f}R over {agg['trades']} trades (win {agg['win_rate']:.0%}).",
                             f"Consider suppressing {direction} signals on {sym}.",
                             {"symbol": sym, "direction": direction, **{k: v for k, v in agg.items() if k != 'key'}}))

    # ---- 4. Score-bar estimate (approximate: filters the same universe) ----
    score_table = []
    for bar in _SCORE_BAR_CANDIDATES:
        kept = [t for t in trades if t["score"] >= bar]
        score_table.append({"bar": bar, **analytics.aggregate(kept)})
    viable = [r for r in score_table if r["trades"] >= 0.3 * len(trades) and r["trades"] > 0]
    if viable:
        best = max(viable, key=lambda r: r["expectancy_r"])
        base = next((r for r in score_table if r["bar"] == 8.0), score_table[0])
        if best["expectancy_r"] >= base["expectancy_r"] + 0.03 and best["bar"] > base["bar"]:
            recs.append(_rec("score_bar", "low",
                             f"Raising the send bar to ~{best['bar']:.0f} may help",
                             (f"At bar {best['bar']:.0f}: {best['expectancy_r']:+.3f}R over {best['trades']} trades "
                              f"vs {base['expectancy_r']:+.3f}R over {base['trades']} at the current {base['bar']:.0f}. "
                              f"(Estimate — ignores cooldown re-selection.)"),
                             f"Try MIN_SCORE_TO_SEND ≈ {best['bar']:.0f} in src/utils/scoring.py.",
                             {"table": score_table}))

    # ---- 5. Calibration health (not predictive => say so) ----
    cal = analytics.calibration(trades)["by_tier"]
    one, three = cal.get("⭐", {}).get("expectancy_r"), cal.get("⭐⭐⭐", {}).get("expectancy_r")
    if one is not None and three is not None and three <= one + 0.0:
        recs.append(_rec("calibration", "low",
                         "Score tiers are not predictive",
                         f"⭐ averages {one:+.3f}R but ⭐⭐⭐ averages {three:+.3f}R — a higher tier is not winning more.",
                         "Treat tier as display only; rely on per-(symbol,strategy) edge for selection.",
                         {"tier_one": one, "tier_three": three}))

    order = {"high": 0, "medium": 1, "low": 2}
    recs.sort(key=lambda r: order.get(r["severity"], 3))
    return recs


def run(
    symbols: Optional[list[str]] = None,
    extra_symbols: Optional[list[str]] = None,
    persist: bool = True,
    notify: bool = False,
) -> dict:
    """Run the full replay + analysis and produce a recommendation set.

    symbols       : universe to replay (default: live SYMBOLS).
    extra_symbols : additional symbols to scan for a possible ADD recommendation.
    persist       : write the result to RECOMMENDATIONS_FILE.
    notify        : also send the recommendations to Telegram (via reporter).
    """
    from src.backtest import engine
    import src.main_signals as ms

    live_symbols = list(ms.SYMBOLS)
    scan = list(dict.fromkeys((symbols or live_symbols) + (extra_symbols or [])))
    logger.info(f"Optimizer: replaying {scan} …")
    bt = engine.run(symbols=scan)
    trades = analytics.from_backtest(bt.trades)

    recs = analyze(trades, current_symbols=live_symbols)
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trades_analyzed": len(trades),
        "symbols_replayed": scan,
        "overall": analytics.aggregate(trades),
        "backtest_note": bt.note,
        "recommendations": recs,
    }
    if persist:
        try:
            RECOMMENDATIONS_FILE.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            logger.info(f"Optimizer: {len(recs)} recommendation(s) written to {RECOMMENDATIONS_FILE.name}")
        except Exception as exc:
            logger.error(f"Optimizer: failed to persist recommendations: {exc}")
    if notify:
        from src.agents import reporter
        reporter.send_recommendations(result)
    return result


def load_recommendations() -> dict:
    try:
        if RECOMMENDATIONS_FILE.exists():
            return json.loads(RECOMMENDATIONS_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read optimizer recommendations: {exc}")
    return {}


if __name__ == "__main__":
    import sys
    from loguru import logger as _loguru
    _loguru.remove(); _loguru.add(sys.stderr, level="WARNING")
    res = run(notify=False)
    print(f"\nOptimizer — {res['trades_analyzed']} trades, {len(res['recommendations'])} recommendations\n")
    for i, rec in enumerate(res["recommendations"], 1):
        print(f"[{rec['severity'].upper()}] {i}. {rec['title']}")
        print(f"    {rec['evidence']}")
        print(f"    -> {rec['action']}\n")
