"""
Tracker agent — continuous performance analytics over the bot's LIVE closed
trades (signals.db), built on the shared, pure analytics core.

It answers, at any moment and without a backtest: what is the live edge overall
and sliced by symbol / direction / strategy / (symbol,strategy) pair / daily
trend; is the score actually predictive (calibration); and is the edge drifting?
It also appends a compact daily snapshot to a history file so the Reporter can
show how the edge is trending over weeks, not just its current value.

Read-only with respect to trading: it never gates or changes a signal. It is the
"track" in track / show / improve — the Reporter renders it, the Optimizer uses
the same analytics core on backtest data to propose changes.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.agents import analytics
from src.utils import signal_log
from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("tracker")

HISTORY_FILE = data_path("tracker_history.json")

_MAX_ROWS = 5000   # same scan depth the live performance modules use


def _current_live_symbols():
    """The set of symbols the bot trades right now, or None if it can't be
    determined. Lazy import so this stays cheap and avoids an import cycle."""
    try:
        from src.main_signals import SYMBOLS
        return set(SYMBOLS)
    except Exception:
        return None


def live_trades() -> list[dict]:
    """Every live SENT + CLOSED trade, normalised for the analytics core —
    restricted to symbols currently traded, so performance stats and the Desk's
    best/worst don't keep reporting on retired markets (e.g. GOOGL, XAUUSD) that
    still sit in the history."""
    trades = analytics.from_live_rows(signal_log.get_recent(limit=_MAX_ROWS))
    current = _current_live_symbols()
    if current is not None:
        trades = [t for t in trades if t["symbol"] in current]
    return trades


def snapshot(min_pair_n: int = 5) -> dict:
    """Full current analytics snapshot over live trades, plus a generated-at
    timestamp. Safe to call anytime (read-only)."""
    trades = live_trades()
    snap = analytics.full_snapshot(trades, min_pair_n=min_pair_n)
    snap["generated_at"] = datetime.now(timezone.utc).isoformat()
    snap["source"] = "live"
    return snap


def equity_curve() -> list[dict]:
    return analytics.equity_curve(live_trades())


# ---------------------------------------------------------------------------
# Daily snapshot history (longitudinal drift)
# ---------------------------------------------------------------------------

def _compact(snap: dict) -> dict:
    """The small slice of a snapshot worth keeping once per day."""
    return {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "generated_at": snap["generated_at"],
        "overall": snap["overall"],
        "by_symbol": {r["key"]: r["expectancy_r"] for r in snap["by_symbol"]},
        "drift_status": snap["drift"].get("status"),
    }


def record_daily_snapshot(path: Path = HISTORY_FILE) -> dict:
    """Append today's compact snapshot to the history file (one row per day —
    re-running the same day overwrites that day's row rather than duplicating).
    Returns the row written. Called once/day by the dashboard background loop."""
    row = _compact(snapshot())
    history = load_history(path)
    history = [h for h in history if h.get("date") != row["date"]]
    history.append(row)
    history.sort(key=lambda h: h["date"])
    try:
        path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        logger.info(f"Tracker daily snapshot recorded for {row['date']} "
                    f"({row['overall']['trades']} closed trades, exp={row['overall']['expectancy_r']:+.3f}R)")
    except Exception as exc:
        logger.error(f"Failed to write tracker history: {exc}")
    return row


def load_history(path: Path = HISTORY_FILE) -> list[dict]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read tracker history: {exc}")
    return []
