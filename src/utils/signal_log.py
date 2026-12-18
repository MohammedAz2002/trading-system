"""
SQLite-backed signal log — shared between main_signals.py (writer) and
dashboard_server.py (reader/updater). WAL mode so the dashboard can read live while
the bot keeps writing. No new dependency: uses stdlib sqlite3.
"""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("signal_log")

DB_PATH = data_path("signals.db")

_EXPIRE_SECONDS = 96 * 3600  # auto-expire open signals with no TP/SL hit after 96h
# (was 48h when entries ran on 15m bars with ~half-sized ATR targets — 1h-bar
# targets are roughly 2x bigger and reasonably take longer to resolve)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc REAL NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    methods TEXT NOT NULL,
    method_count INTEGER NOT NULL,
    score REAL NOT NULL,
    score_breakdown TEXT NOT NULL,
    tier TEXT NOT NULL,
    entry_price REAL NOT NULL,
    stop_loss REAL NOT NULL,
    original_stop_loss REAL,                 -- immutable, set once at insert time
    take_profit REAL NOT NULL,
    rr REAL NOT NULL,
    regime TEXT,
    session_quality TEXT,
    daily_trend TEXT,
    reason TEXT,
    status TEXT NOT NULL,                    -- 'sent' | 'rejected'
    outcome TEXT NOT NULL DEFAULT 'n/a',      -- 'open' | 'hit_tp' | 'hit_sl' | 'expired' | 'n/a'
    current_price REAL,
    last_checked_ts REAL,
    breakeven_at REAL,                       -- timestamp stop was moved to breakeven, else NULL
    early_exit_flagged_at REAL,              -- timestamp a thesis-invalidation warning was sent
    management_note TEXT,                    -- latest human-readable management event
    stop_updated_at REAL,                    -- ts stop_loss was last changed; NULL means never (== ts_utc)
    time_tighten_at REAL                     -- timestamp the time/confidence partial stop-tighten fired, else NULL
);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts_utc DESC);
CREATE INDEX IF NOT EXISTS idx_signals_outcome ON signals(outcome);
"""

_schema_ready = False

# Columns added after the table already existed in the wild — CREATE TABLE IF NOT
# EXISTS won't add these to a pre-existing file, so migrate them in explicitly.
_MIGRATION_COLUMNS = {
    "original_stop_loss": "REAL",
    "breakeven_at": "REAL",
    "early_exit_flagged_at": "REAL",
    "management_note": "TEXT",
    "stop_updated_at": "REAL",
    "time_tighten_at": "REAL",
}


def _migrate(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(signals)").fetchall()}
    for col, col_type in _MIGRATION_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {col_type}")
            logger.info(f"signals.db migrated: added column {col} {col_type}")
    # Backfill original_stop_loss for pre-migration rows so r_multiple() has a
    # sane fallback (rows with no recorded original just use their current stop).
    conn.execute("UPDATE signals SET original_stop_loss = stop_loss WHERE original_stop_loss IS NULL")
    # Backfill stop_updated_at = ts_utc for pre-existing rows — equivalent to
    # "the stop has never been moved", which is true for every row that predates
    # this column (trade_management.py is the only writer and always sets this
    # column itself from now on).
    conn.execute("UPDATE signals SET stop_updated_at = ts_utc WHERE stop_updated_at IS NULL")
    _backfill_mix_tag(conn)


# Mirrors src/main_signals.py's MIX_MIN_CONFLUENCE — duplicated as a literal
# rather than imported to avoid a circular import (main_signals imports this
# module). Only used for this one-time historical backfill; new rows get the
# tag from main_signals._augment_with_mix() at write time, not from here.
_MIX_MIN_CONFLUENCE = 3


def _backfill_mix_tag(conn: sqlite3.Connection) -> None:
    """One-time backfill: tag every pre-existing signal that already had
    _MIX_MIN_CONFLUENCE+ real strategies agree with the synthetic 'Mix'
    pseudo-strategy, same as new signals get from now on — so the Performance
    dashboard has real closed-trade history for it immediately instead of
    starting from zero. Idempotent: no-ops once any row already carries the
    tag, so this only ever runs once."""
    already = conn.execute("SELECT 1 FROM signals WHERE methods LIKE '%\"Mix\"%' LIMIT 1").fetchone()
    if already:
        return
    rows = conn.execute(
        "SELECT id, methods FROM signals WHERE method_count >= ?", (_MIX_MIN_CONFLUENCE,)
    ).fetchall()
    for row_id, methods_json in rows:
        methods = json.loads(methods_json)
        if "Mix" in methods:
            continue
        methods.append("Mix")
        conn.execute(
            "UPDATE signals SET methods = ?, method_count = ? WHERE id = ?",
            (json.dumps(methods), len(methods), row_id),
        )
    if rows:
        logger.info(f"signals.db migrated: backfilled 'Mix' tag onto {len(rows)} pre-existing signals")


@contextmanager
def _connect():
    global _schema_ready
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        if not _schema_ready:
            conn.executescript(_SCHEMA)
            _migrate(conn)
            _schema_ready = True
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_signal(
    symbol: str,
    direction: str,
    methods: list[str],
    score: float,
    score_breakdown: dict,
    tier: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    rr: float,
    regime: Optional[str],
    session_quality: Optional[str],
    daily_trend: Optional[str],
    reason: str,
    status: str,
) -> int:
    """
    Insert one evaluated candidate.

    Args:
        status: 'sent' (cleared MIN_SCORE_TO_SEND, went to Telegram) or
                'rejected' (near-miss — cleared hard gates but not the score bar).

    Returns:
        The new row id.
    """
    outcome = "open" if status == "sent" else "n/a"
    now = time.time()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO signals (
                ts_utc, symbol, direction, methods, method_count, score,
                score_breakdown, tier, entry_price, stop_loss, original_stop_loss,
                take_profit, rr, regime, session_quality, daily_trend, reason, status,
                outcome, current_price, last_checked_ts, stop_updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now, symbol, direction, json.dumps(methods), len(methods),
                score, json.dumps(score_breakdown), tier, entry_price, stop_loss,
                stop_loss, take_profit, rr, regime, session_quality, daily_trend,
                reason, status, outcome, entry_price, now, now,
            ),
        )
        return cur.lastrowid


def get_recent(limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            # id DESC as a tiebreaker: two signals logged within the same clock tick
            # (plausible on fast hardware / coarse-resolution clocks) would otherwise
            # have no deterministic secondary order.
            "SELECT * FROM signals ORDER BY ts_utc DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_open_sent() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM signals WHERE status='sent' AND outcome='open'"
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def update_price(row_id: int, current_price: float, outcome: Optional[str] = None) -> None:
    with _connect() as conn:
        if outcome is not None:
            conn.execute(
                "UPDATE signals SET current_price=?, last_checked_ts=?, outcome=? WHERE id=?",
                (current_price, time.time(), outcome, row_id),
            )
        else:
            conn.execute(
                "UPDATE signals SET current_price=?, last_checked_ts=? WHERE id=?",
                (current_price, time.time(), row_id),
            )


def update_management(
    row_id: int,
    stop_loss: Optional[float] = None,
    breakeven_at: Optional[float] = None,
    early_exit_flagged_at: Optional[float] = None,
    management_note: Optional[str] = None,
    time_tighten_at: Optional[float] = None,
) -> None:
    """Partial-update helper for src/utils/trade_management.py — only touches the
    fields actually passed in. `original_stop_loss` is never touched here; it's
    set once at log_signal() time and stays immutable.

    Whenever stop_loss actually moves, stop_updated_at is refreshed to now —
    this is what lets the outcome-checker's bar scan (dashboard_server.py) look
    back only "since the stop was last at its current level" instead of "since
    the signal was created," so a historical price dip from before a breakeven/
    trailing move can't retroactively count as hitting a stop level that wasn't
    even set yet at the time."""
    fields, values = [], []
    if stop_loss is not None:
        fields.append("stop_loss = ?"); values.append(stop_loss)
        fields.append("stop_updated_at = ?"); values.append(time.time())
    if breakeven_at is not None:
        fields.append("breakeven_at = ?"); values.append(breakeven_at)
    if early_exit_flagged_at is not None:
        fields.append("early_exit_flagged_at = ?"); values.append(early_exit_flagged_at)
    if management_note is not None:
        fields.append("management_note = ?"); values.append(management_note)
    if time_tighten_at is not None:
        fields.append("time_tighten_at = ?"); values.append(time_tighten_at)
    if not fields:
        return
    values.append(row_id)
    with _connect() as conn:
        conn.execute(f"UPDATE signals SET {', '.join(fields)} WHERE id = ?", values)


def r_multiple(row: dict) -> float:
    """
    Realized R-multiple for a closed ('hit_tp'/'hit_sl') trade.

    hit_tp always uses the stored `rr` (the target distance never changes once
    set, regardless of any stop management). hit_sl is computed from the ACTUAL
    exit stop vs. the ORIGINAL risk distance, so a stop that was moved to
    breakeven or trailed before being hit correctly reads as ~0 or positive —
    not a flat -1 — while a never-moved stop reduces to exactly -1.0 (unchanged
    from before trade management existed).
    """
    outcome = row.get("outcome")
    if outcome == "hit_tp":
        return float(row.get("rr") or 0.0)
    if outcome != "hit_sl":
        return 0.0

    entry = row["entry_price"]
    exit_stop = row["stop_loss"]
    original_stop = row.get("original_stop_loss")
    if original_stop is None:
        original_stop = exit_stop
    original_risk = abs(entry - original_stop)
    if original_risk <= 0:
        return -1.0
    realized = (exit_stop - entry) if row["direction"] == "long" else (entry - exit_stop)
    return round(realized / original_risk, 3)


def _bar_hit(row: dict, bar_high: float, bar_low: float) -> Optional[str]:
    """Which level a SINGLE bar's high/low range touches: 'hit_tp' | 'hit_sl' | None.

    If one bar's range contains BOTH the target and the stop, OHLC alone can't
    tell which was touched first within that bar — treat it as the stop (assume
    the worse outcome, the safe default for a risk system). This same-bar case is
    the only genuine ambiguity; resolve_outcome() below walks bars in order so it
    almost never arises in practice (it used to be forced on every oscillating
    trade by aggregating the whole window's high/low into one range)."""
    direction = row["direction"]
    tp = row["take_profit"]
    sl = row["stop_loss"]

    if direction == "long":
        sl_hit = bar_low <= sl
        tp_hit = bar_high >= tp
    else:
        sl_hit = bar_high >= sl
        tp_hit = bar_low <= tp

    if sl_hit:
        return "hit_sl"   # also covers the both-hit same-bar ambiguity
    if tp_hit:
        return "hit_tp"
    return None


def check_outcome(row: dict, bar_high: float, bar_low: float) -> Optional[str]:
    """
    Return the new outcome ('hit_tp'|'hit_sl'|'expired'), or None if still open,
    from a single aggregated high/low range.

    Prefer resolve_outcome() for live checking — it walks individual bars in
    chronological order and so doesn't suffer the whole-window aggregation bias
    (see that function). This single-range form is kept as the low-level primitive
    (and for callers/tests that genuinely have just one bar or one range).

    Args:
        row:      Signal row (needs direction, take_profit, stop_loss, ts_utc).
        bar_high: Highest high of the range being tested.
        bar_low:  Lowest low of the range being tested.
    """
    hit = _bar_hit(row, bar_high, bar_low)
    if hit is not None:
        return hit
    if time.time() - row["ts_utc"] > _EXPIRE_SECONDS:
        return "expired"
    return None


def resolve_outcome(row: dict, highs, lows) -> Optional[str]:
    """
    Return the new outcome ('hit_tp'|'hit_sl'|'expired'), or None if still open,
    by scanning bars in CHRONOLOGICAL order (oldest first).

    The first bar to touch either the target or the stop decides the outcome — so
    a trade that reaches its target and only later dips back toward the stop is
    correctly booked a win, and vice-versa. Only when a single bar's own range
    straddles both levels is the result genuinely ambiguous on OHLC data, and only
    then does the conservative "assume the stop" rule apply (see _bar_hit).

    This replaces the previous approach of collapsing the whole window into one
    (max_high, min_low) range before calling check_outcome(): that aggregation
    labelled essentially every multi-hour oscillating trade a loss, because the
    cumulative high/low engulfed both levels regardless of which was actually
    reached first — a systematic pessimistic bias that fed straight into every
    expectancy/edge calculation downstream (symbol_performance, pair_performance).

    Args:
        row:   Signal row (needs direction, take_profit, stop_loss, ts_utc).
        highs: Sequence of bar highs, oldest first.
        lows:  Sequence of bar lows, same length/order as highs.
    """
    for h, l in zip(highs, lows):
        hit = _bar_hit(row, float(h), float(l))
        if hit is not None:
            return hit
    if time.time() - row["ts_utc"] > _EXPIRE_SECONDS:
        return "expired"
    return None


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["methods"] = json.loads(d["methods"]) if d.get("methods") else []
    d["score_breakdown"] = json.loads(d["score_breakdown"]) if d.get("score_breakdown") else {}
    return d
