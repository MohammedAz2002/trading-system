"""
Post-open trade management — breakeven stop moves, trailing stops, and
thesis-invalidation early-exit warnings for signals that are currently open.

This is advisory/tracking, not execution: the bot has no real broker position,
so "managing" a signal means keeping its recorded stop_loss (and the R-multiple
math derived from it, see signal_log.r_multiple()) in sync with what a
disciplined trader would actually do, and telling the user via Telegram when a
decision point is reached. The human always makes the final call — this never
force-closes a row.

Research-grounded defaults (2026-07-20 session — move to breakeven around 1R,
begin trailing after 1-2R at a volatility-scaled distance; confirmed with the
user: trail at 1x the original risk distance once active, the "balanced" option):
  - Move to breakeven once favorable move >= BREAKEVEN_R.
  - Begin trailing once favorable move >= TRAIL_START_R, keeping a gap of
    TRAIL_DISTANCE_R behind price — only ever tightens, never loosens.
  - Thesis invalidation: reuse each contributing strategy's own
    check_exit_signal() (src/strategies/*.py — already implemented everywhere,
    dead code today since main_signals.py never manages positions) against
    fresh 1h data. Since we already know from signal_log.check_outcome() that
    price hasn't literally hit SL/TP, a True result here can only be that
    strategy's own reversal logic (death cross, opposing structure break, OBV
    reversal, etc.) firing — a genuine early warning, not a duplicate check.
"""

import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.data import yahoo_data
from src.indicators.technical import apply_all_indicators
from src.strategies.base_strategy import BaseStrategy, Position
from src.utils import signal_log
from src.utils import telegram_notifier as tg
from src.utils.logger import get_logger

logger = get_logger("trade_management")

BREAKEVEN_R = 1.0
# 2026-08-11: TRAIL_START_R 1.5->2.0, TRAIL_DISTANCE_R 1.0->1.5. A win/loss-size
# breakdown on 624 closed trades showed wins that got trailed out averaged only
# +0.79R vs +1.95R for wins that ran to their actual take-profit — the trail was
# converting most winners into a third of their designed size while losses stayed
# a full -1R, which is what was driving 50%-win-rate days (2026-08-09/10) to a
# net-negative day in R terms despite an OK win rate. Starting the trail later and
# giving it more room behind price lets a winning trade travel further toward its
# real target before this locks it in. Still a real trail, not removed — a genuine
# reversal past 2R still gets cut, just not as immediately as before.
TRAIL_START_R = 2.0
TRAIL_DISTANCE_R = 1.5

# 2026-07-25: user-requested middle ground between "ride it to the original stop" and
# "close it" — if a signal was high-confidence at send time but hasn't developed into
# real profit after a couple hours, lock in part of the (still modest) favorable move
# instead of waiting for the full 1R breakeven trigger.
TIME_TIGHTEN_HOURS = 2.5       # midpoint of the user's "1, 2, or 3 hours"
TIME_TIGHTEN_TIER = "⭐⭐⭐"     # "confidence is high" = the top score tier
TIME_TIGHTEN_FRACTION = 0.5    # halfway from current stop to entry, not all the way

# 2026-07-27: a stop moved to the exact entry price is only breakeven on frictionless
# paper data — a real broker exit there loses the spread. This is a rough universal
# stand-in for typical execution cost (not exact — the bot has no per-broker spread
# data, and real cost varies across the 11 traded symbols), so the stop actually locks
# in a hair of real profit instead of a guaranteed small real loss.
BREAKEVEN_COST_BUFFER_PCT = 0.0005  # ~0.05% of entry price


def _breakeven_target(row: dict) -> float:
    entry = row["entry_price"]
    buffer = entry * BREAKEVEN_COST_BUFFER_PCT
    return entry + buffer if row["direction"] == "long" else entry - buffer


def _original_risk(row: dict) -> float:
    entry = row["entry_price"]
    original_stop = row.get("original_stop_loss")
    if original_stop is None:
        original_stop = row["stop_loss"]
    return abs(entry - original_stop)


def _favorable_move_r(row: dict, current_price: float) -> float:
    """How many multiples of the ORIGINAL risk distance price has moved in the
    trade's favor. Negative if it has moved against instead."""
    risk = _original_risk(row)
    if risk <= 0:
        return 0.0
    entry = row["entry_price"]
    move = (current_price - entry) if row["direction"] == "long" else (entry - current_price)
    return move / risk


def _apply_stop_management(row: dict, current_price: float) -> Optional[float]:
    """Returns the new stop_loss if it should move this cycle, else None.
    Monotonic by construction: only ever tightens toward/past entry, never
    loosens — each branch's own "tighter than current" check enforces that."""
    direction = row["direction"]
    entry = row["entry_price"]
    risk = _original_risk(row)
    if risk <= 0:
        return None

    current_stop = row["stop_loss"]
    favorable_r = _favorable_move_r(row, current_price)

    if favorable_r >= TRAIL_START_R:
        trail_gap = TRAIL_DISTANCE_R * risk
        candidate = (current_price - trail_gap) if direction == "long" else (current_price + trail_gap)
        tighter = (candidate > current_stop) if direction == "long" else (candidate < current_stop)
        return candidate if tighter else None

    if favorable_r >= BREAKEVEN_R and row.get("breakeven_at") is None:
        target = _breakeven_target(row)
        moved = (target > current_stop) if direction == "long" else (target < current_stop)
        return target if moved else None

    return None


def _apply_time_based_tighten(row: dict, current_price: float) -> Optional[float]:
    """Returns a new stop_loss if the time/confidence partial-tighten rule should
    fire this cycle, else None. Only ever called when _apply_stop_management()
    found nothing to do — a real breakeven/trailing move always takes priority
    over this softer rule.

    Fires once per signal when: the signal was top-tier confidence, enough time
    has passed without reaching full breakeven, and the trade is genuinely (if
    modestly) in profit — never on a currently-losing trade, since tightening the
    stop there would manufacture a loss instead of protecting a gain."""
    if row.get("tier") != TIME_TIGHTEN_TIER:
        return None
    if row.get("time_tighten_at") is not None or row.get("breakeven_at") is not None:
        return None
    if time.time() - row["ts_utc"] < TIME_TIGHTEN_HOURS * 3600:
        return None

    favorable_r = _favorable_move_r(row, current_price)
    if not (0 < favorable_r < BREAKEVEN_R):
        return None

    entry = row["entry_price"]
    current_stop = row["stop_loss"]
    # entry - current_stop is positive for a long (stop below entry) and negative
    # for a short (stop above entry) — moving current_stop a fraction of that
    # distance toward entry works identically for both directions.
    return current_stop + TIME_TIGHTEN_FRACTION * (entry - current_stop)


def _current_stop_or_target_hit(row: dict, current_price: float) -> bool:
    """True if the plain stop/target has already been crossed on this data.
    Guards _check_thesis_invalidation: every strategy's check_exit_signal()
    checks its OWN stop/target first and only falls through to its
    strategy-specific reversal logic if that doesn't fire — but this loop's
    df_1h and the separate 15m-granularity outcome-checker
    (dashboard_server.py's price loop) run on different data/cadence, so they
    can disagree about whether the literal stop was hit yet. Without this
    guard, an ordinary stop-loss hit gets reported as "thesis invalidated"
    (seen live: "MeanReversion: Stop-loss hit" logged as a special warning,
    when it was just the normal stop) — real bug, found in the 2026-07-21
    review of closed trades."""
    direction = row["direction"]
    sl, tp = row["stop_loss"], row["take_profit"]
    if direction == "long":
        return current_price <= sl or current_price >= tp
    return current_price >= sl or current_price <= tp


def _check_thesis_invalidation(
    row: dict, df_1h: pd.DataFrame, strategies_by_name: dict[str, BaseStrategy]
) -> Optional[str]:
    """Returns a reason string if any strategy that contributed to this signal
    now sees its own exit condition (beyond plain SL/TP, which we already
    handle elsewhere), else None."""
    if _current_stop_or_target_hit(row, float(df_1h["close"].iloc[-1])):
        return None
    position = Position(
        trade_id=row["id"], symbol=row["symbol"], strategy="",
        direction=row["direction"], entry_price=row["entry_price"],
        entry_time=datetime.now(timezone.utc), quantity=1.0,
        stop_loss=row["stop_loss"], take_profit=row["take_profit"],
    )
    for strat_name in row.get("methods") or []:
        strat = strategies_by_name.get(strat_name)
        if strat is None:
            continue
        try:
            should_exit, reason = strat.check_exit_signal(position, df_1h)
        except Exception as exc:
            logger.debug(f"{row['symbol']} {strat_name}: exit check failed: {exc}")
            continue
        if should_exit:
            return f"{strat_name}: {reason}"
    return None


def run_management_cycle(strategies_by_name: dict[str, BaseStrategy]) -> None:
    """One pass over every open sent signal — breakeven/trailing stop updates
    plus thesis-invalidation warnings. Call every ~5 min; 1h-bar-based
    decisions don't need finer granularity than that."""
    open_rows = signal_log.get_open_sent()
    if not open_rows:
        return

    df_cache: dict[str, pd.DataFrame] = {}

    for row in open_rows:
        symbol = row["symbol"]
        if symbol not in df_cache:
            try:
                df = yahoo_data.fetch_1h(symbol)
                df_cache[symbol] = apply_all_indicators(df) if not df.empty else df
            except Exception as exc:
                logger.debug(f"{symbol}: fetch failed for management cycle: {exc}")
                df_cache[symbol] = pd.DataFrame()
        df_1h = df_cache.get(symbol)
        if df_1h is None or df_1h.empty:
            continue

        current_price = float(df_1h["close"].iloc[-1])
        direction = row["direction"]

        # ---- Breakeven / trailing ----
        new_stop = _apply_stop_management(row, current_price)
        if new_stop is not None:
            was_already_breakeven = row.get("breakeven_at") is not None
            is_trailing = _favorable_move_r(row, current_price) >= TRAIL_START_R
            note = (
                f"Trailing active — stop now {new_stop:.5f}" if is_trailing
                else f"Moved to breakeven at {new_stop:.5f}"
            )
            signal_log.update_management(
                row["id"], stop_loss=new_stop,
                breakeven_at=(None if was_already_breakeven else time.time()),
                management_note=note,
            )
            # Every real stop movement gets a notice, not just the first breakeven
            # move — _apply_stop_management() only ever returns a value when the
            # stop actually tightens, so a no-op cycle is already skipped here,
            # this isn't spamming every 5-min tick. The user mirrors these changes
            # on a real broker and needs to know about each one immediately.
            label = "Trailing stop updated" if is_trailing else "Moved to breakeven"
            tg_msg = (
                f"\U0001f512 <b>Trade #{row['id']}</b> — {symbol} {direction.upper()}: "
                f"{label} — new stop <code>{new_stop:.5f}</code>"
            )
            if not is_trailing:
                tg_msg += "\nNo longer a losing trade."
            sent = tg.send(tg_msg)
            if not sent:
                logger.error(f"{symbol} #{row['id']}: stop-change Telegram notice failed to send")
            logger.info(f"{symbol} #{row['id']}: {note}")
            row = dict(row, stop_loss=new_stop)
        else:
            # ---- Time + confidence partial tighten (only if nothing above fired) ----
            tightened_stop = _apply_time_based_tighten(row, current_price)
            if tightened_stop is not None:
                note = f"Confidence hold past {TIME_TIGHTEN_HOURS:.1f}h — stop tightened to {tightened_stop:.5f}"
                signal_log.update_management(
                    row["id"], stop_loss=tightened_stop,
                    time_tighten_at=time.time(), management_note=note,
                )
                sent = tg.send(
                    f"\U0001f527 <b>Trade #{row['id']}</b> — {symbol} {direction.upper()}: "
                    f"Confidence hold past {TIME_TIGHTEN_HOURS:.1f}h — new stop "
                    f"<code>{tightened_stop:.5f}</code>"
                )
                if not sent:
                    logger.error(f"{symbol} #{row['id']}: time-tighten Telegram notice failed to send")
                logger.info(f"{symbol} #{row['id']}: {note}")
                row = dict(row, stop_loss=tightened_stop)

        # ---- Thesis invalidation (once per signal — don't repeat) ----
        if row.get("early_exit_flagged_at") is None:
            reason = _check_thesis_invalidation(row, df_1h, strategies_by_name)
            if reason:
                note = f"⚠️ Thesis invalidated ({reason})"
                signal_log.update_management(
                    row["id"], early_exit_flagged_at=time.time(), management_note=note,
                )
                sent = tg.send(
                    f"<b>Trade #{row['id']}</b> — {symbol} {direction.upper()}\n{tg._esc(note)}\n"
                    f"Consider closing early — your call."
                )
                if not sent:
                    logger.error(f"{symbol} #{row['id']}: thesis-invalidation Telegram notice failed to send")
                logger.info(f"{symbol} #{row['id']}: {note}")
