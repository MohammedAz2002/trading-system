"""
Flask dashboard for the signals-only bot — reads src/utils/signal_log.py's SQLite
store (written by main_signals.py) and shows sent + near-miss signals with live
price tracking. Separate from the legacy IBKR/Supabase web_api.py (port 5000);
this one needs neither a broker nor a database.

Run:
    python -m src.dashboard_server
Then open http://localhost:5050
"""

import asyncio
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, send_file
from flask_cors import CORS

from src.config import config
from src.data import yahoo_data
from src.main_signals import STRATEGY_GROUPS, build_strategies
from src.models.news_analyzer import NewsAnalyzer, load_digest, save_digest
from src.utils import signal_log
from src.utils import strategy_performance
from src.utils import telegram_notifier as tg
from src.utils import trade_management
from src.utils.logger import get_logger, setup_logging

logger = get_logger("dashboard_server")

_ROOT = Path(__file__).parent.parent
_PAGE = _ROOT / "signals_dashboard.html"

_REFRESH_SECONDS = 30
_MANAGEMENT_SECONDS = 5 * 60  # 1h-bar-based decisions don't need finer granularity
_BREAKEVEN_R_BAND = 0.1  # mirrors signals_dashboard.html's JS constant of the same name

app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    return send_file(_PAGE)


@app.route("/api/signals")
def api_signals():
    return jsonify(signal_log.get_recent(limit=1000))


@app.route("/api/strategy_performance")
def api_strategy_performance():
    """Live per-strategy win rate / expectancy / confluence-weight multiplier —
    the same numbers main_signals.py uses to weight the score. Down-weight only:
    should_warn is a human-review flag, never an auto-disable."""
    perf = strategy_performance.get_all_performance(list(STRATEGY_GROUPS.keys()))
    return jsonify({name: vars(p) for name, p in perf.items()})


@app.route("/api/news")
def api_news():
    """Last digest that was generated — by the scheduled morning run or a manual
    refresh — read from disk so this never has to touch Gemini itself."""
    return jsonify(load_digest() or {})


@app.route("/api/news/refresh", methods=["POST"])
def api_news_refresh():
    """On-demand 'ask AI for news now' — always a fresh, grounded Gemini call for
    today's real date, never cached. Takes ~15-30s (it's doing real web searches)."""
    try:
        analyzer = NewsAnalyzer(config)
        digest = asyncio.run(analyzer.morning_digest(force_refresh=True))
        save_digest(digest)
        logger.info(
            f"Manual news refresh: {len(digest.items)} items, {len(digest.sources)} sources"
        )
        return jsonify(load_digest() or {})
    except Exception as exc:
        logger.error(f"Manual news refresh failed: {exc}", exc_info=True)
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Background price refresh
# ---------------------------------------------------------------------------

def _build_close_notification(row: dict, outcome: str, last_close: float) -> str:
    """Build the Telegram message sent the moment a trade actually closes
    (hits target, hits stop, or expires). 2026-07-27: this notification didn't
    exist before — the user only found out a trade closed by opening the
    dashboard, but manually mirrors every real position on a broker and needs
    to know the moment it happens."""
    symbol = row["symbol"]
    direction = row["direction"]
    trade_tag = f"Trade #{row['id']}"
    if outcome == "expired":
        return (
            f"⏱ <b>{trade_tag}</b> — {symbol} {direction.upper()} — expired "
            f"(no target/stop hit within the window)\nClose your position "
            f"now if it's still open."
        )
    rm = signal_log.r_multiple(dict(row, outcome=outcome))
    if rm > _BREAKEVEN_R_BAND:
        result_label = "✅ WIN"
    elif rm < -_BREAKEVEN_R_BAND:
        result_label = "❌ LOSS"
    else:
        result_label = "\U0001f7e1 Breakeven"
    return (
        f"{result_label} — <b>{trade_tag}</b> — {symbol} {direction.upper()}\n"
        f"Closed at <code>{last_close:.5f}</code>  (R: {rm:+.2f})\n"
        f"Close your position now if it's still open."
    )


def _price_refresh_loop() -> None:
    """Keep 'open' sent-signal rows updated with live price and flip their outcome
    once TP/SL is hit or the signal expires.

    Scans every 15m bar since the signal fired (not just the latest one) for a
    high/low breach of target/stop — a signal can sit open for hours, and only
    checking the newest bar would silently miss a touch that happened earlier
    (a brief outage, a missed poll, a fast whipsaw) and never re-examine it.
    15m granularity is kept here regardless of the entry timeframe (1h) since
    finer bars detect an intrabar touch more precisely.
    bars=400 (~100h of 15m bars) comfortably covers the 96h auto-expire window.

    The scan floor is stop_updated_at, not ts_utc (signal creation) — once
    trade_management.py moves the stop (breakeven/trailing), the CURRENT
    stop_loss value didn't exist at the moment of creation, so scanning all the
    way back to ts_utc against today's stop can retroactively "hit" a level
    that wasn't actually the stop yet when price was there historically.
    stop_updated_at defaults to ts_utc for a never-moved stop, so this is a
    strict generalization — identical behavior until a stop first moves.
    """
    while True:
        try:
            # 2026-08-24: fetch once per symbol per pass, not once per open row —
            # multiple strategies can have an open signal on the same symbol at
            # once, and each was re-fetching identical 15m data from Yahoo every
            # 30s. Redundant load on an API that's already been failing more
            # often lately (see yahoo_data.py's retry comment) for no benefit —
            # the data is identical for every row on the same symbol this pass.
            df_cache: dict[str, "pd.DataFrame"] = {}
            for row in signal_log.get_open_sent():
                symbol = row["symbol"]
                if symbol not in df_cache:
                    try:
                        df_cache[symbol] = yahoo_data.fetch_15m(symbol, bars=400)
                    except Exception as exc:
                        logger.debug(f"{symbol}: price refresh failed: {exc}")
                        df_cache[symbol] = None
                df = df_cache[symbol]
                if df is None or df.empty:
                    continue

                idx = df.index
                idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
                scan_floor_ts = row.get("stop_updated_at") or row["ts_utc"]
                scan_floor = datetime.fromtimestamp(scan_floor_ts, tz=timezone.utc)
                relevant = df.loc[idx >= scan_floor]
                if relevant.empty:
                    relevant = df.tail(1)

                bar_high = float(relevant["high"].max())
                bar_low = float(relevant["low"].min())
                last_close = float(df["close"].iloc[-1])

                outcome = signal_log.check_outcome(row, bar_high, bar_low)
                signal_log.update_price(row["id"], last_close, outcome)
                if outcome is not None:
                    logger.info(
                        f"{symbol} #{row['id']}: outcome -> {outcome} "
                        f"(bar_high={bar_high}, bar_low={bar_low}, tp={row['take_profit']}, "
                        f"sl={row['stop_loss']})"
                    )
                    close_msg = _build_close_notification(row, outcome, last_close)
                    if not tg.send(close_msg):
                        logger.error(f"{symbol} #{row['id']}: close notification failed to send")
        except Exception as exc:
            logger.error(f"Price refresh loop error: {exc}", exc_info=True)
        time.sleep(_REFRESH_SECONDS)


# ---------------------------------------------------------------------------
# Post-open trade management (breakeven / trailing / thesis-invalidation)
# ---------------------------------------------------------------------------

def _management_loop() -> None:
    strategies_by_name = {s.name: s for s in build_strategies()}
    while True:
        try:
            trade_management.run_management_cycle(strategies_by_name)
        except Exception as exc:
            logger.error(f"Trade management loop error: {exc}", exc_info=True)
        time.sleep(_MANAGEMENT_SECONDS)


if __name__ == "__main__":
    from src.utils.single_instance import acquire_or_exit
    acquire_or_exit("dashboard_server")
    setup_logging(level="INFO", log_file="logs/dashboard.log")

    t = threading.Thread(target=_price_refresh_loop, daemon=True)
    t.start()
    logger.info(f"Price refresh thread started ({_REFRESH_SECONDS}s interval)")

    mgmt_t = threading.Thread(target=_management_loop, daemon=True)
    mgmt_t.start()
    logger.info(f"Trade management thread started ({_MANAGEMENT_SECONDS}s interval)")

    logger.info("Starting Flask server on http://0.0.0.0:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=False, threaded=True)
