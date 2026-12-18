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
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Flask, jsonify, send_file
from flask_cors import CORS

from src.config import config
from src.data import yahoo_data
from src.main_signals import STRATEGY_GROUPS, build_strategies
from src.models.news_analyzer import NewsAnalyzer, load_digest, save_digest
from src.agents import desk as agent_desk
from src.agents import optimizer as agent_optimizer
from src.agents import reporter as agent_reporter
from src.agents import tracker as agent_tracker
from src.utils import heartbeat
from src.utils import signal_log
from src.utils import strategy_performance
from src.utils import telegram_notifier as tg
from src.utils import trade_management
from src.utils.logger import get_logger, setup_logging
from src.utils.paths import data_path

logger = get_logger("dashboard_server")

_ROOT = Path(__file__).parent.parent
_PAGE = _ROOT / "signals_dashboard.html"
_REPORT_PAGE = _ROOT / "agent_report.html"

_REFRESH_SECONDS = 30
_MANAGEMENT_SECONDS = 5 * 60  # 1h-bar-based decisions don't need finer granularity
_BREAKEVEN_R_BAND = 0.1  # mirrors signals_dashboard.html's JS constant of the same name

# Agents: once-a-day snapshot + performance report, weekly optimizer replay.
_AGENTS_TICK_SECONDS = 3600
_REPORT_UTC_HOUR = 6          # send the daily performance report after this UTC hour
_OPTIMIZER_EVERY_DAYS = 7
_STATE_FILE = data_path("agent_state.json")
_optimizer_running = threading.Event()

# Engine is considered unhealthy if it hasn't stamped a heartbeat in this long
# (its cycle is ~15 min, so this allows one slow/missed cycle plus slack).
_HEARTBEAT_MAX_AGE = 40 * 60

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
# Agents: Tracker (track) / Reporter (show) / Optimizer (improve)
# ---------------------------------------------------------------------------

@app.route("/api/health")
def api_health():
    """Liveness probe for the supervisor and any external uptime monitor.
    Returns HTTP 503 (not 200) when the engine heartbeat is stale, so a plain
    status-code check is enough to detect a stuck/dead engine."""
    hb = heartbeat.status(_HEARTBEAT_MAX_AGE)
    try:
        open_n = len(signal_log.get_open_sent())
    except Exception:
        open_n = None
    body = {
        "ok": hb["ok"],
        "engine": hb,
        "open_signals": open_n,
        "optimizer_running": _optimizer_running.is_set(),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    return jsonify(body), (200 if hb["ok"] else 503)


@app.route("/report")
def report_page():
    """Standalone agents dashboard (performance + recommendations)."""
    return send_file(_REPORT_PAGE)


@app.route("/api/tracker")
def api_tracker():
    """Live edge / calibration / drift analytics over closed trades."""
    return jsonify(agent_tracker.snapshot())


@app.route("/api/tracker/history")
def api_tracker_history():
    return jsonify(agent_tracker.load_history())


@app.route("/api/tracker/equity")
def api_tracker_equity():
    return jsonify(agent_tracker.equity_curve())


@app.route("/api/desk")
def api_desk():
    """The latest daily Desk briefing (last sent). Read-only."""
    return jsonify(agent_desk.load_briefing())


@app.route("/api/desk/run", methods=["POST"])
def api_desk_run():
    """Build and send a fresh Desk briefing to Telegram right now ('brief me')."""
    b = agent_desk.run_daily(notify=True)
    return (jsonify(b), 200) if b else (jsonify({"status": "failed"}), 500)


@app.route("/api/optimizer/recommendations")
def api_optimizer_recommendations():
    """Last Optimizer run's recommendations (recommend-only — never auto-applied)."""
    return jsonify(agent_optimizer.load_recommendations())


@app.route("/api/optimizer/run", methods=["POST"])
def api_optimizer_run():
    """Kick off a fresh backtest-driven Optimizer pass in the background (minutes).
    Recommendations land in /api/optimizer/recommendations and Telegram when done."""
    if _optimizer_running.is_set():
        return jsonify({"status": "already_running"}), 409
    threading.Thread(target=_run_optimizer_once, kwargs={"notify": True}, daemon=True).start()
    return jsonify({"status": "started"}), 202


def _run_optimizer_once(notify: bool = True) -> None:
    if _optimizer_running.is_set():
        return
    _optimizer_running.set()
    try:
        logger.info("Optimizer run starting (backtest replay — this takes a few minutes)…")
        res = agent_optimizer.run(notify=notify)
        logger.info(f"Optimizer run done: {len(res.get('recommendations', []))} recommendation(s)")
    except Exception as exc:
        logger.error(f"Optimizer run failed: {exc}", exc_info=True)
    finally:
        _optimizer_running.clear()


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
            df_cache: dict = {}   # symbol -> DataFrame|None (pandas not imported here)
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
                relevant = df.loc[idx >= scan_floor].sort_index()
                if relevant.empty:
                    relevant = df.tail(1)

                last_close = float(df["close"].iloc[-1])

                # Walk the bars in chronological order so the FIRST level actually
                # touched decides the outcome — not a whole-window max/min that
                # would engulf both target and stop on any oscillating trade and
                # book it a loss (the pessimistic-bias bug — see
                # signal_log.resolve_outcome).
                outcome = signal_log.resolve_outcome(
                    row, relevant["high"].values, relevant["low"].values
                )
                signal_log.update_price(row["id"], last_close, outcome)
                if outcome is not None:
                    win_hi = float(relevant["high"].max())
                    win_lo = float(relevant["low"].min())
                    logger.info(
                        f"{symbol} #{row['id']}: outcome -> {outcome} "
                        f"(window_high={win_hi}, window_low={win_lo}, tp={row['take_profit']}, "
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


# ---------------------------------------------------------------------------
# Agents background loop: daily snapshot + performance report, weekly optimizer
# ---------------------------------------------------------------------------

def _load_state() -> dict:
    try:
        if _STATE_FILE.exists():
            return json.loads(_STATE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read agent state: {exc}")
    return {}


def _save_state(state: dict) -> None:
    try:
        _STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Could not write agent state: {exc}")


def _agents_tick() -> None:
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    state = _load_state()

    # Tracker: record today's compact snapshot (idempotent — overwrites same day).
    try:
        agent_tracker.record_daily_snapshot()
    except Exception as exc:
        logger.error(f"Tracker snapshot failed: {exc}")

    # The Desk: one consolidated daily briefing (performance + risk + open trades
    # + strategy/weak-points + macro) per day, after _REPORT_UTC_HOUR. Replaces the
    # old separate performance report and optimizer blast with a single message.
    if now.hour >= _REPORT_UTC_HOUR and state.get("last_report_date") != today:
        if agent_desk.run_daily():
            state["last_report_date"] = today
            _save_state(state)

    # Optimizer: a full replay at most every _OPTIMIZER_EVERY_DAYS (heavy).
    last_opt = state.get("last_optimizer_date")
    due = True
    if last_opt:
        try:
            due = (now - datetime.strptime(last_opt, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                   ) >= timedelta(days=_OPTIMIZER_EVERY_DAYS)
        except Exception:
            due = True
    if due and now.hour >= _REPORT_UTC_HOUR and not _optimizer_running.is_set():
        state["last_optimizer_date"] = today
        _save_state(state)
        # notify=False: the Desk briefing surfaces the recommendations now, so the
        # optimizer just refreshes its file silently instead of sending its own message.
        threading.Thread(target=_run_optimizer_once, kwargs={"notify": False}, daemon=True).start()


def _agents_loop() -> None:
    while True:
        try:
            _agents_tick()
        except Exception as exc:
            logger.error(f"Agents loop error: {exc}", exc_info=True)
        time.sleep(_AGENTS_TICK_SECONDS)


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

    agents_t = threading.Thread(target=_agents_loop, daemon=True)
    agents_t.start()
    logger.info(f"Agents thread started ({_AGENTS_TICK_SECONDS}s tick) — Tracker/Reporter/Optimizer")

    logger.info("Starting Flask server on http://0.0.0.0:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=False, threaded=True)
