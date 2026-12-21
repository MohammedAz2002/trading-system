"""
The Desk — your AI trading desk, as a small team with a lead.

The idea the owner asked for: instead of a scattered stream of separate agent
messages, run the specialists as a team that "meets" once a day and hands you a
single short briefing — a conclusion of the day, the weak points, what to
improve, and a clean list of open trades so nothing has to be hunted down by
number.

Roles (all software agents in this process — no extra services):
    Alex  — Desk Lead:        the conclusion + tomorrow's focus (voice via Gemini).
    Maya  — Performance:      today's result + the running edge (Tracker/analytics).
    Sam   — Risk:             open positions, exposure, losing-streak / drawdown flags.
    Quinn — Strategy / Quant: weak points + what to improve (Optimizer backtest).
    Nova  — Macro:            the market context for the day (news digest).

Everything here is READ-ONLY with respect to trading — the desk reports and
recommends; it never changes a signal or a config on its own. Data-gathering and
formatting are pure and unit-tested; only send_* touch the network, and they
fail soft (a reporting error must never disturb the signal engine).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from src.agents import optimizer, tracker
from src.utils import signal_log
from src.utils import telegram_notifier as tg
from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("desk")

TEAM = {"lead": "Alex", "performance": "Maya", "risk": "Sam",
        "strategy": "Quinn", "macro": "Nova"}

BRIEFING_FILE = data_path("desk_briefing.json")

_CLOSED = ("hit_tp", "hit_sl", "expired")
_MAX_OPEN_LISTED = 10
_LOSING_STREAK_FLAG = 4


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _r(x: float) -> str:
    return f"{x:+.2f}R"


# ---------------------------------------------------------------------------
# Data gathering (pure-ish: reads DB/files, no network)
# ---------------------------------------------------------------------------

def _open_r(row: dict) -> float:
    """Unrealised R on an open trade from its current price vs original risk."""
    entry = row.get("entry_price")
    stop = row.get("original_stop_loss") or row.get("stop_loss")
    cur = row.get("current_price") or entry
    if entry is None or stop is None:
        return 0.0
    risk = abs(entry - stop)
    if risk <= 0:
        return 0.0
    move = (cur - entry) if row.get("direction") == "long" else (entry - cur)
    return round(move / risk, 2)


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _is_today(ts: Optional[float]) -> bool:
    if not ts:
        return False
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d") == _today_utc()
    except (ValueError, OSError, OverflowError):
        return False


def gather(rows: Optional[list] = None, snap: Optional[dict] = None,
           recs: Optional[dict] = None, digest: Optional[dict] = None) -> dict:
    """Collect everything the desk needs into one plain dict (injectable for tests)."""
    if rows is None:
        rows = signal_log.get_recent(limit=5000)
    if snap is None:
        snap = tracker.snapshot()
    if recs is None:
        recs = optimizer.load_recommendations() or {}
    if digest is None:
        try:
            from src.models.news_analyzer import load_digest
            digest = load_digest() or {}
        except Exception:
            digest = {}

    sent = [r for r in rows if r.get("status") == "sent"]
    # Open = sent but not yet resolved (signal_log sets outcome once it closes).
    open_rows = [r for r in sent if r.get("outcome") not in _CLOSED]
    closed_today = [r for r in sent if r.get("outcome") in _CLOSED and _is_today(r.get("last_checked_ts"))]
    sent_today = [r for r in sent if _is_today(r.get("ts_utc"))]

    # Recent closed, newest first, to read a losing streak.
    recent_closed = sorted(
        [r for r in sent if r.get("outcome") in _CLOSED],
        key=lambda r: r.get("last_checked_ts") or r.get("ts_utc") or 0,
        reverse=True,
    )
    streak = 0
    for r in recent_closed:
        if signal_log.r_multiple(r) < 0:
            streak += 1
        else:
            break

    return {
        "date": _today_utc(),
        "snap": snap,
        "recs": recs,
        "digest": digest,
        "open_rows": open_rows,
        "closed_today": closed_today,
        "sent_today": sent_today,
        "today_r": round(sum(signal_log.r_multiple(r) for r in closed_today), 2),
        "losing_streak": streak,
    }


# ---------------------------------------------------------------------------
# Team member briefs (each -> list of Telegram-HTML lines)
# ---------------------------------------------------------------------------

def brief_performance(data: dict) -> list:
    o = data["snap"]["overall"]
    ct = data["closed_today"]
    head = (f"Today: <b>{len(ct)}</b> closed, <b>{_r(data['today_r'])}</b> · "
            f"{len(data['sent_today'])} new · {len(data['open_rows'])} open")
    if o["trades"] == 0:
        return [head, "All-time: no closed trades yet."]
    drift = data["snap"].get("drift", {}).get("status", "n/a")
    allt = (f"All-time: <b>{o['trades']}</b> trades · win <b>{o['win_rate']:.0%}</b> · "
            f"exp <b>{_r(o['expectancy_r'])}</b> · total <b>{_r(o['total_r'])}</b> · edge {drift}")
    return [head, allt]


def brief_risk(data: dict) -> list:
    open_rows = sorted(data["open_rows"], key=lambda r: r.get("ts_utc") or 0)
    lines = [f"Open positions (<b>{len(open_rows)}</b>):"]
    if not open_rows:
        lines.append("  • none — flat.")
    for r in open_rows[:_MAX_OPEN_LISTED]:
        rr = _open_r(r)
        mark = "🟢" if rr > 0.05 else ("🔴" if rr < -0.05 else "⚪")
        note = r.get("management_note") or ""
        tag = " BE" if r.get("breakeven_at") else ""
        lines.append(f"  {mark} #{r['id']} {r['symbol']} {str(r['direction']).upper()} "
                     f"{_r(rr)}{tag}{(' · ' + _esc(note)) if note else ''}")
    if len(open_rows) > _MAX_OPEN_LISTED:
        lines.append(f"  …and {len(open_rows) - _MAX_OPEN_LISTED} more")
    flags = []
    if data["losing_streak"] >= _LOSING_STREAK_FLAG:
        flags.append(f"⚠️ {data['losing_streak']} losses in a row")
    mdd = data["snap"]["overall"].get("max_r_drawdown", 0.0)
    if mdd:
        flags.append(f"MaxDD {mdd:.1f}R")
    if flags:
        lines.append("  " + " · ".join(flags))
    return lines


def brief_strategy(data: dict) -> list:
    lines = []
    by_symbol = data["snap"].get("by_symbol", [])
    if by_symbol:
        worst = by_symbol[0]
        best = by_symbol[-1]
        lines.append(f"Best: {_esc(best['key'])} {_r(best['expectancy_r'])} · "
                     f"Worst: {_esc(worst['key'])} {_r(worst['expectancy_r'])}")
    items = (data["recs"] or {}).get("recommendations", [])
    hi = [r for r in items if r.get("severity") in ("high", "medium")]
    if hi:
        lines.append("Improve:")
        for rec in hi[:2]:
            lines.append(f"  • {_esc(rec['title'])}")
    elif items:
        lines.append(f"{len(items)} low-priority tweaks noted.")
    else:
        lines.append("No changes recommended — config looks sound.")
    return lines


def brief_macro(data: dict) -> list:
    items = (data.get("digest") or {}).get("items", []) or []
    if not items:
        return ["No major scheduled risk flagged today."]
    lines = []
    for it in items[:2]:
        title = _esc(it.get("headline") or it.get("title") or it.get("summary") or "event")
        lines.append(f"• {title}")
    return lines


# ---------------------------------------------------------------------------
# Desk Lead conclusion — Gemini voice, fail-open to a deterministic line
# ---------------------------------------------------------------------------

def _fallback_conclusion(data: dict) -> str:
    o = data["snap"]["overall"]
    drift = data["snap"].get("drift", {}).get("status", "")
    bits = []
    if data["closed_today"]:
        verb = "up" if data["today_r"] > 0 else ("down" if data["today_r"] < 0 else "flat")
        bits.append(f"Desk closed {len(data['closed_today'])} today, {verb} {_r(data['today_r'])}.")
    else:
        bits.append("No trades closed today.")
    if o["trades"]:
        bits.append(f"Running edge {_r(o['expectancy_r'])} over {o['trades']} ({drift}).")
    if data["losing_streak"] >= _LOSING_STREAK_FLAG:
        bits.append(f"We're on a {data['losing_streak']}-trade losing streak.")
    # Manager's call.
    if o["trades"] and o["expectancy_r"] <= 0.02:
        bits.append("My call: no proven edge yet — stay on paper and freeze the rules "
                    "until forward results (after costs) are clearly positive.")
    elif o["trades"]:
        bits.append("My call: edge is thin but holding — keep it on paper and let more "
                    "closed trades confirm it before sizing up.")
    return " ".join(bits)


def lead_conclusion(data: dict, news_analyzer=None) -> str:
    """Alex's 2-3 sentence conclusion. Gemini when available, else deterministic."""
    try:
        if news_analyzer is None:
            from src.config import config
            from src.models.news_analyzer import NewsAnalyzer
            if not config.GEMINI_API_KEY:
                return _fallback_conclusion(data)
            news_analyzer = NewsAnalyzer(config)
        news_analyzer._init_model()
        o = data["snap"]["overall"]
        by_symbol = data["snap"].get("by_symbol", [])
        worst = by_symbol[0] if by_symbol else None
        items = (data["recs"] or {}).get("recommendations", [])
        top_fix = items[0]["title"] if items else "none"
        prompt = (
            "You are Alex, the MANAGER of a small algorithmic trading desk, briefing the owner at "
            "end of day. Act like a real desk lead, not a cheerleader: (1) state plainly whether "
            "we are actually making money or not — if the edge is flat/negative, say so directly; "
            "(2) name the single biggest problem; (3) make ONE clear recommendation or decision; "
            "(4) end with the one thing you need the owner to approve or do next. 3-4 sentences, "
            "plain English, no markdown. Use ONLY these facts, invent nothing:\n"
            f"Closed today: {len(data['closed_today'])} trades, {data['today_r']:+.2f}R. "
            f"Open now: {len(data['open_rows'])}. New signals today: {len(data['sent_today'])}.\n"
            f"All-time: {o['trades']} trades, win {o['win_rate']:.0%}, expectancy {o['expectancy_r']:+.3f}R, "
            f"total {o['total_r']:+.1f}R, edge trend {data['snap'].get('drift', {}).get('status')}.\n"
            f"Worst symbol: {worst['key'] if worst else 'n/a'} "
            f"({worst['expectancy_r']:+.3f}R) . Top recommended fix: {top_fix}.\n"
            f"Losing streak: {data['losing_streak']}."
        )
        resp = news_analyzer._client.models.generate_content(
            model=news_analyzer._model_name, contents=prompt,
        )
        text = (resp.text or "").strip()
        return text or _fallback_conclusion(data)
    except Exception as exc:
        logger.warning(f"Lead conclusion via AI unavailable: {exc}")
        return _fallback_conclusion(data)


# ---------------------------------------------------------------------------
# Assemble + render
# ---------------------------------------------------------------------------

def build_briefing(data: Optional[dict] = None, include_ai: bool = True) -> dict:
    if data is None:
        data = gather()
    conclusion = lead_conclusion(data) if include_ai else _fallback_conclusion(data)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "date": data["date"],
        "conclusion": conclusion,
        "performance": brief_performance(data),
        "risk": brief_risk(data),
        "strategy": brief_strategy(data),
        "macro": brief_macro(data),
    }


def render_telegram(b: dict) -> str:
    try:
        pretty = datetime.strptime(b["date"], "%Y-%m-%d").strftime("%a %d %b")
    except Exception:
        pretty = b["date"]
    out = [f"🏢 <b>Daily Desk Briefing</b> — {pretty}",
           "━━━━━━━━━━━━━━",
           f"💬 <b>{TEAM['lead']} (Lead):</b> {_esc(b['conclusion'])}",
           "",
           f"📈 <b>{TEAM['performance']} — Performance</b>"]
    out += b["performance"]
    out += ["", f"🛡 <b>{TEAM['risk']} — Risk</b>"] + b["risk"]
    out += ["", f"🧠 <b>{TEAM['strategy']} — Strategy</b>"] + b["strategy"]
    out += ["", f"🌍 <b>{TEAM['macro']} — Macro</b>"] + b["macro"]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Persist + send (fail-soft)
# ---------------------------------------------------------------------------

def _save(b: dict) -> None:
    import json
    try:
        BRIEFING_FILE.write_text(json.dumps(b, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Could not persist desk briefing: {exc}")


def load_briefing() -> dict:
    import json
    try:
        if BRIEFING_FILE.exists():
            return json.loads(BRIEFING_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read desk briefing: {exc}")
    return {}


def run_daily(notify: bool = True, include_ai: bool = True) -> dict:
    """Build today's briefing, persist it, and send the one Telegram message."""
    try:
        b = build_briefing(include_ai=include_ai)
        _save(b)
        if notify:
            if not tg.send(render_telegram(b)):
                logger.error("Desk briefing failed to send")
        return b
    except Exception as exc:
        logger.error(f"Desk run_daily failed: {exc}", exc_info=True)
        return {}
