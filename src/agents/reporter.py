"""
Reporter agent — the "show" layer. Turns a Tracker/Optimizer analytics snapshot
into a concise, human Telegram briefing and (optionally) an AI-written narrative,
and backs the dashboard's agent panels via dashboard_server endpoints.

Formatting here is pure and unit-tested (build_* -> str); only send_* touch the
network, and they fail soft (a reporting error must never disturb the signal
engine). Nothing here changes a trade — it reports what the Tracker measured and
what the Optimizer proposed.
"""

from __future__ import annotations

from typing import Optional

from src.agents import analytics, tracker
from src.utils import telegram_notifier as tg
from src.utils.logger import get_logger

logger = get_logger("reporter")


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _r(x: float) -> str:
    return f"{x:+.2f}R"


def _edge_line(row: dict) -> str:
    return (f"{_esc(row['key'])}: {_r(row['expectancy_r'])} "
            f"(n={row['trades']}, win {row['win_rate']:.0%})")


def calibration_note(snap: dict) -> str:
    """One line on whether the score/tier is actually predictive — the single
    most important health check, given the whole score was found non-predictive
    in the 2026-08 audits."""
    by_tier = snap.get("calibration", {}).get("by_tier", {})
    one = by_tier.get("⭐", {}).get("expectancy_r")
    three = by_tier.get("⭐⭐⭐", {}).get("expectancy_r")
    if one is None or three is None:
        return "Score calibration: not enough tiered trades yet to judge."
    if three > one + 0.05:
        return f"Score calibration: ✅ predictive (⭐ {_r(one)} → ⭐⭐⭐ {_r(three)})."
    return f"Score calibration: ⚠️ weak/flat (⭐ {_r(one)} vs ⭐⭐⭐ {_r(three)}) — tier isn't tracking outcome."


def build_summary(snap: dict, top_n: int = 3) -> str:
    """The daily performance briefing (Telegram HTML). Pure — takes a snapshot."""
    o = snap["overall"]
    if o["trades"] == 0:
        return "📊 <b>Bot performance</b>\nNo closed trades yet — nothing to report."

    by_symbol = snap["by_symbol"]          # sorted worst-first
    worst = by_symbol[:top_n]
    best = list(reversed(by_symbol[-top_n:]))
    drift = snap.get("drift", {})

    lines = [
        f"📊 <b>Bot performance</b> ({snap.get('source', 'live')})",
        (f"Closed: <b>{o['trades']}</b> | Win: <b>{o['win_rate']:.0%}</b> | "
         f"Exp: <b>{_r(o['expectancy_r'])}</b> | Total: <b>{_r(o['total_r'])}</b> | "
         f"MaxDD: {o['max_r_drawdown']:.1f}R"),
    ]

    ds = drift.get("status")
    if ds in ("degrading", "improving", "stable"):
        emoji = {"degrading": "📉", "improving": "📈", "stable": "➡️"}[ds]
        lines.append(f"Edge trend: {emoji} {ds} "
                     f"({_r(drift['older_expectancy_r'])} → {_r(drift['newer_expectancy_r'])})")

    lines.append("")
    lines.append("🟢 <b>Best symbols</b>")
    lines += [f"  • {_edge_line(r)}" for r in best]
    lines.append("🔴 <b>Worst symbols</b>")
    lines += [f"  • {_edge_line(r)}" for r in worst]

    lines.append("")
    lines.append(calibration_note(snap))
    return "\n".join(lines)


def build_recommendations_message(recs: dict) -> str:
    """Telegram HTML for an Optimizer recommendation set (see optimizer.py)."""
    items = recs.get("recommendations", [])
    header = (f"🛠 <b>Optimizer recommendations</b>\n"
              f"<i>Backtest over {recs.get('trades_analyzed', 0)} simulated trades — "
              f"you approve, nothing changed automatically.</i>")
    if not items:
        return header + "\n\nNo changes recommended — current configuration looks sound."
    blocks = [header, ""]
    for i, rec in enumerate(items, 1):
        sev = {"high": "🔴", "medium": "🟠", "low": "🟡"}.get(rec.get("severity"), "•")
        blocks.append(f"{sev} <b>{i}. {_esc(rec['title'])}</b>")
        blocks.append(f"   {_esc(rec['evidence'])}")
        if rec.get("action"):
            blocks.append(f"   → <i>{_esc(rec['action'])}</i>")
        blocks.append("")
    blocks.append("Reply to confirm which you want applied.")
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Optional AI narrative (fail-open; never required)
# ---------------------------------------------------------------------------

def ai_narrative(snap: dict, news_analyzer=None) -> str:
    """A short plain-English 'state of the bot' paragraph from Gemini, grounded
    ONLY in the snapshot numbers (no web search). Returns "" on any error or if
    no analyzer/key is available — the deterministic summary always stands on its
    own; this is a bonus, never a dependency."""
    try:
        if news_analyzer is None:
            from src.config import config
            from src.models.news_analyzer import NewsAnalyzer
            if not config.GEMINI_API_KEY:
                return ""
            news_analyzer = NewsAnalyzer(config)
        news_analyzer._init_model()
        o = snap["overall"]
        worst = snap["by_symbol"][:3]
        best = list(reversed(snap["by_symbol"][-3:]))
        prompt = (
            "You are a trading-systems analyst. In 3-4 sentences, plain English, no "
            "markdown, summarise this signal bot's health for its owner and name the "
            "single most important thing to watch. Use ONLY these numbers, do not invent any:\n"
            f"Overall: {o['trades']} closed trades, win rate {o['win_rate']:.0%}, "
            f"expectancy {o['expectancy_r']:+.3f}R, total {o['total_r']:+.1f}R, "
            f"max drawdown {o['max_r_drawdown']:.1f}R.\n"
            f"Best symbols: {[(r['key'], r['expectancy_r'], r['trades']) for r in best]}.\n"
            f"Worst symbols: {[(r['key'], r['expectancy_r'], r['trades']) for r in worst]}.\n"
            f"Edge drift: {snap.get('drift', {}).get('status')}."
        )
        resp = news_analyzer._client.models.generate_content(
            model=news_analyzer._model_name, contents=prompt,
        )
        return (resp.text or "").strip()
    except Exception as exc:
        logger.warning(f"AI narrative unavailable: {exc}")
        return ""


# ---------------------------------------------------------------------------
# Senders (network; fail-soft)
# ---------------------------------------------------------------------------

def send_daily_report(include_ai: bool = True) -> bool:
    """Build the live snapshot and send the performance briefing to Telegram.
    Returns True on a successful send. Never raises."""
    try:
        snap = tracker.snapshot()
        msg = build_summary(snap)
        if include_ai:
            narrative = ai_narrative(snap)
            if narrative:
                msg += f"\n\n💬 {_esc(narrative)}"
        ok = tg.send(msg)
        if not ok:
            logger.error("Daily performance report failed to send")
        return ok
    except Exception as exc:
        logger.error(f"send_daily_report failed: {exc}", exc_info=True)
        return False


def send_recommendations(recs: dict) -> bool:
    try:
        return tg.send(build_recommendations_message(recs))
    except Exception as exc:
        logger.error(f"send_recommendations failed: {exc}", exc_info=True)
        return False
