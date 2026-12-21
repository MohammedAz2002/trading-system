"""
Roundtable — the agents actually talk to each other.

Instead of each specialist reporting in isolation, they confer: they speak in
turn, each one seeing the discussion so far and responding to colleagues, and the
lead (Alex) closes with a conclusion and the single thing to focus on. Used for
the daily "huddle" and for on-demand debates ("should we change anything?",
"are we too exposed?").

Sequential Gemini calls, all grounded in the same live desk data. Read-only — the
team reasons and recommends; it never changes a trade or a config on its own.
The structure (order, transcript, rendering) is pure and unit-tested; the model
calls fail open to a short deterministic note.
"""

from __future__ import annotations

from typing import Optional

from src.agents import concierge, decisions, desk
from src.utils.logger import get_logger

logger = get_logger("roundtable")

# Specialists speak first (data-driven), the lead concludes last.
DEFAULT_ORDER = ["performance", "risk", "strategy", "markets", "lead"]

_RULES = (
    "This is an internal end-of-day huddle of a personal, SIGNALS-ONLY trading desk. "
    "Speak only as your role, in 1-2 short sentences, plain language. Build on or "
    "(politely) push back on what colleagues just said — don't repeat it. Use only the "
    "data provided; never invent numbers. No promises of profit; the owner decides."
)


def _ask(news_analyzer, name: str, role: str, ctx: str, topic: str,
         transcript: list, final: bool = False) -> str:
    convo = "\n".join(f"{t['name']}: {t['text']}" for t in transcript) or "(you speak first)"
    if final:
        instruction = (f"You are {name}, {role} As the lead, close the huddle: give the "
                       f"bottom line in 2-3 sentences and name the single thing to focus on next.")
    else:
        instruction = f"You are {name}, {role} Give your take for the huddle."
    prompt = (f"{_RULES}\n\nTopic: {topic}\n\n=== LIVE DESK DATA ===\n{ctx}\n=== END DATA ===\n\n"
              f"Discussion so far:\n{convo}\n\n{instruction}\nYour line (just your words):")
    resp = news_analyzer._client.models.generate_content(
        model=news_analyzer._model_name, contents=prompt,
    )
    return (resp.text or "").strip()


def _fallback_result(topic: str, data: dict) -> dict:
    o = data["snap"]["overall"]
    note = (f"{len(data['closed_today'])} closed today ({data['today_r']:+.2f}R), "
            f"{len(data['open_rows'])} open; all-time {o['expectancy_r']:+.3f}R over "
            f"{o['trades']}, edge {data['snap'].get('drift', {}).get('status')}.")
    return {"topic": topic,
            "transcript": [{"name": "Desk", "text": "AI brain unreachable — raw status only."}],
            "conclusion": note}


def discuss(topic: str = "End-of-day review: how did we do and what should we focus on next?",
            data: Optional[dict] = None, order: Optional[list] = None,
            news_analyzer=None) -> dict:
    """Run the multi-agent discussion and return {topic, transcript, conclusion}."""
    if data is None:
        data = desk.gather()
    order = order or DEFAULT_ORDER
    ctx = concierge.build_context_text(data)
    lead_ctx = ctx + "\n\nRecent changes we made:\n" + decisions.as_text()

    try:
        if news_analyzer is None:
            from src.config import config
            from src.models.news_analyzer import NewsAnalyzer
            if not config.GEMINI_API_KEY:
                return _fallback_result(topic, data)
            news_analyzer = NewsAnalyzer(config)
        news_analyzer._init_model()

        transcript: list = []
        conclusion = ""
        for key in order:
            if key not in concierge.AGENTS:
                continue
            name, role = concierge.AGENTS[key]
            is_lead = key == "lead"
            try:
                line = _ask(news_analyzer, name, role,
                            lead_ctx if is_lead else ctx, topic, transcript, final=is_lead)
            except Exception as exc:
                logger.warning(f"Roundtable: {name} turn failed: {exc}")
                line = ""
            if not line:
                continue
            if is_lead:
                conclusion = line
            else:
                transcript.append({"name": name, "text": line})
        if not conclusion and not transcript:
            return _fallback_result(topic, data)
        return {"topic": topic, "transcript": transcript,
                "conclusion": conclusion or "(no conclusion)"}
    except Exception as exc:
        logger.error(f"Roundtable failed: {exc}", exc_info=True)
        return _fallback_result(topic, data)


def render_telegram(result: dict) -> str:
    lines = ["🧑‍💼 <b>Desk Huddle</b>", f"<i>{concierge.AGENTS['lead'][0]} chairing — "
             f"{_esc(result.get('topic',''))}</i>", "━━━━━━━━━━━━━━"]
    for t in result.get("transcript", []):
        lines.append(f"<b>{_esc(t['name'])}:</b> {_esc(t['text'])}")
    if result.get("conclusion"):
        lines += ["", f"✅ <b>{concierge.AGENTS['lead'][0]} (conclusion):</b> "
                  f"{_esc(result['conclusion'])}"]
    return "\n".join(lines)


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
