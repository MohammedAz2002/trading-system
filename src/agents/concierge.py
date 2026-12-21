"""
Concierge — the two-way "Ask" layer (#6). The owner messages the Telegram bot in
plain language and a specialist agent answers, in its own lane, grounded in the
desk's live data (Gemini).

You can address a specific teammate by name/role, e.g.:
    "Nova: what do you think about Nvidia?"      -> Markets & News (live web search)
    "Alex, what did we change this week?"        -> Leader (decisions + plans)
    "Sam what's our risk right now?"             -> Risk
    "how are we doing?"  (no name)               -> Leader, by default

The team and their skills:
    Alex  (lead)        — the bottom line, what changed, what's planned.
    Maya  (performance) — the bot's own results, edge, win rate, drawdown.
    Sam   (risk)        — open positions, exposure, losing streaks.
    Quinn (strategy)    — strategies, weak points, what to improve.
    Nova  (markets)     — any market/ticker/economy question, with LIVE web search.

Each agent is read-only: it reports and reasons, never guarantees an outcome, and
always leaves the trading decision to the owner. Routing and context building are
pure and unit-tested; the model call fails open to the relevant raw data.
"""

from __future__ import annotations

from typing import Optional

from src.agents import decisions, desk
from src.utils.logger import get_logger

logger = get_logger("concierge")

_BASE_RULES = (
    "You are part of a personal algorithmic trading desk, replying to the desk's owner "
    "on Telegram. Use the live data provided — never invent trades, prices or numbers. "
    "The desk is SIGNALS-ONLY: explain stance and reasoning, never promise profit or "
    "guarantee an outcome, and make clear the final call is theirs (not financial advice). "
    "Be concise and plain — a short chat reply, light formatting only."
)

# role key -> (display name, what this agent is / its skill)
AGENTS = {
    "lead":        ("Alex", "the desk MANAGER. Be a real leader: say plainly whether we're making money (if the edge is flat/negative, say so), name the biggest problem, make a clear decision/recommendation, summarise what changed and what's planned, and tell the owner the one thing to approve or do next. Never sugar-coat."),
    "performance": ("Maya", "the performance analyst. Talk about the bot's own results: trades, win rate, expectancy, total R, drawdown, edge trend."),
    "risk":        ("Sam", "the risk manager. Talk about open positions, exposure, losing streaks and drawdown; flag anything that needs attention."),
    "strategy":    ("Quinn", "the strategist. Talk about which strategies/markets work or don't and what to improve, using the recommendations."),
    "markets":     ("Nova", "the markets & news analyst. Answer questions about any market, ticker, or the economy using live web search; give a reasoned directional lean and confidence, not a guarantee."),
}

# words the owner might use to address each agent
_ALIASES = {
    "lead": ("alex", "lead", "leader", "boss", "ceo", "chief"),
    "performance": ("maya", "performance", "results", "stats", "pnl", "p&l"),
    "risk": ("sam", "risk", "exposure", "positions"),
    "strategy": ("quinn", "strategy", "strategist", "quant", "improve"),
    "markets": ("nova", "markets", "market", "news", "macro", "finance", "analyst"),
}


def _r(x: float) -> str:
    return f"{x:+.2f}R"


def route(text: str) -> tuple:
    """(agent_key, cleaned_question). Detects a leading 'Name:'/'Name,' address or
    an alias anywhere near the start; defaults to the lead."""
    t = text.strip()
    low = t.lower()
    # Leading "Name:" or "Name," address -> strip it off.
    for key, (name, _desc) in AGENTS.items():
        for alias in (name.lower(),) + _ALIASES[key]:
            for sep in (":", ",", " -"):
                if low.startswith(alias + sep):
                    return key, t[len(alias) + len(sep):].strip()
    # "ask <alias> ..." or alias as the first word.
    first = low.split()[:3]
    for key in AGENTS:
        for alias in _ALIASES[key]:
            if alias in first:
                return key, t
    return "lead", t


def build_context_text(data: Optional[dict] = None) -> str:
    """A compact plain-text snapshot of the desk's current state for the LLM."""
    if data is None:
        data = desk.gather()
    o = data["snap"]["overall"]
    lines = [
        f"Date (UTC): {data['date']}",
        f"Today: {len(data['closed_today'])} closed ({_r(data['today_r'])}), "
        f"{len(data['sent_today'])} new signals, {len(data['open_rows'])} open.",
        f"All-time: {o['trades']} trades, win {o['win_rate']:.0%}, "
        f"expectancy {_r(o['expectancy_r'])}, total {_r(o['total_r'])}, "
        f"max drawdown {o.get('max_r_drawdown', 0):.1f}R, "
        f"edge trend {data['snap'].get('drift', {}).get('status', 'n/a')}.",
        f"Current losing streak: {data['losing_streak']}.",
    ]
    if data["open_rows"]:
        lines.append("Open positions:")
        for r in data["open_rows"][:15]:
            lines.append(f"  #{r['id']} {r['symbol']} {str(r['direction']).upper()} "
                         f"entry {r.get('entry_price')}, now {r.get('current_price')}, "
                         f"{_r(desk._open_r(r))}")
    else:
        lines.append("Open positions: none (flat).")
    by_symbol = data["snap"].get("by_symbol", [])
    if by_symbol:
        best = by_symbol[-1]; worst = by_symbol[0]
        lines.append(f"Best market: {best['key']} {_r(best['expectancy_r'])} (n={best['trades']}); "
                     f"worst: {worst['key']} {_r(worst['expectancy_r'])} (n={worst['trades']}).")
    recs = (data.get("recs") or {}).get("recommendations", [])
    if recs:
        lines.append("Open recommendations (plans under review): "
                     + "; ".join(r["title"] for r in recs[:4]) + ".")
    items = (data.get("digest") or {}).get("items", [])
    if items:
        lines.append("Today's news: " + " | ".join(
            (it.get("headline") or it.get("title") or "")[:80] for it in items[:3]) + ".")
    return "\n".join(lines)


def _fallback(agent_key: str, ctx: str) -> str:
    name = AGENTS[agent_key][0]
    return (f"⚠️ {name}'s AI brain is unreachable right now, so here's the raw status "
            f"instead:\n\n{ctx}")


def answer(question: str, agent: Optional[str] = None,
           data: Optional[dict] = None, news_analyzer=None) -> str:
    """Route (if needed) and answer as the chosen specialist. Gemini; fail-open."""
    if agent is None:
        agent, question = route(question)
    if agent not in AGENTS:
        agent = "lead"
    name, role = AGENTS[agent]
    ctx = build_context_text(data)
    if agent == "lead":
        ctx += "\n\nRecent changes we made:\n" + decisions.as_text()

    try:
        if news_analyzer is None:
            from src.config import config
            from src.models.news_analyzer import NewsAnalyzer
            if not config.GEMINI_API_KEY:
                return _fallback(agent, ctx)
            news_analyzer = NewsAnalyzer(config)
        news_analyzer._init_model()
        prompt = (
            f"{_BASE_RULES}\nYou are {name}, {role}\n\n"
            f"=== LIVE DESK DATA ===\n{ctx}\n=== END DATA ===\n\n"
            f"Owner's question: {question}\n\nYour answer (sign it as {name}):"
        )
        # Markets/News questions get live web search; everything else is grounded
        # purely in the desk data.
        if agent == "markets":
            resp = news_analyzer._generate(prompt)
        else:
            resp = news_analyzer._client.models.generate_content(
                model=news_analyzer._model_name, contents=prompt,
            )
        text = (resp.text or "").strip()
        return text or _fallback(agent, ctx)
    except Exception as exc:
        logger.warning(f"Concierge ({agent}) answer via AI failed: {exc}")
        return _fallback(agent, ctx)
