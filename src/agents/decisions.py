"""
Decisions log — the desk's record of notable changes already applied, so the
Leader (Alex) can answer "what did we change?" / "what's the plan?" truthfully
instead of guessing. Newest last. Keep entries short and factual; append a new
line whenever a real change ships. "Plans" (not-yet-applied ideas) come from the
Optimizer's live recommendations, not from here.
"""

from __future__ import annotations

# date (UTC), what changed, why — plain language the owner would recognise.
DECISIONS = [
    {"date": "2026-12-19",
     "change": "Moved the bot to 24/7 cloud hosting (Railway) with permanent storage and a seeded trade history.",
     "why": "So it runs with the PC off, and starts with real history instead of a dead empty database."},
    {"date": "2026-12-18",
     "change": "Dropped XAUUSD (gold) from the watched markets.",
     "why": "Backtest showed it was the single biggest loser (about -0.06R per trade over 302 trades)."},
    {"date": "2026-12-18",
     "change": "Restricted the LiquiditySweep_Wide strategy to BTC, EUR/USD and GBP/USD (removed XRP, ETH, USD/JPY).",
     "why": "It was clearly losing on those three markets."},
    {"date": "2026-12-18",
     "change": "Added a backtest engine and a Tracker / Reporter / Optimizer team of agents.",
     "why": "To measure real edge, report it, and propose improvements (recommend-only)."},
    {"date": "2026-12-21",
     "change": "Added the daily Desk Briefing and merged ~16 separate warning messages into one.",
     "why": "To cut Telegram noise so real signals are easy to see."},
    {"date": "2026-12-21",
     "change": "Added two-way chat: you can message the bot and ask each specialist agent directly.",
     "why": "You wanted to talk to the team (Leader, Performance, Risk, Strategy, Markets) by role."},
]


def recent(n: int = 8) -> list:
    return DECISIONS[-n:]


def as_text(n: int = 8) -> str:
    return "\n".join(f"- {d['date']}: {d['change']} ({d['why']})" for d in recent(n))
