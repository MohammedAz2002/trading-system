"""
Concierge bot (#6, process) — the two-way Telegram listener.

Long-polls Telegram for messages from the owner and answers them via the
Concierge agent (src/agents/concierge.py), grounded in the desk's live data.
Only the configured TELEGRAM_CHAT_ID is ever answered — messages from anyone
else are ignored, so the bot can't be queried by strangers.

It is the only process that reads from Telegram; the engine/dashboard only send.
Run under the supervisor (it's registered as a managed child), or standalone:
    python -m src.concierge_bot
"""

from __future__ import annotations

import time

from src.agents import concierge, desk, roundtable
from src.utils import telegram_notifier as tg
from src.utils.logger import get_logger, setup_logging

logger = get_logger("concierge_bot")

_HELP = (
    "👋 <b>Your trading desk — ask the team.</b>\n"
    "Just message me normally, or address someone by name:\n\n"
    "• <b>Alex</b> (lead) — <i>Alex, what did we change / what's planned?</i>\n"
    "• <b>Maya</b> (performance) — <i>Maya, how are we doing this week?</i>\n"
    "• <b>Sam</b> (risk) — <i>Sam, what's open and our risk?</i>\n"
    "• <b>Quinn</b> (strategy) — <i>Quinn, what should we improve?</i>\n"
    "• <b>Nova</b> (markets &amp; news, live search) — <i>Nova, what about Nvidia?</i>\n\n"
    "No name = Alex answers.\n"
    "Commands: /brief (full briefing now), /huddle (the team discusses it together), /help."
)


def _handle(text: str) -> str:
    cmd = text.strip().lower()
    if cmd in ("/start", "/help", "help"):
        return _HELP
    if cmd in ("/brief", "/briefing", "brief"):
        b = desk.run_daily(notify=False)
        return desk.render_telegram(b) if b else "Couldn't build the briefing right now."
    if cmd.startswith(("/huddle", "/discuss", "huddle")):
        # Optional topic after the command, e.g. "/huddle are we too exposed?"
        topic = text.split(maxsplit=1)[1].strip() if len(text.split(maxsplit=1)) > 1 else None
        result = roundtable.discuss(topic) if topic else roundtable.discuss()
        return roundtable.render_telegram(result)
    return concierge.answer(text)


def _initial_offset() -> int:
    """Skip any backlog so a restart doesn't replay old messages — answer only
    messages that arrive from now on."""
    updates = tg.get_updates(offset=0, timeout=0)
    if updates:
        return updates[-1]["update_id"] + 1
    return 0


def main() -> None:
    from src.utils.single_instance import acquire_or_exit
    acquire_or_exit("concierge_bot")
    setup_logging(level="INFO", log_file="logs/concierge.log")

    if not tg.BOT_TOKEN or not tg.CHAT_ID:
        logger.error("Telegram token/chat id not set — concierge bot cannot run.")
        return

    offset = _initial_offset()
    logger.info(f"Concierge bot listening (offset={offset}).")

    while True:
        try:
            updates = tg.get_updates(offset=offset, timeout=25)
            for up in updates:
                offset = up["update_id"] + 1
                msg = up.get("message") or up.get("edited_message") or {}
                chat_id = str((msg.get("chat") or {}).get("id", ""))
                text = (msg.get("text") or "").strip()
                if not text:
                    continue
                if chat_id != str(tg.CHAT_ID):
                    logger.warning(f"Ignoring message from unauthorized chat {chat_id}")
                    continue
                logger.info(f"Q: {text[:120]}")
                try:
                    reply = _handle(text)
                except Exception as exc:
                    logger.error(f"Handling failed: {exc}", exc_info=True)
                    reply = "Something went wrong answering that — try again in a moment."
                tg.send(reply)
        except Exception as exc:
            logger.error(f"Concierge loop error: {exc}", exc_info=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
