"""
Telegram notifier — sends signal messages to your chat/channel.

Setup:
  1. Talk to @BotFather in Telegram -> /newbot -> copy the token.
  2. Send any message to your bot, then open:
     https://api.telegram.org/bot<TOKEN>/getUpdates
     and copy your "chat":{"id": ...} number.
  3. Set environment variables:
     TELEGRAM_BOT_TOKEN=...
     TELEGRAM_CHAT_ID=...

pip install requests
"""

import os
import time

import requests

from src.utils.logger import get_logger

logger = get_logger("telegram")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def send(text: str, retries: int = 3) -> bool:
    """Send a message. Returns True on success. Never raises."""
    if not BOT_TOKEN or not CHAT_ID:
        logger.error("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set!")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"}

    for attempt in range(1, retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=10)
            if r.status_code == 200:
                return True
            logger.warning(f"Telegram HTTP {r.status_code}: {r.text[:200]}")
        except Exception as exc:
            logger.warning(f"Telegram send failed (try {attempt}/{retries}): {exc}")
        time.sleep(2 * attempt)
    return False


def format_signal(strategy: str, symbol: str, direction: str,
                  entry: float, sl: float, tp: float, reason: str) -> str:
    """Pretty HTML message for a trade signal."""
    arrow = "🟢 LONG" if direction == "long" else "🔴 SHORT"
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    rr = f"{reward / risk:.1f}" if risk > 0 else "?"
    return (
        f"<b>{arrow} — {symbol}</b>\n"
        f"Strategy: {strategy}\n"
        f"Entry: <code>{entry:.4f}</code>\n"
        f"Stop:  <code>{sl:.4f}</code>\n"
        f"Target: <code>{tp:.4f}</code>  (R:R ≈ 1:{rr})\n"
        f"— {reason}\n"
        f"<i>⚠️ Signal only — you decide. Not financial advice.</i>"
    )
