"""Telegram notifier — sends signal messages to your Telegram chat."""

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Explicitly load .env so this module works even when imported before src.config
_ROOT = Path(__file__).parent.parent.parent
load_dotenv(_ROOT / ".env")

from src.utils.logger import get_logger

logger = get_logger("telegram")

BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")


def send(text: str, retries: int = 3) -> bool:
    """Send a message to Telegram. Returns True on success. Never raises."""
    if not BOT_TOKEN or not CHAT_ID:
        logger.error("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set in .env")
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
            logger.warning(f"Telegram send failed (attempt {attempt}/{retries}): {exc}")
        time.sleep(2 * attempt)
    return False


def _esc(text: str) -> str:
    """Escape HTML special chars so Telegram doesn't reject the message."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_signal(
    strategy: str, symbol: str, direction: str,
    entry: float, sl: float, tp: float, reason: str,
) -> str:
    """Format a trade signal as an HTML Telegram message."""
    arrow = "🟢 LONG" if direction == "long" else "🔴 SHORT"
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    rr = f"{reward / risk:.1f}" if risk > 0 else "?"
    return (
        f"<b>{arrow} — {_esc(symbol)}</b>\n"
        f"Strategy: {_esc(strategy)}\n"
        f"Entry:  <code>{entry:.4f}</code>\n"
        f"Stop:   <code>{sl:.4f}</code>\n"
        f"Target: <code>{tp:.4f}</code>  (R:R ≈ 1:{rr})\n"
        f"— {_esc(reason)}\n"
        f"<i>⚠️ Signal only — you decide. Not financial advice.</i>"
    )
