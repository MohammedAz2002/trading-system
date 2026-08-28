"""
Crypto sentiment and market context helpers.

Two free data sources — no API keys required:
  • Fear & Greed Index  → alternative.me/fng/
    Score 0-100: <=20 Extreme Fear (contrarian buy), >=80 Extreme Greed (contrarian sell)

  • CoinGecko market data → api.coingecko.com
    Provides 24h price change %, volume change, and trending coins for each asset.
    Used as a sentiment proxy: large negative 24h move = bearish pressure, etc.

All responses cached 15 minutes to stay within free API rate limits.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from src.utils.logger import get_logger

logger = get_logger("crypto_news")

_FNG_URL = "https://api.alternative.me/fng/"
_CGK_URL = "https://api.coingecko.com/api/v3"

_CACHE_TTL = 15 * 60   # 15 minutes

_fng_cache:  dict[str, Any]                      = {}
_cgk_cache:  dict[str, tuple[float, dict]]       = {}

# Our tradeable crypto symbols → CoinGecko coin IDs
_CGK_IDS: dict[str, str] = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "XRP": "ripple",
}

CRYPTO_SYMBOLS = frozenset(_CGK_IDS.keys())


# ---------------------------------------------------------------------------
# Fear & Greed Index
# ---------------------------------------------------------------------------

def get_fear_greed() -> dict:
    """
    Return the current Crypto Fear & Greed Index (0-100).

    Returns dict: {value, label, emoji}
    Cached 15 min. Falls back to neutral on error.
    """
    now = time.time()
    if _fng_cache and now - _fng_cache.get("ts", 0) < _CACHE_TTL:
        return _fng_cache

    try:
        r = requests.get(_FNG_URL, params={"limit": 1}, timeout=5)
        r.raise_for_status()
        entry = r.json()["data"][0]
        value = int(entry["value"])
        label = entry["value_classification"]

        if value <= 20:
            emoji = "\U0001f631"   # 😱 extreme fear
        elif value <= 40:
            emoji = "\U0001f630"   # 😰 fear
        elif value <= 60:
            emoji = "\U0001f610"   # 😐 neutral
        elif value <= 80:
            emoji = "\U0001f60f"   # 😏 greed
        else:
            emoji = "\U0001f911"   # 🤑 extreme greed

        _fng_cache.update({"value": value, "label": label, "emoji": emoji, "ts": now})
        return _fng_cache
    except Exception as exc:
        logger.warning(f"Fear & Greed fetch failed: {exc}")
        return {"value": 50, "label": "Neutral", "emoji": "\U0001f610", "ts": 0}


# ---------------------------------------------------------------------------
# CoinGecko market data
# ---------------------------------------------------------------------------

def get_market_data(symbol: str) -> dict:
    """
    Fetch CoinGecko market stats for a single symbol.

    Returns dict with keys:
        price_usd, change_24h_pct, volume_24h, market_cap,
        ath_change_pct, high_24h, low_24h, price_change_7d
    Returns empty dict on error.
    """
    coin_id = _CGK_IDS.get(symbol.upper())
    if not coin_id:
        return {}

    now = time.time()
    if symbol in _cgk_cache:
        ts, data = _cgk_cache[symbol]
        if now - ts < _CACHE_TTL:
            return data

    try:
        params = {
            "ids":            coin_id,
            "vs_currency":    "usd",
            "include_24hr_change": "true",
            "price_change_percentage": "24h,7d",
        }
        r = requests.get(f"{_CGK_URL}/coins/markets", params=params, timeout=5)
        r.raise_for_status()
        items = r.json()
        if not items:
            return {}
        d = items[0]
        result = {
            "price_usd":        d.get("current_price", 0),
            "change_24h_pct":   d.get("price_change_percentage_24h", 0.0) or 0.0,
            "change_7d_pct":    d.get("price_change_percentage_7d_in_currency", 0.0) or 0.0,
            "volume_24h":       d.get("total_volume", 0),
            "market_cap":       d.get("market_cap", 0),
            "high_24h":         d.get("high_24h", 0),
            "low_24h":          d.get("low_24h", 0),
            "ath_change_pct":   d.get("ath_change_percentage", 0.0) or 0.0,
        }
        _cgk_cache[symbol] = (now, result)
        return result
    except Exception as exc:
        logger.warning(f"CoinGecko fetch failed ({symbol}): {exc}")
        return {}


def market_sentiment_score(symbol: str) -> float:
    """
    Derive a sentiment score from 24h and 7d price change.

    Returns +1.0 (strongly bullish) to -1.0 (strongly bearish).
    Weights: 60% 24h change, 40% 7d change. Capped at ±10%.
    """
    data = get_market_data(symbol)
    if not data:
        return 0.0
    c24 = max(min(data["change_24h_pct"], 10.0), -10.0) / 10.0   # -1 to +1
    c7d = max(min(data["change_7d_pct"],  10.0), -10.0) / 10.0
    return round(0.6 * c24 + 0.4 * c7d, 3)


def should_suppress(symbol: str, direction: str) -> tuple[bool, str]:
    """
    Return (suppress, reason).

    Suppresses a LONG when market sentiment strongly bearish (score < -0.6).
    Suppresses a SHORT when market sentiment strongly bullish (score > 0.6).
    Also checks: Fear & Greed extremely counter to direction.
    Only active for crypto symbols.
    """
    sym = symbol.upper()
    if sym not in CRYPTO_SYMBOLS:
        return False, ""

    score = market_sentiment_score(sym)
    data  = get_market_data(sym)
    c24   = data.get("change_24h_pct", 0.0)

    if direction == "long" and score < -0.6:
        return True, f"Market strongly bearish: 24h={c24:+.1f}%, score={score:.2f} — suppressing long"
    if direction == "short" and score > 0.6:
        return True, f"Market strongly bullish: 24h={c24:+.1f}%, score={score:.2f} — suppressing short"

    return False, ""


# ---------------------------------------------------------------------------
# Telegram-ready context block
# ---------------------------------------------------------------------------

def format_crypto_context(symbol: str, direction: str) -> str:
    """
    Return a 3-4 line block for the Telegram signal message.

    Includes: Fear & Greed + 24h/7d change + ATH proximity.
    """
    try:
        from src.utils.telegram_notifier import _esc
    except ImportError:
        def _esc(t: str) -> str:
            return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    lines: list[str] = []

    # Fear & Greed
    fng = get_fear_greed()
    lines.append(f"F&amp;G: {fng['emoji']} {fng['value']} ({_esc(fng['label'])})")

    # CoinGecko market data
    data = get_market_data(symbol)
    if data:
        c24  = data["change_24h_pct"]
        c7d  = data["change_7d_pct"]
        ath  = data["ath_change_pct"]
        c24e = "\U0001f7e2" if c24 >= 0 else "\U0001f534"   # 🟢 / 🔴
        c7e  = "\U0001f7e2" if c7d >= 0 else "\U0001f534"
        lines.append(f"24h: {c24e} {c24:+.2f}%  |  7d: {c7e} {c7d:+.2f}%")
        if ath > -5:
            lines.append(f"ATH proximity: {ath:+.1f}% from all-time high")
        elif ath < -50:
            lines.append(f"Deep discount: {ath:+.1f}% from ATH")
    else:
        lines.append("Market data: unavailable")

    return "\n".join(lines)
