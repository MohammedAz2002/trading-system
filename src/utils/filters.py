"""
Trading filters — stateless helpers applied before/after signal generation.
Each method returns a bool or value; never raises.
"""

import re
from datetime import datetime, time, timedelta, timezone
from typing import Optional

import pandas as pd
import pytz

from src.utils.logger import get_logger

logger = get_logger("filters")

_ET = pytz.timezone("America/New_York")

# Asset-class membership sets (checked in order inside check_trading_session)
_CRYPTO_SYMBOLS = frozenset({
    "BTC", "ETH", "SOL", "XRP",
    "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD",
    "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD",
})
_FOREX_SYMBOLS  = frozenset({
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
    "XAUUSD", "XAGUSD", "XPTUSD", "CL", "NG", "SI",
})


class TradingFilters:
    """Stateless filter collection."""

    # ------------------------------------------------------------------
    # Session filter
    # ------------------------------------------------------------------

    @staticmethod
    def is_safe_trading_window() -> bool:
        """
        Return True only during the 'safe' US equity session window.

        Safe window: 10:00–15:30 ET (avoids open/close volatility).
        Uses UTC and applies a fixed UTC-5 offset (acceptable for a paper
        system; a production system should use pytz/zoneinfo for DST).
        """
        now_utc = datetime.now(timezone.utc)
        hour_et = (now_utc.hour - 5) % 24
        minute_et = now_utc.minute
        minutes_since_midnight = hour_et * 60 + minute_et

        safe_start = 10 * 60        # 10:00 ET
        safe_end   = 15 * 60 + 30  # 15:30 ET

        in_window = safe_start <= minutes_since_midnight <= safe_end
        if not in_window:
            logger.debug(
                f"Session filter: {hour_et:02d}:{minute_et:02d} ET is outside "
                f"safe window 10:00–15:30"
            )
        return in_window

    # ------------------------------------------------------------------
    # Per-symbol session filter
    # ------------------------------------------------------------------

    @staticmethod
    def check_trading_session(symbol: str) -> dict:
        """
        Return whether trading is currently allowed for the given symbol,
        with the reason and a market-status label.

        Return schema:
            {
                "allowed":       bool,
                "reason":        str,
                "market_status": "open" | "closed" | "pre-market"
                                 | "after-hours" | "open-volatile",
            }

        Asset classes:
          • Crypto (BTC, ETH …)  — 24/7, always open
          • Forex / precious metals — 24/5; closed Saturday,
                                      Sunday before 17:00 ET
          • Everything else        — US equity safe window
                                     10:00–15:30 ET, Mon–Fri
        """
        now_et  = datetime.now(timezone.utc).astimezone(_ET)
        weekday = now_et.weekday()          # 0=Mon … 6=Sun
        cur     = time(now_et.hour, now_et.minute)
        et_str  = now_et.strftime("%H:%M")

        # ---- Crypto: always open ----
        if symbol in _CRYPTO_SYMBOLS:
            return {"allowed": True, "reason": "Crypto markets open 24/7",
                    "market_status": "open"}

        # ---- Forex / precious metals: 24/5 ----
        if symbol in _FOREX_SYMBOLS:
            if weekday == 5:        # Saturday
                return {"allowed": False, "reason": "Forex closed Saturday",
                        "market_status": "closed"}
            if weekday == 6 and cur < time(17, 0):   # Sunday before 17:00 ET
                return {"allowed": False,
                        "reason": "Forex opens Sunday 17:00 ET",
                        "market_status": "closed"}
            return {"allowed": True, "reason": f"Forex open ({et_str} ET)",
                    "market_status": "open"}

        # ---- Stocks / ETFs / Commodities: US equity session ----
        if weekday >= 5:
            day = "Saturday" if weekday == 5 else "Sunday"
            return {"allowed": False, "reason": f"US markets closed ({day})",
                    "market_status": "closed"}

        market_open  = time(9,  30)
        market_close = time(16,  0)
        safe_start   = time(9,  40)   # Skip first 10 min of open
        safe_end     = time(15, 50)   # Skip last 10 min before close

        if cur < market_open:
            return {"allowed": False,
                    "reason": f"Pre-market ({et_str} ET, opens 09:30)",
                    "market_status": "pre-market"}

        if cur > market_close:
            return {"allowed": False,
                    "reason": f"After-hours ({et_str} ET, closed 16:00)",
                    "market_status": "after-hours"}

        if cur < safe_start:
            return {"allowed": False,
                    "reason": f"Avoiding open volatility (09:30–09:40 ET)",
                    "market_status": "open-volatile"}

        if cur > safe_end:
            return {"allowed": False,
                    "reason": f"Avoiding close volatility (15:50–16:00 ET)",
                    "market_status": "open-volatile"}

        return {"allowed": True,
                "reason": f"Safe trading window ({et_str} ET)",
                "market_status": "open"}

    # ------------------------------------------------------------------
    # Forex session quality
    # ------------------------------------------------------------------

    @staticmethod
    def forex_session_quality(symbol: str) -> dict:
        """
        Return session quality for a symbol.

        Returns:
            {"quality": "optimal"|"normal"|"off-peak", "session": str, "reason": str}

        Crypto (BTC/ETH/SOL/XRP) trades 24/7 → always "normal" (no weekend penalty).
        Forex/metals/futures: off-peak on weekends and outside London/NY hours.

        Session windows (UTC) for forex:
          Optimal  : London 08:00–12:00 | NY 13:00–17:00
          Normal   : Pre-London 06:00–08:00 | Post-NY 17:00–20:00
          Off-peak : Asian/overnight (20:00–06:00 UTC) or weekend
        """
        _CRYPTO = frozenset({"BTC", "ETH", "SOL", "XRP",
                              "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD"})
        if symbol.upper() in _CRYPTO:
            return {
                "quality": "normal",
                "session": "Crypto 24/7",
                "reason": "Crypto markets trade around the clock",
            }

        now_utc = datetime.now(timezone.utc)
        weekday = now_utc.weekday()   # 0=Mon … 6=Sun
        h = now_utc.hour
        m = now_utc.minute
        minutes = h * 60 + m

        if weekday >= 5:
            return {
                "quality": "off-peak",
                "session": "Weekend",
                "reason": "Forex markets closed / low liquidity on weekends",
            }

        # London: 08:00–12:00 UTC
        if 8 * 60 <= minutes < 12 * 60:
            return {
                "quality": "optimal",
                "session": "London",
                "reason": f"London session ({h:02d}:{m:02d} UTC) — peak liquidity",
            }

        # NY overlap / NY active: 13:00–17:00 UTC
        if 13 * 60 <= minutes < 17 * 60:
            return {
                "quality": "optimal",
                "session": "New York",
                "reason": f"NY session ({h:02d}:{m:02d} UTC) — peak liquidity",
            }

        # Pre-London: 06:00–08:00 UTC
        if 6 * 60 <= minutes < 8 * 60:
            return {
                "quality": "normal",
                "session": "Pre-London",
                "reason": f"Pre-London ({h:02d}:{m:02d} UTC) — moderate liquidity",
            }

        # Post-overlap NY: 17:00–20:00 UTC
        if 17 * 60 <= minutes < 20 * 60:
            return {
                "quality": "normal",
                "session": "Post-NY",
                "reason": f"Post-NY ({h:02d}:{m:02d} UTC) — moderate liquidity",
            }

        # London–NY gap: 12:00–13:00 UTC
        if 12 * 60 <= minutes < 13 * 60:
            return {
                "quality": "normal",
                "session": "London-NY gap",
                "reason": f"London-NY gap ({h:02d}:{m:02d} UTC) — moderate liquidity",
            }

        return {
            "quality": "off-peak",
            "session": "Asian/Overnight",
            "reason": f"Asian/overnight session ({h:02d}:{m:02d} UTC) — low liquidity",
        }

    # ------------------------------------------------------------------
    # News blackout filter
    # ------------------------------------------------------------------

    @staticmethod
    def check_news_blackout(symbol: str, news_context: dict) -> dict:
        """
        Block trading 30 minutes before and after each high-impact event
        that affects the given symbol.

        Args:
            symbol:       Asset symbol.
            news_context: Dict with keys: high_impact_events, event_times_utc,
                          affected_assets, risk_level.  Compatible with both
                          the _news_cache dict in web_api and a manually built
                          dict from NewsContext in main.

        Returns:
            {"allowed": bool, "reason": str, "next_event": str | None}
        """
        if not news_context or not news_context.get("high_impact_events"):
            return {"allowed": True,
                    "reason": "No high-impact events today",
                    "next_event": None}

        affected_assets = news_context.get("affected_assets", [])

        # Determine whether this symbol is affected
        symbol_affected = False
        for asset in affected_assets:
            if symbol == asset:
                symbol_affected = True
                break
            # Substring match handles "USD" → EURUSD, GBPUSD, etc.
            if asset in symbol:
                symbol_affected = True
                break
            # Metals correlation: XAUUSD event affects XAGUSD too
            if asset == "XAUUSD" and symbol == "XAGUSD":
                symbol_affected = True
                break

        if not symbol_affected:
            return {"allowed": True,
                    "reason": f"{symbol} not affected by today's events",
                    "next_event": None}

        event_times_utc = news_context.get("event_times_utc", [])
        if not event_times_utc:
            return {"allowed": True,
                    "reason": "Event times not specified",
                    "next_event": None}

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC for comparison

        for event_str in event_times_utc:
            try:
                start_str = event_str.split("-")[0].strip()
                # Gemini doesn't always stick to plain "HH:MM" — sometimes it adds
                # a trailing annotation like "00:00 (July 20)". Match just the
                # leading HH:MM and ignore anything after it instead of failing.
                match = re.match(r"(\d{1,2}):(\d{2})", start_str)
                if not match:
                    raise ValueError(f"no HH:MM found in '{start_str}'")
                hh, mm = int(match.group(1)), int(match.group(2))
                event_dt = now_utc.replace(hour=hh, minute=mm, second=0, microsecond=0)

                blackout_start = event_dt - timedelta(minutes=30)
                blackout_end   = event_dt + timedelta(minutes=30)

                if blackout_start <= now_utc <= blackout_end:
                    mins_to = int((event_dt - now_utc).total_seconds() / 60)
                    if mins_to > 0:
                        return {"allowed": False,
                                "reason": (f"News blackout: {news_context.get('risk_level','HIGH').upper()}"
                                           f" event in {mins_to}m"),
                                "next_event": f"{mins_to}m"}
                    else:
                        return {"allowed": False,
                                "reason": (f"News blackout: {news_context.get('risk_level','HIGH').upper()}"
                                           f" event ongoing"),
                                "next_event": "now"}
            except Exception as exc:
                logger.warning(f"Could not parse event time '{event_str}': {exc}")
                continue

        return {"allowed": True,
                "reason": "Outside all news blackout windows",
                "next_event": None}

    # ------------------------------------------------------------------
    # News position-size multiplier
    # ------------------------------------------------------------------

    @staticmethod
    def get_news_position_multiplier(news_context: dict) -> dict:
        """
        Return a position-size multiplier based on today's news risk level.

        Returns:
            {"multiplier": float, "risk_level": str, "reason": str}
        """
        if not news_context:
            return {"multiplier": 1.0, "risk_level": "low",
                    "reason": "No news context — using full size"}

        risk = news_context.get("risk_level", "low").lower()
        if risk == "high":
            return {"multiplier": 0.5,  "risk_level": "high",
                    "reason": "High-impact news day — reducing size 50%"}
        if risk == "medium":
            return {"multiplier": 0.75, "risk_level": "medium",
                    "reason": "Medium-impact news day — reducing size 25%"}
        return {"multiplier": 1.0, "risk_level": "low",
                "reason": "Low-risk news day — full size"}

    # ------------------------------------------------------------------
    # Trailing stop
    # ------------------------------------------------------------------

    @staticmethod
    def trailing_stop(
        entry_price: float,
        current_price: float,
        original_stop: float,
        atr: float,
    ) -> float:
        """
        Move stop to break-even once profit exceeds 2×ATR.

        Args:
            entry_price:   Original fill price.
            current_price: Latest close.
            original_stop: Current stop-loss price.
            atr:           Latest ATR value.

        Returns:
            Updated stop-loss price (never lower than original_stop).
        """
        profit = current_price - entry_price
        if profit >= 2 * atr:
            new_stop = max(original_stop, entry_price)
            if new_stop > original_stop:
                logger.info(
                    f"Trailing stop: moved to break-even {new_stop:.4f} "
                    f"(profit={profit:.4f}, 2×ATR={2*atr:.4f})"
                )
            return new_stop
        return original_stop

    # ------------------------------------------------------------------
    # Correlation filter
    # ------------------------------------------------------------------

    @staticmethod
    def filter_correlated(
        candidates: list[str],
        price_data: dict[str, Optional[pd.DataFrame]],
        threshold: float = 0.90,
    ) -> list[str]:
        """
        Remove symbols that are highly correlated (> threshold) with an
        already-accepted symbol, keeping only one per correlated cluster.

        Args:
            candidates:  Ordered list of symbols to evaluate.
            price_data:  Dict mapping symbol → 15m DataFrame (or None).
            threshold:   Pearson correlation threshold (0–1).

        Returns:
            Filtered list of symbols.
        """
        closes: dict[str, pd.Series] = {}
        for sym in candidates:
            df = price_data.get(sym)
            if df is not None and not df.empty and "close" in df.columns:
                closes[sym] = df["close"].reset_index(drop=True)

        if len(closes) < 2:
            return candidates

        accepted: list[str] = []
        for sym in candidates:
            if sym not in closes:
                accepted.append(sym)
                continue
            too_correlated = False
            for acc in accepted:
                if acc not in closes:
                    continue
                s1, s2 = closes[sym], closes[acc]
                min_len = min(len(s1), len(s2))
                if min_len < 10:
                    continue
                corr = abs(s1.iloc[-min_len:].corr(s2.iloc[-min_len:]))
                if corr > threshold:
                    logger.debug(
                        f"Correlation filter: {sym} dropped "
                        f"(corr={corr:.2f} with {acc})"
                    )
                    too_correlated = True
                    break
            if not too_correlated:
                accepted.append(sym)

        if len(accepted) < len(candidates):
            logger.info(
                f"Correlation filter: {len(candidates)} → {len(accepted)} symbols retained"
            )
        return accepted
