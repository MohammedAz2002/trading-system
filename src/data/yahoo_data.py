"""Yahoo Finance data fetcher — signal-only mode, no broker needed."""

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger("yahoo_data")


class _YfinanceLogIntercept(logging.Handler):
    """yfinance reports fetch failures ("possibly delisted; no price data
    found", rate-limit warnings, etc.) through Python's stdlib `logging`
    module, not by raising — `yf.download()` just returns an empty frame.
    With no stdlib handler configured, those messages only reach the console
    via logging's "last resort" fallback: visible in a raw stdout capture
    (bot_run*.log) but never in our own rotated logs/signals.log, so a symbol
    silently going dark for hours was invisible to anyone not watching a live
    console. This forwards them into the same loguru sinks as everything
    else, right next to the "insufficient data" warning they cause."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = "WARNING"
        logger.opt(exception=record.exc_info).log(level, f"[yfinance] {record.getMessage()}")


logging.getLogger("yfinance").handlers = [_YfinanceLogIntercept()]
logging.getLogger("yfinance").propagate = False
logging.getLogger("yfinance").setLevel(logging.WARNING)

_YAHOO_MAP: dict[str, str] = {
    "XAUUSD": "GC=F",
    "XPTUSD": "PL=F",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "NZDUSD": "NZDUSD=X",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD",
    "XRPUSD": "XRP-USD",
    "BTC":    "BTC-USD",
    "ETH":    "ETH-USD",
    "SOL":    "SOL-USD",
    "XRP":    "XRP-USD",
    "CL":     "CL=F",
    "SI":     "SI=F",
    "NG":     "NG=F",
}


def _yahoo_ticker(symbol: str) -> str:
    return _YAHOO_MAP.get(symbol.upper(), symbol)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance columns to lowercase open/high/low/close/volume."""
    if df.empty:
        return df
    # yfinance >=0.2.40 may return MultiIndex: ('Open', 'TICKER')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).lower().replace(" ", "_") for c in df.columns]
    else:
        df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    if "adj_close" in df.columns and "close" not in df.columns:
        df = df.rename(columns={"adj_close": "close"})

    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    if not keep:
        return pd.DataFrame()
    df = df[keep].copy()
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df.dropna(subset=["close"])
    df["volume"] = df["volume"].fillna(0.0)
    return df


# 2026-08-24: failure rate spiked hard the week of 08-21 (up to ~400 "possibly
# delisted" errors/day, vs a prior worst-day baseline of ~370 — but now sustained
# daily rather than a one-off) — the vast majority of these are transient (a
# retried request routinely succeeds seconds later), not real delistings. A
# single-attempt fetch was turning a transient blip into a full cycle's worth of
# missing data for that symbol. Short, capped retries here cost nothing when
# Yahoo is healthy (no retry ever fires) and meaningfully cut the "insufficient
# data — skipped" rate when it isn't.
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 1.5


def _download_with_retry(ticker: str, **kwargs) -> pd.DataFrame:
    last_exc: Optional[Exception] = None
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            raw = yf.download(ticker, progress=False, auto_adjust=True, **kwargs)
            if raw is not None and not raw.empty:
                return raw
        except Exception as exc:
            last_exc = exc
        if attempt < _RETRY_ATTEMPTS:
            time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
    if last_exc is not None:
        raise last_exc
    return pd.DataFrame()


def fetch_15m(symbol: str, bars: int = 220) -> pd.DataFrame:
    """Fetch up to `bars` 15-minute bars via Yahoo Finance."""
    ticker = _yahoo_ticker(symbol)
    try:
        raw = _download_with_retry(ticker, period="60d", interval="15m")
        df = _normalise(raw)
        df = _fix_crypto_zero_volume(df, ticker)
        return df.tail(bars) if not df.empty else df
    except Exception as exc:
        logger.warning(f"{symbol} ({ticker}) 15m fetch failed: {exc}")
        return pd.DataFrame()


_CRYPTO_TICKERS = frozenset({"BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"})


def _fix_crypto_zero_volume(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Yahoo's free crypto feed genuinely returns literal 0 (not NaN/missing) for
    roughly half of BTC/ETH/SOL/XRP's hourly volume bars — confirmed 2026-07-22
    by inspecting yfinance's raw output directly: price data is continuous and
    sane, only volume drops out, in a random ~45-65% pattern per symbol. A real
    24/7 crypto market essentially never has zero trades in an hour, so a
    reported 0 here is Yahoo's reporting gap, not reality.

    Left uncorrected, this silently breaks every volume-weighted calculation for
    these 4 symbols: calculate_vwap_bands() (VWAPBounceStrategy) drops the fake-
    zero bars' price entirely from its volume-weighted average instead of
    weighting them at all, calculate_obv() (SmartMoneyFlowStrategy) adds/
    subtracts exactly 0 for those bars regardless of the real price move that
    happened, and has_volume()'s >50% nonzero threshold flips unpredictably
    cycle-to-cycle since real ratios sit right at that boundary — none of that
    is a strategy-logic bug, it's bad input data those strategies never signed
    up to distrust.

    Forward-filling the last known real volume is a defensible proxy (assume
    similar flow to the last real reading) — far more honest than trusting a
    literal 0, which we now know essentially never reflects reality here.
    Only applied to the 4 known-affected crypto tickers; every other asset
    class's volume reporting was confirmed reliable (96-100% nonzero) and is
    left untouched.
    """
    if ticker not in _CRYPTO_TICKERS or df.empty or "volume" not in df.columns:
        return df
    df = df.copy()
    df["volume"] = df["volume"].replace(0, np.nan).ffill().fillna(0.0)
    return df


def fetch_1h(symbol: str, bars: int = 500) -> pd.DataFrame:
    """Fetch 1-hour bars via Yahoo Finance.

    bars=500 keeps enough history for EMA-200 to warm up on all asset classes.
    Crypto is capped at ~60 days by yfinance for the 1H interval (~1440 bars —
    still comfortably more than any strategy's minimum bar requirement).

    2026-08-28: period was "730d" (the max Yahoo allows) for non-crypto,
    requesting ~17,500 hourly bars every single 15-min cycle even though only
    .tail(bars=500) of it is ever used. Reproduced live: this oversized request
    intermittently fails ("possibly delisted") on EURUSD/GBPUSD/USDJPY/GC=F
    purely from request size/rate-limiting, not real delisting — and the
    failure rate climbed steadily in bot_run*.log (48/day on 08-11 to 1688 in
    the 08-24..08-27 run), consistent with Yahoo increasingly throttling this
    exact pattern. 90d gives forex ~1500+ hourly bars and gold ~1900+ —
    comfortably above the 500 actually needed — while cutting the request
    ~8x, which should sharply cut the throttling this was causing.
    """
    ticker = _yahoo_ticker(symbol)
    period = "60d" if ticker in _CRYPTO_TICKERS else "90d"
    try:
        raw = _download_with_retry(ticker, period=period, interval="1h")
        df = _normalise(raw)
        df = _fix_crypto_zero_volume(df, ticker)
        return df.tail(bars) if not df.empty else df
    except Exception as exc:
        logger.warning(f"{symbol} ({ticker}) 1h fetch failed: {exc}")
        return pd.DataFrame()


def fetch_4h(symbol: str, bars: int = 500) -> pd.DataFrame:
    """Fetch 4-hour bars (resampled from 1H) via Yahoo Finance."""
    # Fetch generously more 1H bars than needed so the 4H resample has full
    # history — bars here is a 4H-bar budget, so ask for ~4x that in 1H terms.
    df = fetch_1h(symbol, bars=max(bars * 4, 500))
    if df.empty:
        return df
    df4 = df.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["close"])
    return df4.tail(bars)


def fetch_daily(symbol: str, bars: int = 300) -> pd.DataFrame:
    """Fetch up to `bars` daily bars via Yahoo Finance (2Y to cover EMA-200 warm-up)."""
    ticker = _yahoo_ticker(symbol)
    try:
        raw = _download_with_retry(ticker, period="2y", interval="1d")
        df = _normalise(raw)
        df = _fix_crypto_zero_volume(df, ticker)
        return df.tail(bars) if not df.empty else df
    except Exception as exc:
        logger.warning(f"{symbol} ({ticker}) daily fetch failed: {exc}")
        return pd.DataFrame()


def is_fresh(df: pd.DataFrame, max_minutes: int = 45) -> bool:
    """
    Return True when the most recent bar's timestamp is within max_minutes of now (UTC).
    Returns True (pass-through) when the index has no timezone info.
    """
    if df is None or df.empty:
        return False
    last_ts = df.index[-1]
    if last_ts.tzinfo is None:
        # Naive index — assume UTC, convert
        last_ts = last_ts.replace(tzinfo=timezone.utc)
    else:
        last_ts = last_ts.astimezone(timezone.utc)
    age = datetime.now(timezone.utc) - last_ts
    return age <= timedelta(minutes=max_minutes)


def has_volume(df: pd.DataFrame) -> bool:
    """True when the DataFrame has meaningful (non-zero) volume data."""
    if "volume" not in df.columns or df.empty:
        return False
    vol = df["volume"].fillna(0)
    return bool((vol > 0).sum() > len(vol) * 0.5)
