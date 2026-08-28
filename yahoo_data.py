"""
Yahoo Finance data fetcher — replaces IBKRConnector.
No broker, no login. Free delayed/near-realtime data via yfinance.

pip install yfinance
"""

import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger("yahoo_data")

# Map internal symbols -> Yahoo tickers.
# Gold/Platinum use FUTURES (GC=F / PL=F) because they have real volume;
# forex pairs (=X) have NO volume data on Yahoo.
SYMBOL_MAP = {
    "XAUUSD": "GC=F",      # Gold futures
    "XPTUSD": "PL=F",      # Platinum futures
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "INTC": "INTC",
    "GOOGL": "GOOGL",
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "CL": "CL=F",
}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase OHLCV column names and drop empty rows."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[keep].dropna(subset=["close"])
    return df


def fetch_15m(symbol: str) -> pd.DataFrame:
    """Fetch ~5 days of 15-minute bars."""
    ticker = SYMBOL_MAP.get(symbol, symbol)
    try:
        df = yf.Ticker(ticker).history(period="5d", interval="15m")
        return _normalize(df)
    except Exception as exc:
        logger.warning(f"15m fetch failed for {symbol} ({ticker}): {exc}")
        return pd.DataFrame()


def fetch_4h(symbol: str) -> pd.DataFrame:
    """Fetch 1h bars for ~60 days and resample to 4h (Yahoo has no native 4h)."""
    ticker = SYMBOL_MAP.get(symbol, symbol)
    try:
        df = yf.Ticker(ticker).history(period="60d", interval="1h")
        df = _normalize(df)
        if df.empty:
            return df
        df4h = df.resample("4h").agg(
            {"open": "first", "high": "max", "low": "min",
             "close": "last", "volume": "sum"}
        ).dropna(subset=["close"])
        return df4h
    except Exception as exc:
        logger.warning(f"4h fetch failed for {symbol} ({ticker}): {exc}")
        return pd.DataFrame()


def has_volume(df: pd.DataFrame) -> bool:
    """True if the symbol provides real volume (forex on Yahoo does not)."""
    if df.empty or "volume" not in df.columns:
        return False
    return float(df["volume"].tail(20).sum()) > 0
