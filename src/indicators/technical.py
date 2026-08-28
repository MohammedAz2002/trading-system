"""
Technical indicator calculations.
All functions accept an OHLCV DataFrame and return it with new columns appended.
Column names follow the convention: indicator_period (e.g. ema_50, rsi_14).

DataFrame must have columns: open, high, low, close, volume (lowercase).
"""

import numpy as np
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_ohlcv(df: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("DataFrame is empty")


def _ensure_float(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

def calculate_ema(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """
    Exponential Moving Average.

    Adds column: ema_{period}

    Args:
        df: OHLCV DataFrame.
        period: Look-back window.

    Returns:
        DataFrame with ema_{period} column added.
    """
    _validate_ohlcv(df)
    if period < 1:
        raise ValueError(f"EMA period must be >= 1, got {period}")

    df = df.copy()
    col = f"ema_{period}"
    df[col] = df["close"].ewm(span=period, adjust=False, min_periods=period).mean()
    return df


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Relative Strength Index (Wilder smoothing).

    Adds column: rsi_{period}

    Args:
        df: OHLCV DataFrame.
        period: Look-back window (default 14).

    Returns:
        DataFrame with rsi_{period} column added.
    """
    _validate_ohlcv(df)
    df = df.copy()
    col = f"rsi_{period}"

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder smoothing (equivalent to EMA with alpha = 1/period)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df[col] = 100 - (100 / (1 + rs))
    df[col] = df[col].clip(0, 100)
    return df


# ---------------------------------------------------------------------------
# ADX
# ---------------------------------------------------------------------------

def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Average Directional Index (Wilder).

    Adds columns: adx_{period}, plus_di_{period}, minus_di_{period}

    Args:
        df: OHLCV DataFrame.
        period: Look-back window (default 14).

    Returns:
        DataFrame with ADX columns added.
    """
    _validate_ohlcv(df)
    df = df.copy()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Directional Movement
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm_s = pd.Series(plus_dm, index=df.index)
    minus_dm_s = pd.Series(minus_dm, index=df.index)

    # Smoothed (Wilder)
    atr_s = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di_s = 100 * (plus_dm_s.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_s)
    minus_di_s = 100 * (minus_dm_s.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_s)

    dx = (100 * (plus_di_s - minus_di_s).abs() / (plus_di_s + minus_di_s).replace(0, np.nan))
    adx_s = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    df[f"adx_{period}"] = adx_s
    df[f"plus_di_{period}"] = plus_di_s
    df[f"minus_di_{period}"] = minus_di_s
    return df


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

def calculate_bollinger_bands(
    df: pd.DataFrame, period: int = 20, std: float = 2.0
) -> pd.DataFrame:
    """
    Bollinger Bands.

    Adds columns: bb_upper_{period}, bb_middle_{period}, bb_lower_{period}, bb_width_{period}

    Args:
        df: OHLCV DataFrame.
        period: Rolling window (default 20).
        std: Standard deviation multiplier (default 2.0).

    Returns:
        DataFrame with Bollinger Band columns added.
    """
    _validate_ohlcv(df)
    df = df.copy()

    middle = df["close"].rolling(window=period, min_periods=period).mean()
    std_dev = df["close"].rolling(window=period, min_periods=period).std(ddof=0)

    df[f"bb_middle_{period}"] = middle
    df[f"bb_upper_{period}"] = middle + std * std_dev
    df[f"bb_lower_{period}"] = middle - std * std_dev
    df[f"bb_width_{period}"] = (df[f"bb_upper_{period}"] - df[f"bb_lower_{period}"]) / middle
    return df


# ---------------------------------------------------------------------------
# VWAP (rolling, not session-anchored)
# ---------------------------------------------------------------------------

def calculate_vwap_bands(df: pd.DataFrame, period: int = 20, band_mult: float = 2.0) -> pd.DataFrame:
    """
    Rolling volume-weighted average price + standard-deviation bands.

    This is a ROLLING-window VWAP, not a session-anchored one — Yahoo Finance
    data has no reliable session boundary for continuous futures/crypto/forex,
    so a true "reset at the open" VWAP isn't available here. A rolling VWAP is
    the closest continuous analogue and follows the same convention as every
    other indicator in this module.

    Adds columns: vwap_{period}, vwap_upper_{period}, vwap_lower_{period}

    Args:
        df: OHLCV DataFrame.
        period: Rolling window (default 20).
        band_mult: Standard deviation multiplier for the bands (default 2.0).

    Returns:
        DataFrame with VWAP + band columns added.
    """
    _validate_ohlcv(df)
    df = df.copy()

    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol = typical_price * df["volume"]

    vol_sum = df["volume"].rolling(window=period, min_periods=period).sum()
    vwap = tp_vol.rolling(window=period, min_periods=period).sum() / vol_sum.replace(0, np.nan)
    band_std = typical_price.rolling(window=period, min_periods=period).std(ddof=0)

    df[f"vwap_{period}"] = vwap
    df[f"vwap_upper_{period}"] = vwap + band_mult * band_std
    df[f"vwap_lower_{period}"] = vwap - band_mult * band_std
    return df


# ---------------------------------------------------------------------------
# Donchian Channels
# ---------------------------------------------------------------------------

def calculate_donchian_channels(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Donchian Channels (highest high / lowest low over N bars).

    Adds columns: dc_upper_{period}, dc_lower_{period}, dc_middle_{period}

    Args:
        df: OHLCV DataFrame.
        period: Look-back window (default 20).

    Returns:
        DataFrame with Donchian Channel columns added.
    """
    _validate_ohlcv(df)
    df = df.copy()

    upper = df["high"].rolling(window=period, min_periods=period).max()
    lower = df["low"].rolling(window=period, min_periods=period).min()

    df[f"dc_upper_{period}"] = upper
    df[f"dc_lower_{period}"] = lower
    df[f"dc_middle_{period}"] = (upper + lower) / 2
    return df


# ---------------------------------------------------------------------------
# ATR
# ---------------------------------------------------------------------------

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Average True Range (Wilder smoothing).

    Adds column: atr_{period}

    Args:
        df: OHLCV DataFrame.
        period: Look-back window (default 14).

    Returns:
        DataFrame with atr_{period} column added.
    """
    _validate_ohlcv(df)
    df = df.copy()

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    df[f"atr_{period}"] = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return df


# ---------------------------------------------------------------------------
# Volume Average
# ---------------------------------------------------------------------------

def calculate_volume_avg(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Simple rolling average of volume.

    Adds column: vol_avg_{period}

    Args:
        df: OHLCV DataFrame.
        period: Rolling window (default 20).

    Returns:
        DataFrame with vol_avg_{period} column added.
    """
    _validate_ohlcv(df)
    df = df.copy()
    df[f"vol_avg_{period}"] = df["volume"].rolling(window=period, min_periods=period).mean()
    return df


# ---------------------------------------------------------------------------
# On-Balance Volume (OBV)
# ---------------------------------------------------------------------------

def calculate_obv(df: pd.DataFrame) -> pd.DataFrame:
    """
    On-Balance Volume (OBV). Measures buying/selling pressure.

    Adds column: obv

    Args:
        df: OHLCV DataFrame.

    Returns:
        DataFrame with obv column added.
    """
    _validate_ohlcv(df)
    df = df.copy()
    
    obv = [0]
    for i in range(1, len(df)):
        if df['close'].iloc[i] > df['close'].iloc[i-1]:
            obv.append(obv[-1] + df['volume'].iloc[i])
        elif df['close'].iloc[i] < df['close'].iloc[i-1]:
            obv.append(obv[-1] - df['volume'].iloc[i])
        else:
            obv.append(obv[-1])
            
    df['obv'] = obv
    return df


# ---------------------------------------------------------------------------
# Swing High / Low (for Fibonacci)
# ---------------------------------------------------------------------------

def calculate_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    """
    MACD: macd_line, macd_signal, macd_hist.
    """
    _validate_ohlcv(df)
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False, min_periods=signal_period).mean()
    df["macd_line"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = macd_line - signal_line
    return df


def calculate_swing_high_low(df: pd.DataFrame, period: int = 50) -> pd.DataFrame:
    """
    Tracks local highs and lows over the last `N` periods.
    
    Adds columns: swing_high_{period}, swing_low_{period}
    
    Args:
        df: OHLCV DataFrame.
        period: Rolling window (default 50).
        
    Returns:
        DataFrame with swing_high and swing_low columns added.
    """
    _validate_ohlcv(df)
    df = df.copy()
    
    df[f"swing_high_{period}"] = df["high"].rolling(window=period, min_periods=period).max()
    df[f"swing_low_{period}"] = df["low"].rolling(window=period, min_periods=period).min()
    return df


# ---------------------------------------------------------------------------
# Convenience: apply all indicators at once
# ---------------------------------------------------------------------------

def apply_all_indicators(
    df: pd.DataFrame,
    ema_periods: list[int] = (9, 21, 50, 200),
    rsi_period: int = 14,
    adx_period: int = 14,
    bb_period: int = 20,
    bb_std: float = 2.0,
    dc_period: int = 20,
    atr_period: int = 14,
    vol_avg_period: int = 20,
    swing_period: int = 50,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """
    Apply all indicators in one call. Returns a single enriched DataFrame.
    """
    for p in ema_periods:
        df = calculate_ema(df, p)
    df = calculate_rsi(df, rsi_period)
    df = calculate_adx(df, adx_period)
    df = calculate_bollinger_bands(df, bb_period, bb_std)
    df = calculate_donchian_channels(df, dc_period)
    df = calculate_atr(df, atr_period)
    df = calculate_volume_avg(df, vol_avg_period)
    df = calculate_obv(df)
    df = calculate_swing_high_low(df, swing_period)
    df = calculate_macd(df, macd_fast, macd_slow, macd_signal)
    return df
