"""
Smart-money / price-action structure helpers built on plain OHLCV candles.

No order book or tick feed is available (Yahoo Finance candles only), so these are
volume/price-derived proxies for institutional concepts rather than literal footprint
data:
  - swing points        -> fractal highs/lows
  - BOS / CHoCH          -> break of structure (continuation) vs change of character
                            (first opposite-direction break = reversal warning)
  - liquidity sweep      -> wick pierces beyond a recent swing point and closes back
                            inside it (stop-hunt)
  - fair value gap (FVG) -> 3-candle imbalance, used to refine entries/stops
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Swing points
# ---------------------------------------------------------------------------

@dataclass
class SwingPoint:
    index: int    # positional index into the DataFrame
    price: float
    kind: str     # "high" | "low"


def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> list[SwingPoint]:
    """
    Fractal swing highs/lows: bar i is a swing high if its high is the max of the
    window [i-lookback, i+lookback], and a swing low if its low is the min of that
    window. Only bars with a full window on both sides qualify — the most recent
    `lookback` bars can't be confirmed yet.

    Returns swing points in chronological order.
    """
    n = len(df)
    swings: list[SwingPoint] = []
    if n < (2 * lookback + 1):
        return swings

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    for i in range(lookback, n - lookback):
        window_high = highs[i - lookback: i + lookback + 1]
        window_low = lows[i - lookback: i + lookback + 1]
        if highs[i] == window_high.max():
            swings.append(SwingPoint(index=i, price=float(highs[i]), kind="high"))
        if lows[i] == window_low.min():
            swings.append(SwingPoint(index=i, price=float(lows[i]), kind="low"))
    return swings


# ---------------------------------------------------------------------------
# Break of structure / change of character
# ---------------------------------------------------------------------------

@dataclass
class StructureEvent:
    index: int
    kind: str         # "BOS" | "CHoCH"
    direction: str     # "long" | "short"
    level: float        # the swing price that was broken
    close: float


def detect_bos_choch(df: pd.DataFrame, swings: list[SwingPoint]) -> Optional[StructureEvent]:
    """
    Check whether the most recent bar broke structure relative to the last confirmed
    opposite-type swing point.

    - Bullish break: close crosses above the last swing high on this bar.
    - Bearish break: close crosses below the last swing low on this bar.
    - Classified CHoCH (change of character) when the prevailing short-term trend
      (from the last two swing highs / two swing lows) was in the opposite direction —
      i.e. this is the first break against the trend. Otherwise BOS (continuation).

    Returns None if there's no fresh break on the last bar.
    """
    if len(df) < 2 or not swings:
        return None

    last_idx = len(df) - 1
    close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2])

    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    if not highs or not lows:
        return None

    last_high = highs[-1]
    last_low = lows[-1]

    trend = "unknown"
    if len(highs) >= 2 and len(lows) >= 2:
        higher_highs = highs[-1].price > highs[-2].price
        higher_lows = lows[-1].price > lows[-2].price
        lower_highs = highs[-1].price < highs[-2].price
        lower_lows = lows[-1].price < lows[-2].price
        if higher_highs and higher_lows:
            trend = "up"
        elif lower_highs and lower_lows:
            trend = "down"

    # Bullish break of the last swing high
    if prev_close <= last_high.price < close:
        kind = "CHoCH" if trend == "down" else "BOS"
        return StructureEvent(index=last_idx, kind=kind, direction="long",
                               level=last_high.price, close=close)

    # Bearish break of the last swing low
    if prev_close >= last_low.price > close:
        kind = "CHoCH" if trend == "up" else "BOS"
        return StructureEvent(index=last_idx, kind=kind, direction="short",
                               level=last_low.price, close=close)

    return None


# ---------------------------------------------------------------------------
# Liquidity sweep (stop-hunt)
# ---------------------------------------------------------------------------

@dataclass
class LiquiditySweep:
    index: int
    direction: str       # "long" | "short" — direction of the expected reversal trade
    sweep_level: float   # the prior high/low that got swept
    wick_extreme: float  # the actual high/low reached during the sweep


def detect_liquidity_sweep(df: pd.DataFrame, lookback: int = 20) -> Optional[LiquiditySweep]:
    """
    Detect a stop-hunt on the most recent bar: the bar's wick pierces beyond the
    highest high / lowest low of the prior `lookback` bars, but the bar closes back
    within that prior range. This is the classic "liquidity grab" that precedes a
    reversal — longs get stopped out above resistance (or shorts below support) right
    before price turns.

    Returns None if the last bar doesn't qualify.
    """
    if len(df) < lookback + 1:
        return None

    window = df.iloc[-(lookback + 1):-1]
    last = df.iloc[-1]

    prior_high = float(window["high"].max())
    prior_low = float(window["low"].min())

    last_high = float(last["high"])
    last_low = float(last["low"])
    last_close = float(last["close"])

    # Swept the highs, closed back below -> short setup (fade the fake breakout up)
    if last_high > prior_high and last_close < prior_high:
        return LiquiditySweep(index=len(df) - 1, direction="short",
                               sweep_level=prior_high, wick_extreme=last_high)

    # Swept the lows, closed back above -> long setup
    if last_low < prior_low and last_close > prior_low:
        return LiquiditySweep(index=len(df) - 1, direction="long",
                               sweep_level=prior_low, wick_extreme=last_low)

    return None


# ---------------------------------------------------------------------------
# Fair value gap
# ---------------------------------------------------------------------------

@dataclass
class FairValueGap:
    index: int
    direction: str  # "bullish" | "bearish"
    gap_low: float
    gap_high: float


def detect_fair_value_gap(df: pd.DataFrame) -> Optional[FairValueGap]:
    """
    3-candle imbalance ending at the most recent bar: candle[-3] and candle[-1] don't
    overlap, leaving a gap that price often returns to fill. Used to refine entries and
    stops for the smart-money strategies rather than as a standalone signal.

    Bullish FVG: candle[-3].high < candle[-1].low  (gap left behind by an up-move).
    Bearish FVG: candle[-3].low  > candle[-1].high (gap left behind by a down-move).
    """
    if len(df) < 3:
        return None

    c1 = df.iloc[-3]
    c3 = df.iloc[-1]

    if float(c1["high"]) < float(c3["low"]):
        return FairValueGap(index=len(df) - 1, direction="bullish",
                             gap_low=float(c1["high"]), gap_high=float(c3["low"]))

    if float(c1["low"]) > float(c3["high"]):
        return FairValueGap(index=len(df) - 1, direction="bearish",
                             gap_low=float(c3["high"]), gap_high=float(c1["low"]))

    return None
