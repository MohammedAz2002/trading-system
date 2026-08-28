"""
Market regime detection.

Classifies each symbol into one of four regimes:
  - 'trending_up'   : ADX > 25 AND price > EMA-200
  - 'trending_down' : ADX > 25 AND price < EMA-200
  - 'volatile'      : ATR percentile > 75th AND ADX <= 25
  - 'ranging'       : everything else (low ADX, normal ATR)
"""

from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from src.indicators.technical import (
    calculate_adx,
    calculate_atr,
    calculate_ema,
)
from src.utils.logger import get_logger

logger = get_logger("market_regime")


class MarketRegime(str, Enum):
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    VOLATILE = "volatile"
    RANGING = "ranging"


class MarketRegimeDetector:
    """
    Stateless detector: call detect() with an enriched DataFrame to get the
    regime classification for that symbol at the current bar.
    """

    def __init__(
        self,
        adx_threshold: float = 25.0,
        atr_volatile_percentile: float = 75.0,
        adx_period: int = 14,
        atr_period: int = 14,
        ema_period: int = 200,
        atr_lookback: int = 100,
    ) -> None:
        self.adx_threshold = adx_threshold
        self.atr_volatile_percentile = atr_volatile_percentile
        self.adx_period = adx_period
        self.atr_period = atr_period
        self.ema_period = ema_period
        self.atr_lookback = atr_lookback

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, df: pd.DataFrame, symbol: str = "") -> MarketRegime:
        """
        Detect the market regime for the most recent bar.

        The DataFrame must contain OHLCV columns.  Indicators are computed
        internally so the caller does not need to pre-calculate them.

        Args:
            df: OHLCV DataFrame (must have at least ema_period + atr_lookback bars).
            symbol: Symbol name (used only for logging).

        Returns:
            MarketRegime enum value.
        """
        min_bars = max(self.ema_period, self.adx_period, self.atr_period) + self.atr_lookback
        if len(df) < min_bars:
            logger.warning(
                f"{symbol}: insufficient bars ({len(df)} < {min_bars}) for regime detection — "
                "defaulting to 'ranging'"
            )
            return MarketRegime.RANGING

        try:
            df = calculate_ema(df, self.ema_period)
            df = calculate_adx(df, self.adx_period)
            df = calculate_atr(df, self.atr_period)
        except Exception as exc:
            logger.error(f"{symbol}: indicator calculation failed in regime detector: {exc}")
            return MarketRegime.RANGING

        last = df.iloc[-1]
        adx_col = f"adx_{self.adx_period}"
        atr_col = f"atr_{self.atr_period}"
        ema_col = f"ema_{self.ema_period}"

        adx_val: float = _safe_float(last.get(adx_col))
        atr_val: float = _safe_float(last.get(atr_col))
        ema_val: float = _safe_float(last.get(ema_col))
        close: float = _safe_float(last.get("close"))

        if any(v is None for v in (adx_val, atr_val, ema_val, close)):
            logger.warning(f"{symbol}: NaN in regime indicators — defaulting to 'ranging'")
            return MarketRegime.RANGING

        # ATR percentile over the lookback window
        recent_atr = df[atr_col].dropna().tail(self.atr_lookback)
        atr_pct = float(np.percentile(recent_atr, self.atr_volatile_percentile)) if len(recent_atr) > 0 else atr_val

        is_trending = adx_val > self.adx_threshold
        is_volatile = (not is_trending) and (atr_val >= atr_pct)

        if is_trending and close > ema_val:
            regime = MarketRegime.TRENDING_UP
        elif is_trending and close <= ema_val:
            regime = MarketRegime.TRENDING_DOWN
        elif is_volatile:
            regime = MarketRegime.VOLATILE
        else:
            regime = MarketRegime.RANGING

        logger.debug(
            f"{symbol}: regime={regime.value}  adx={adx_val:.1f}  "
            f"atr={atr_val:.4f}  atr_pct_threshold={atr_pct:.4f}  "
            f"close={close:.4f}  ema200={ema_val:.4f}"
        )
        return regime

    def detect_all(self, symbol_dfs: dict[str, pd.DataFrame]) -> dict[str, MarketRegime]:
        """
        Detect regimes for multiple symbols at once.

        Args:
            symbol_dfs: Dict mapping symbol → OHLCV DataFrame.

        Returns:
            Dict mapping symbol → MarketRegime.
        """
        return {sym: self.detect(df, sym) for sym, df in symbol_dfs.items()}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_float(value) -> Optional[float]:
    """Return float or None if value is NaN / None."""
    try:
        v = float(value)
        return v if not np.isnan(v) else None
    except (TypeError, ValueError):
        return None
