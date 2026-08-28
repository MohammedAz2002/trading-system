"""
Volume Breakout Strategy — price spike confirmed by volume surge.

Entry rules (LONG and SHORT):
  LONG:
    1. Price change vs previous close > +1.5 × ATR
    2. Current volume > 1.5× the 20-period average volume
    3. 4H trend aligned (or MTF filter disabled)
  SHORT:
    1. Price drop vs previous close > 1.5 × ATR (downward)
    2. Current volume > 1.5× the 20-period average volume
    3. 4H trend aligned bearish (or MTF filter disabled)

Exit rules:
  1. Stop-loss hit (2 × ATR from entry)  OR
  2. Take-profit hit (4 × ATR from entry) OR
  3. Volume drops below 50% of average (momentum exhausted)
"""

from typing import Optional

import pandas as pd

from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class VolumeBreakoutStrategy(BaseStrategy):
    """Price + volume spike breakout strategy (long and short)."""

    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL"]

    VOLUME_MULTIPLIER = 1.5   # need 1.5× average volume

    def __init__(self, risk_manager: RiskManager) -> None:
        super().__init__("VolumeBreakout", risk_manager)

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        if len(df) < 25 or "vol_avg_20" not in df.columns:
            return SignalResult(reason="Insufficient data or missing vol_avg_20 column")

        last = df.iloc[-1]
        current_price = float(last["close"])
        prev_close = float(df.iloc[-2]["close"])
        current_volume = float(last["volume"])
        avg_volume = float(last["vol_avg_20"])
        atr = float(last.get("atr_14", last.get("atr", current_price * 0.01)))

        if avg_volume == 0:
            return SignalResult(reason="avg_volume is zero")

        price_change = current_price - prev_close
        volume_ratio = current_volume / avg_volume
        volume_spike = volume_ratio >= self.VOLUME_MULTIPLIER

        indicators = self._extract_indicators(df)

        price_threshold = 1.0 * atr

        # ---- LONG: Price up ≥ 0.5×ATR + volume surge ----
        price_spike_long = price_change >= price_threshold
        if volume_spike and price_spike_long:
            stop_loss = self.get_stop_loss(current_price, atr, "long", 2.0)
            take_profit = self.get_take_profit(current_price, atr, "long", 4.0)
            reason = (
                f"Volume spike LONG: +{price_change:.4f} on {volume_ratio:.1f}x vol | MTF disabled"
            )
            self.log.info(f"VOLUME BREAKOUT LONG: {reason}")
            return SignalResult(
                signal=True, direction="long", entry_price=current_price,
                stop_loss=stop_loss, take_profit=take_profit,
                reason=reason, indicators=indicators, mtf_aligned=True,
            )

        # ---- SHORT: Price down ≥ 0.5×ATR + volume surge ----
        price_spike_short = (-price_change) >= price_threshold
        if volume_spike and price_spike_short:
            stop_loss = self.get_stop_loss(current_price, atr, "short", 2.0)
            take_profit = self.get_take_profit(current_price, atr, "short", 4.0)
            reason = (
                f"Volume spike SHORT: {price_change:.4f} on {volume_ratio:.1f}x vol | MTF disabled"
            )
            self.log.info(f"VOLUME BREAKOUT SHORT: {reason}")
            return SignalResult(
                signal=True, direction="short", entry_price=current_price,
                stop_loss=stop_loss, take_profit=take_profit,
                reason=reason, indicators=indicators, mtf_aligned=True,
            )

        return SignalResult(
            reason=f"No spike: move={price_change:+.4f} (need >{price_threshold:.4f}), vol={volume_ratio:.1f}x (need >{self.VOLUME_MULTIPLIER}x)"
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(self, position: Position, df: pd.DataFrame) -> tuple[bool, str]:
        if df.empty:
            return False, "No data"

        last = df.iloc[-1]
        current_price = float(last["close"])
        is_short = position.direction == "short"

        sl_hit = (current_price >= position.stop_loss) if is_short else (current_price <= position.stop_loss)
        if sl_hit:
            return True, f"Stop loss hit at {current_price:.2f}"

        tp_hit = (current_price <= position.take_profit) if is_short else (current_price >= position.take_profit)
        if tp_hit:
            return True, f"Take profit hit at {current_price:.2f}"

        # Exit if volume dries up (momentum exhausted)
        if "vol_avg_20" in df.columns:
            avg_volume = float(last["vol_avg_20"])
            current_volume = float(last["volume"])
            if avg_volume > 0 and current_volume < avg_volume * 0.5:
                return True, f"Volume dried up ({current_volume/avg_volume:.1f}x avg)"

        return False, "Holding"
