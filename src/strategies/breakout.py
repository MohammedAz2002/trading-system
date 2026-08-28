"""
Breakout Strategy — Donchian Channels + Volume confirmation.

Entry rules (LONG only):
  1. Closing price breaks ABOVE the Donchian upper channel (20-bar)
  2. Current bar volume > 1.2× 20-bar average volume  (institutional participation)
  3. 4H EMA-50 > EMA-200  (trend filter — avoids buying into downtrend breakouts)

Exit rules:
  1. Price falls BELOW the Donchian middle line  (50 % retracement of the channel)
  2. Hard stop-loss: below Donchian lower channel
  3. Take-profit: upper channel + 1×ATR

Assets: BTC-USD, ETH-USD, CL
"""

from typing import Optional

import pandas as pd

from src.indicators.technical import (
    calculate_atr,
    calculate_donchian_channels,
    calculate_volume_avg,
    calculate_ema,
)
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class BreakoutStrategy(BaseStrategy):
    """Donchian Channel breakout strategy with volume confirmation."""

    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL"]

    def __init__(
        self,
        risk_manager: RiskManager,
        dc_period: int = 20,
        vol_period: int = 20,
        vol_multiplier: float = 1.2,
        atr_tp_mult: float = 1.0,
    ) -> None:
        super().__init__("Breakout", risk_manager)
        self.dc_period = dc_period
        self.vol_period = vol_period
        self.vol_multiplier = vol_multiplier
        self.atr_tp_mult = atr_tp_mult

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        """
        Evaluate breakout entry on the latest bar.

        Args:
            df:       15-minute OHLCV DataFrame.
            timeframe: Informational.
            df_4h:    4-hour DataFrame for MTF validation.

        Returns:
            SignalResult.
        """
        no_signal = SignalResult(signal=False)
        min_bars = self.dc_period + 2
        if len(df) < min_bars:
            self.log.debug(f"Insufficient bars ({len(df)} < {min_bars})")
            return no_signal

        try:
            df = calculate_donchian_channels(df, self.dc_period)
            df = calculate_volume_avg(df, self.vol_period)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return no_signal

        dc_upper = f"dc_upper_{self.dc_period}"
        dc_lower = f"dc_lower_{self.dc_period}"
        dc_middle = f"dc_middle_{self.dc_period}"
        vol_avg = f"vol_avg_{self.vol_period}"
        atr_col = "atr_14"

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close = float(last["close"])
        volume = float(last["volume"])

        # Guard NaN
        for name, val in [
            (dc_upper, last[dc_upper]),
            (dc_lower, last[dc_lower]),
            (dc_middle, last[dc_middle]),
            (vol_avg, last[vol_avg]),
            (atr_col, last[atr_col]),
        ]:
            if pd.isna(val):
                self.log.debug(f"NaN in {name} — skipping")
                return no_signal

        upper_val = float(last[dc_upper])
        lower_val = float(last[dc_lower])
        middle_val = float(last[dc_middle])
        vol_avg_val = float(last[vol_avg])
        atr_val = float(last[atr_col])

        if vol_avg_val <= 0:
            self.log.debug("Volume average is zero — skipping")
            return no_signal

        vol_ratio = volume / vol_avg_val
        indicators = self._extract_indicators(df)

        # Previous bar values for cross detection
        prev_upper = prev.get(dc_upper)
        prev_lower = prev.get(dc_lower)
        if pd.isna(prev_upper) or pd.isna(prev_lower):
            return no_signal
        prev_upper = float(prev_upper)
        prev_lower = float(prev_lower)

        # ---- LONG: Break above Donchian upper ----
        breakout_long = (float(prev["close"]) <= prev_upper) and (close > upper_val)
        if breakout_long and vol_ratio >= self.vol_multiplier:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                stop_loss = lower_val
                take_profit = upper_val + self.atr_tp_mult * atr_val
                reason = (
                    f"DC breakout LONG: close={close:.4f} > upper={upper_val:.4f}, "
                    f"vol={vol_ratio:.2f}x, {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (Breakout): {reason}")
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: Breakdown below Donchian lower ----
        breakout_short = (float(prev["close"]) >= prev_lower) and (close < lower_val)
        if breakout_short and vol_ratio >= self.vol_multiplier:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                stop_loss = upper_val
                take_profit = lower_val - self.atr_tp_mult * atr_val
                reason = (
                    f"DC breakdown SHORT: close={close:.4f} < lower={lower_val:.4f}, "
                    f"vol={vol_ratio:.2f}x, {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (Breakout SHORT): {reason}")
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(
            signal=False,
            reason=(
                f"No DC break: close={close:.4f}, upper={upper_val:.4f}, "
                f"lower={lower_val:.4f}, vol={vol_ratio:.2f}x"
            ),
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(
        self, position: Position, df: pd.DataFrame
    ) -> tuple[bool, str]:
        """
        Check whether the breakout position should be closed.

        Exit triggers:
            1. Stop-loss hit (below Donchian lower)
            2. Take-profit hit
            3. Price falls below Donchian middle line

        Args:
            position: Open Position.
            df:       Latest OHLCV DataFrame.

        Returns:
            (should_exit: bool, reason: str)
        """
        try:
            df = calculate_donchian_channels(df, self.dc_period)
        except Exception as exc:
            self.log.error(f"Exit indicator calc failed: {exc}")
            return False, ""

        dc_middle = f"dc_middle_{self.dc_period}"
        last = df.iloc[-1]
        close = float(last["close"])
        is_short = position.direction == "short"

        # ---- Stop-loss ----
        sl_hit = (close >= position.stop_loss) if is_short else (close <= position.stop_loss)
        if sl_hit:
            reason = f"Stop-loss hit: close={close:.4f}, stop={position.stop_loss:.4f}"
            self.log.info(f"EXIT (Breakout/{position.symbol}): {reason}")
            return True, reason

        # ---- Take-profit ----
        tp_hit = (close <= position.take_profit) if is_short else (close >= position.take_profit)
        if tp_hit:
            reason = f"Take-profit hit: close={close:.4f}, tp={position.take_profit:.4f}"
            self.log.info(f"EXIT (Breakout/{position.symbol}): {reason}")
            return True, reason

        # ---- Price crosses back through middle line ----
        middle_val = last.get(dc_middle)
        if not pd.isna(middle_val):
            if is_short and close > float(middle_val):
                reason = f"Price above DC middle (short): close={close:.4f} > middle={float(middle_val):.4f}"
                self.log.info(f"EXIT (Breakout/{position.symbol}): {reason}")
                return True, reason
            if not is_short and close < float(middle_val):
                reason = f"Price below DC middle (long): close={close:.4f} < middle={float(middle_val):.4f}"
                self.log.info(f"EXIT (Breakout/{position.symbol}): {reason}")
                return True, reason

        return False, ""
