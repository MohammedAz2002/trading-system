"""
Trend Following Strategy — 50/200 EMA crossover confirmed by ADX.

Entry rules (LONG only on paper account):
  1. 50 EMA crosses ABOVE 200 EMA on the 15-minute chart  (golden cross)
  2. ADX(14) > 25 (confirming a trending market)
  3. 4H EMA-50 > EMA-200  (multi-timeframe trend alignment)

Exit rules:
  1. 50 EMA crosses BELOW 200 EMA  (death cross)   OR
  2. Hard stop-loss hit  (2 × ATR below entry)      OR
  3. Take-profit hit     (3 × ATR above entry)

Assets: XAUUSD, BTC-USD
"""

from typing import Optional

import pandas as pd

from src.indicators.technical import (
    apply_all_indicators,
    calculate_ema,
    calculate_adx,
    calculate_atr,
)
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class TrendFollowingStrategy(BaseStrategy):
    """50/200 EMA + ADX trend-following strategy."""

    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL"]

    def __init__(
        self,
        risk_manager: RiskManager,
        adx_threshold: float = 20.0,
        fast_ema: int = 50,
        slow_ema: int = 200,
        atr_stop_mult: float = 2.0,
        atr_tp_mult: float = 3.0,
    ) -> None:
        super().__init__("TrendFollowing", risk_manager)
        self.adx_threshold = adx_threshold
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.atr_stop_mult = atr_stop_mult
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
        Evaluate entry conditions on the latest bar.

        Args:
            df:       15-minute OHLCV DataFrame (must have >= 201 bars for EMA-200).
            timeframe: Informational — logged only.
            df_4h:    4-hour OHLCV DataFrame for MTF validation.

        Returns:
            SignalResult with signal=True when all conditions are met.
        """
        no_signal = SignalResult(signal=False)

        if len(df) < self.slow_ema + 2:
            self.log.debug(
                f"Insufficient bars ({len(df)}) for EMA-{self.slow_ema} — skipping"
            )
            return no_signal

        # ---- Calculate indicators ----
        try:
            df = calculate_ema(df, self.fast_ema)
            df = calculate_ema(df, self.slow_ema)
            df = calculate_adx(df)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return no_signal

        fast_col = f"ema_{self.fast_ema}"
        slow_col = f"ema_{self.slow_ema}"
        adx_col = "adx_14"
        atr_col = "atr_14"

        last = df.iloc[-1]
        prev = df.iloc[-2]

        fast_now = last[fast_col]
        slow_now = last[slow_col]
        fast_prev = prev[fast_col]
        slow_prev = prev[slow_col]
        adx_now = last[adx_col]
        adx_prev = prev[adx_col]
        atr_now = last[atr_col]
        close = last["close"]

        # Guard against NaN
        for name, val in [
            (fast_col, fast_now), (slow_col, slow_now),
            (fast_col + "_prev", fast_prev), (slow_col + "_prev", slow_prev),
            (adx_col, adx_now), (adx_col + "_prev", adx_prev), (atr_col, atr_now),
        ]:
            if pd.isna(val):
                self.log.debug(f"NaN in {name} — skipping entry check")
                return no_signal

        indicators = self._extract_indicators(df)

        # Fire once, on the bar where "trend aligned + ADX confirmed" first becomes
        # true — not on every bar it remains true. Without this, a trend that holds
        # for hours re-fires this exact signal every 5-minute cycle indefinitely,
        # which floods near-miss logging and inflates confluence with what is really
        # one persistent state, not repeated independent conviction.
        long_now = (fast_now > slow_now) and adx_now >= self.adx_threshold
        long_prev = (fast_prev > slow_prev) and adx_prev >= self.adx_threshold
        short_now = (fast_now < slow_now) and adx_now >= self.adx_threshold
        short_prev = (fast_prev < slow_prev) and adx_prev >= self.adx_threshold

        # ---- LONG: trend+strength condition freshly satisfied ----
        if long_now and not long_prev:
            stop_loss = self.get_stop_loss(close, atr_now, "long", self.atr_stop_mult)
            take_profit = self.get_take_profit(close, atr_now, "long", self.atr_tp_mult)
            reason = (
                f"Trend aligned LONG ({fast_col}={fast_now:.4f} > {slow_col}={slow_now:.4f}), "
                f"ADX={adx_now:.1f} | MTF disabled"
            )
            self.log.info(f"ENTRY SIGNAL: {reason}")
            return SignalResult(
                signal=True, direction="long", entry_price=close,
                stop_loss=stop_loss, take_profit=take_profit,
                reason=reason, indicators=indicators, mtf_aligned=True,
            )

        # ---- SHORT: trend+strength condition freshly satisfied ----
        if short_now and not short_prev:
            stop_loss = self.get_stop_loss(close, atr_now, "short", self.atr_stop_mult)
            take_profit = self.get_take_profit(close, atr_now, "short", self.atr_tp_mult)
            reason = (
                f"Trend aligned SHORT ({fast_col}={fast_now:.4f} < {slow_col}={slow_now:.4f}), "
                f"ADX={adx_now:.1f} | MTF disabled"
            )
            self.log.info(f"ENTRY SIGNAL: {reason}")
            return SignalResult(
                signal=True, direction="short", entry_price=close,
                stop_loss=stop_loss, take_profit=take_profit,
                reason=reason, indicators=indicators, mtf_aligned=True,
            )

        return SignalResult(
            signal=False,
            reason=(
                f"Weak trend: EMA{self.fast_ema}={fast_now:.4f}, "
                f"EMA{self.slow_ema}={slow_now:.4f}, ADX={adx_now:.1f} (need >={self.adx_threshold})"
            ),
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(
        self, position: Position, df: pd.DataFrame
    ) -> tuple[bool, str]:
        """
        Check whether the open long position should be closed.

        Exit triggers:
            1. Death cross (EMA50 crosses below EMA200)
            2. Stop-loss hit
            3. Take-profit hit

        Args:
            position: The open Position object.
            df:       Latest OHLCV DataFrame.

        Returns:
            (should_exit: bool, reason: str)
        """
        try:
            df = calculate_ema(df, self.fast_ema)
            df = calculate_ema(df, self.slow_ema)
        except Exception as exc:
            self.log.error(f"Exit indicator calc failed: {exc}")
            return False, ""

        fast_col = f"ema_{self.fast_ema}"
        slow_col = f"ema_{self.slow_ema}"

        if len(df) < 2:
            return False, "insufficient bars"

        last = df.iloc[-1]
        prev = df.iloc[-2]
        close = last["close"]
        is_short = position.direction == "short"

        # ---- Stop-loss ----
        sl_hit = (close >= position.stop_loss) if is_short else (close <= position.stop_loss)
        if sl_hit:
            reason = f"Stop-loss hit: close={close:.4f}, stop={position.stop_loss:.4f}"
            self.log.info(f"EXIT ({position.symbol}): {reason}")
            return True, reason

        # ---- Take-profit ----
        tp_hit = (close <= position.take_profit) if is_short else (close >= position.take_profit)
        if tp_hit:
            reason = f"Take-profit hit: close={close:.4f}, tp={position.take_profit:.4f}"
            self.log.info(f"EXIT ({position.symbol}): {reason}")
            return True, reason

        # ---- Cross reversal ----
        fast_now = last.get(fast_col)
        slow_now = last.get(slow_col)
        fast_prev = prev.get(fast_col)
        slow_prev = prev.get(slow_col)

        if any(pd.isna(v) for v in (fast_now, slow_now, fast_prev, slow_prev)):
            return False, "NaN in EMAs"

        if is_short:
            # Short exits on golden cross
            golden_cross = (fast_prev <= slow_prev) and (fast_now > slow_now)
            if golden_cross:
                reason = f"Golden cross reversal: EMA{self.fast_ema}={fast_now:.4f} > EMA{self.slow_ema}={slow_now:.4f}"
                self.log.info(f"EXIT ({position.symbol}): {reason}")
                return True, reason
        else:
            # Long exits on death cross
            death_cross = (fast_prev >= slow_prev) and (fast_now < slow_now)
            if death_cross:
                reason = f"Death cross: EMA{self.fast_ema}={fast_now:.4f} < EMA{self.slow_ema}={slow_now:.4f}"
                self.log.info(f"EXIT ({position.symbol}): {reason}")
                return True, reason

        return False, ""
