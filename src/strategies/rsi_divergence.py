"""
RSI Divergence Strategy — leading-indicator reversal signal.

Bullish divergence: price makes a LOWER low while RSI makes a HIGHER low
(downside momentum is fading even as price pushes further down) -> potential
reversal up.
Bearish divergence: price makes a HIGHER high while RSI makes a LOWER high
-> potential reversal down.

A raw divergence alone is noisy — research on this consistently flags that
divergence-only entries need confirmation before acting on them — so entry
also requires a confirmation candle: close crossing back through a short EMA
in the reversal direction, not the divergence bar itself.

Uses find_swing_points() (src/indicators/smart_money.py, already built for the
SMC strategies) for price swing detection.

Assets: same universe as the other strategies (see SUPPORTED_SYMBOLS).
"""

from typing import Optional

import pandas as pd

from src.indicators.smart_money import find_swing_points
from src.indicators.technical import calculate_atr, calculate_ema, calculate_rsi
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class RSIDivergenceStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA",
        "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    def __init__(
        self,
        risk_manager: RiskManager,
        swing_lookback: int = 5,
        confirm_ema: int = 9,
        atr_stop_mult: float = 1.5,
    ) -> None:
        super().__init__("RSIDivergence", risk_manager)
        self.swing_lookback = swing_lookback
        self.confirm_ema = confirm_ema
        self.atr_stop_mult = atr_stop_mult

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        min_bars = self.swing_lookback * 2 + 30
        if len(df) < min_bars:
            return SignalResult(reason="Insufficient data for divergence analysis")

        try:
            df = calculate_rsi(df)
            df = calculate_ema(df, self.confirm_ema)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator error: {exc}")
            return SignalResult(reason="Indicator error")

        ema_col = f"ema_{self.confirm_ema}"
        close_val = df["close"].iloc[-1]
        ema_val = df[ema_col].iloc[-1]
        atr_raw = df["atr_14"].iloc[-1]
        if pd.isna(ema_val) or pd.isna(atr_raw):
            return SignalResult(reason="NaN in confirmation indicators")

        close = float(close_val)
        ema_now = float(ema_val)
        atr_val = float(atr_raw)

        swings = find_swing_points(df, lookback=self.swing_lookback)
        lows = [s for s in swings if s.kind == "low"]
        highs = [s for s in swings if s.kind == "high"]

        indicators = self._extract_indicators(df)
        rsi_series = df["rsi_14"]

        # ---- Bullish divergence: price lower low, RSI higher low ----
        # 2026-08-07: no trend check — df_4h was accepted but never read, same
        # gap as the 4 strategies fixed 2026-08-04. Live data: LONG win rate
        # 25% vs SHORT 41% (n=16/34). A reversal call against a confirmed 4H
        # downtrend is exactly the "fighting the trend" failure mode that gap
        # predicts. validate_mtf() is the same helper breakout.py already uses.
        if len(lows) >= 2:
            prev_low, last_low = lows[-2], lows[-1]
            rsi_prev = rsi_series.iloc[prev_low.index]
            rsi_last = rsi_series.iloc[last_low.index]
            if (
                not pd.isna(rsi_prev) and not pd.isna(rsi_last)
                and last_low.price < prev_low.price
                and rsi_last > rsi_prev
                and close > ema_now
            ):
                mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
                if mtf_ok:
                    stop_loss = last_low.price - self.atr_stop_mult * atr_val
                    min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                    if close - stop_loss < min_distance:
                        stop_loss = close - min_distance
                    take_profit = self.get_take_profit(close, atr_val, "long", 3.0)
                    reason = (
                        f"Bullish RSI divergence: price lower low {last_low.price:.4f} < "
                        f"{prev_low.price:.4f}, RSI higher low {rsi_last:.1f} > {rsi_prev:.1f}, "
                        f"confirmed close={close:.4f} > EMA{self.confirm_ema}={ema_now:.4f}, {mtf_reason}"
                    )
                    self.log.info(f"ENTRY SIGNAL (RSIDivergence LONG): {reason}")
                    return SignalResult(
                        signal=True, direction="long", entry_price=close,
                        stop_loss=stop_loss, take_profit=take_profit,
                        reason=reason, indicators=indicators, mtf_aligned=True,
                    )

        # ---- Bearish divergence: price higher high, RSI lower high ----
        if len(highs) >= 2:
            prev_high, last_high = highs[-2], highs[-1]
            rsi_prev = rsi_series.iloc[prev_high.index]
            rsi_last = rsi_series.iloc[last_high.index]
            if (
                not pd.isna(rsi_prev) and not pd.isna(rsi_last)
                and last_high.price > prev_high.price
                and rsi_last < rsi_prev
                and close < ema_now
            ):
                mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
                if mtf_ok:
                    stop_loss = last_high.price + self.atr_stop_mult * atr_val
                    min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                    if stop_loss - close < min_distance:
                        stop_loss = close + min_distance
                    take_profit = self.get_take_profit(close, atr_val, "short", 3.0)
                    reason = (
                        f"Bearish RSI divergence: price higher high {last_high.price:.4f} > "
                        f"{prev_high.price:.4f}, RSI lower high {rsi_last:.1f} < {rsi_prev:.1f}, "
                        f"confirmed close={close:.4f} < EMA{self.confirm_ema}={ema_now:.4f}, {mtf_reason}"
                    )
                    self.log.info(f"ENTRY SIGNAL (RSIDivergence SHORT): {reason}")
                    return SignalResult(
                        signal=True, direction="short", entry_price=close,
                        stop_loss=stop_loss, take_profit=take_profit,
                        reason=reason, indicators=indicators, mtf_aligned=True,
                    )

        return SignalResult(reason="No confirmed RSI divergence")

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(self, position: Position, df: pd.DataFrame) -> tuple[bool, str]:
        if df.empty:
            return False, ""
        last = df.iloc[-1]
        close = float(last["close"])
        is_short = position.direction == "short"

        sl_hit = (close >= position.stop_loss) if is_short else (close <= position.stop_loss)
        if sl_hit:
            return True, "Stop loss hit"

        tp_hit = (close <= position.take_profit) if is_short else (close >= position.take_profit)
        if tp_hit:
            return True, "Take profit hit"

        return False, ""
