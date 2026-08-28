import pandas as pd
from typing import Optional
from src.indicators.technical import (
    calculate_ema,
    calculate_adx,
    calculate_atr,
)
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager

class MomentumStrategy(BaseStrategy):
    """ EMA 9 / 21 cross with ADX momentum confirmation. """

    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL"]

    def __init__(self, risk_manager: RiskManager) -> None:
        super().__init__("Momentum", risk_manager)
        self.fast_ema = 9
        self.slow_ema = 21
        self.adx_threshold = 20.0

    def check_entry_signal(self, df: pd.DataFrame, timeframe: str = "15m", df_4h: Optional[pd.DataFrame] = None) -> SignalResult:
        if len(df) < 30:
            return SignalResult(reason="Insufficient data")

        try:
            df = calculate_ema(df, self.fast_ema)
            df = calculate_ema(df, self.slow_ema)
            df = calculate_adx(df)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return SignalResult(reason="Indicator error")

        last = df.iloc[-1]
        prev = df.iloc[-2]
        close = float(last["close"])

        fast_now = float(last.get(f"ema_{self.fast_ema}", 0))
        slow_now = float(last.get(f"ema_{self.slow_ema}", 0))
        fast_prev = float(prev.get(f"ema_{self.fast_ema}", 0))
        slow_prev = float(prev.get(f"ema_{self.slow_ema}", 0))
        adx_now = float(last.get("adx_14", 0))
        atr = float(last.get("atr_14", close * 0.01))

        indicators = self._extract_indicators(df)

        # ---- LONG: fresh bullish crossover on THIS bar + ADX ≥ threshold ----
        fresh_cross_long = (fast_prev <= slow_prev) and (fast_now > slow_now)
        if fresh_cross_long and adx_now >= self.adx_threshold:
            return SignalResult(
                signal=True, direction="long", entry_price=close,
                stop_loss=self.get_stop_loss(close, atr, "long", 1.5),
                take_profit=self.get_take_profit(close, atr, "long", 3.0),
                reason=f"EMA9/21 fresh bullish cross: {fast_now:.4f} > {slow_now:.4f}, ADX={adx_now:.1f}",
                indicators=indicators, mtf_aligned=True,
            )

        # ---- SHORT: fresh bearish crossover on THIS bar + ADX ≥ threshold ----
        fresh_cross_short = (fast_prev >= slow_prev) and (fast_now < slow_now)
        if fresh_cross_short and adx_now >= self.adx_threshold:
            return SignalResult(
                signal=True, direction="short", entry_price=close,
                stop_loss=self.get_stop_loss(close, atr, "short", 1.5),
                take_profit=self.get_take_profit(close, atr, "short", 3.0),
                reason=f"EMA9/21 fresh bearish cross: {fast_now:.4f} < {slow_now:.4f}, ADX={adx_now:.1f}",
                indicators=indicators, mtf_aligned=True,
            )

        return SignalResult(reason=f"No fresh EMA9/21 cross: prev({fast_prev:.4f}/{slow_prev:.4f}) now({fast_now:.4f}/{slow_now:.4f}), ADX={adx_now:.1f}")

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

        fast_now = last.get(f"ema_{self.fast_ema}")
        slow_now = last.get(f"ema_{self.slow_ema}")
        if fast_now and slow_now:
            if is_short and fast_now > slow_now:
                return True, "Momentum reversal (cross up)"
            if not is_short and fast_now < slow_now:
                return True, "Momentum death cross"

        return False, ""
