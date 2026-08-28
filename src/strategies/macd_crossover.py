"""
MACD Crossover Strategy — event-driven: fires ONLY on the bar when the crossover happens.

Entry rules:
  LONG:  macd_line crosses ABOVE signal (prev <= signal_prev, now > signal_now)
         AND macd_hist > 0 AND ADX >= 20
  SHORT: macd_line crosses BELOW signal (prev >= signal_prev, now < signal_now)
         AND macd_hist < 0 AND ADX >= 20
"""

import pandas as pd
from typing import Optional
from src.indicators.technical import calculate_macd, calculate_adx, calculate_atr
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class MACDCrossoverStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA",
        "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    ADX_MIN = 20.0

    def __init__(self, risk_manager: RiskManager) -> None:
        super().__init__("MACDCrossover", risk_manager)

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        min_bars = 26 + 9 + 14 + 2   # slow EMA + signal + ADX warmup + lookback
        if len(df) < min_bars:
            return SignalResult(reason="Insufficient data for MACD")

        try:
            df = calculate_macd(df)
            df = calculate_adx(df)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator error: {exc}")
            return SignalResult(reason="Indicator error")

        last = df.iloc[-1]
        prev = df.iloc[-2]

        macd_now   = float(last.get("macd_line",   float("nan")))
        sig_now    = float(last.get("macd_signal",  float("nan")))
        hist_now   = float(last.get("macd_hist",    float("nan")))
        macd_prev  = float(prev.get("macd_line",   float("nan")))
        sig_prev   = float(prev.get("macd_signal",  float("nan")))
        adx_now    = float(last.get("adx_14",       0.0))
        close      = float(last["close"])
        atr        = float(last.get("atr_14", close * 0.01))

        import math
        for v in (macd_now, sig_now, hist_now, macd_prev, sig_prev):
            if math.isnan(v):
                return SignalResult(reason="NaN in MACD values")

        indicators = self._extract_indicators(df)

        # LONG: fresh bullish crossover
        if (macd_prev <= sig_prev and macd_now > sig_now
                and hist_now > 0 and adx_now >= self.ADX_MIN):
            return SignalResult(
                signal=True, direction="long", entry_price=close,
                stop_loss=self.get_stop_loss(close, atr, "long", 1.5),
                take_profit=self.get_take_profit(close, atr, "long", 3.0),
                reason=(
                    f"MACD bullish cross: {macd_now:.5f} > signal {sig_now:.5f}, "
                    f"hist={hist_now:.5f}, ADX={adx_now:.1f}"
                ),
                indicators=indicators, mtf_aligned=True,
            )

        # SHORT: fresh bearish crossover
        if (macd_prev >= sig_prev and macd_now < sig_now
                and hist_now < 0 and adx_now >= self.ADX_MIN):
            return SignalResult(
                signal=True, direction="short", entry_price=close,
                stop_loss=self.get_stop_loss(close, atr, "short", 1.5),
                take_profit=self.get_take_profit(close, atr, "short", 3.0),
                reason=(
                    f"MACD bearish cross: {macd_now:.5f} < signal {sig_now:.5f}, "
                    f"hist={hist_now:.5f}, ADX={adx_now:.1f}"
                ),
                indicators=indicators, mtf_aligned=True,
            )

        return SignalResult(
            reason=(
                f"No MACD crossover: macd={macd_now:.5f} signal={sig_now:.5f} "
                f"hist={hist_now:.5f} ADX={adx_now:.1f} (need >={self.ADX_MIN})"
            )
        )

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

        # Exit on MACD cross reversal
        hist = last.get("macd_hist")
        if hist is not None:
            import math
            if not math.isnan(float(hist)):
                if not is_short and float(hist) < 0:
                    return True, "MACD histogram turned negative (reversal)"
                if is_short and float(hist) > 0:
                    return True, "MACD histogram turned positive (reversal)"

        return False, ""
