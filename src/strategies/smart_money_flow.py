import pandas as pd
from typing import Optional
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager

class SmartMoneyFlowStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "INTC", "GOOGL"]

    def __init__(self, risk_manager: RiskManager) -> None:
        super().__init__("SmartMoneyFlow", risk_manager)

    def check_entry_signal(self, df: pd.DataFrame, timeframe: str = "15m", df_4h: Optional[pd.DataFrame] = None) -> SignalResult:
        if len(df) < 20:
            return SignalResult(reason="Insufficient data")

        last = df.iloc[-1]
        prev = df.iloc[-2]

        vol = float(last["volume"])
        vol_avg = float(last.get("vol_avg_20", 0))
        obv = float(last.get("obv", 0))
        prev_obv = float(prev.get("obv", 0))
        rsi = float(last.get("rsi_14", 50))
        close = float(last["close"])
        atr = float(last.get("atr_14", close * 0.01))

        heavy_volume = vol > (1.5 * vol_avg) if vol_avg > 0 else False
        indicators = self._extract_indicators(df)
        vol_ratio = vol / vol_avg if vol_avg > 0 else 0

        # Require 3-bar consecutive OBV trend
        if len(df) >= 4:
            obv_recent = df["obv"].iloc[-4:].tolist()
            obv_rising   = (obv_recent[-1] > obv_recent[-2] > obv_recent[-3])
            obv_dropping = (obv_recent[-1] < obv_recent[-2] < obv_recent[-3])
        else:
            obv_rising   = obv > prev_obv
            obv_dropping = obv < prev_obv

        # ---- LONG: OBV rising 3 bars, RSI 30–70 ----
        # 2026-08-04: no trend check — df_4h was accepted but never read. Live
        # data: LONG win rate 24% overall (worst of any strategy's long side).
        # Wiring in validate_mtf() (same helper breakout.py uses) so an OBV
        # accumulation read has to agree with the 4H trend, not fight it.
        rsi_bullish = 30 < rsi < 70
        if heavy_volume and obv_rising and rsi_bullish:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=self.get_stop_loss(close, atr, "long", 2.0),
                    take_profit=self.get_take_profit(close, atr, "long", 3.0),
                    reason=f"Smart Money LONG: OBV 3-bar rising, vol={vol_ratio:.1f}x, RSI={rsi:.1f}, {mtf_reason}",
                    indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: OBV dropping 3 bars, RSI 30–70 ----
        rsi_bearish = 30 < rsi < 70
        if heavy_volume and obv_dropping and rsi_bearish:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=self.get_stop_loss(close, atr, "short", 2.0),
                    take_profit=self.get_take_profit(close, atr, "short", 3.0),
                    reason=f"Smart Money SHORT: OBV 3-bar dropping, vol={vol_ratio:.1f}x, RSI={rsi:.1f}, {mtf_reason}",
                    indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(reason=f"No smart money flow (vol={vol_ratio:.1f}x need >1.5, OBV={'rising' if obv_rising else 'dropping' if obv_dropping else 'flat'}, RSI={rsi:.1f})")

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

        # OBV reversal exit
        prev = df.iloc[-2] if len(df) > 1 else last
        obv_now = float(last.get("obv", 0))
        obv_prev = float(prev.get("obv", 0))
        ema50 = float(last.get("ema_50", 0))

        if is_short:
            # Exit short if OBV starts rising and price crosses back above EMA50
            if obv_now > obv_prev and close > ema50:
                return True, "OBV rising and price above EMA50 (short reversal)"
        else:
            # Exit long if OBV drops and price falls below EMA50
            if obv_now < obv_prev and close < ema50:
                return True, "OBV dropping and lost EMA50"

        return False, ""
