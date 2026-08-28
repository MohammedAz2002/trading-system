import pandas as pd
from typing import Optional
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager

class FibonacciPullbackStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "INTC", "GOOGL"]

    def __init__(self, risk_manager: RiskManager) -> None:
        super().__init__("FibonacciPullback", risk_manager)

    def check_entry_signal(self, df: pd.DataFrame, timeframe: str = "15m", df_4h: Optional[pd.DataFrame] = None) -> SignalResult:
        if len(df) < 50:
            return SignalResult(reason="Insufficient data")

        last = df.iloc[-1]

        swing_high = last.get("swing_high_50")
        swing_low = last.get("swing_low_50")
        if pd.isna(swing_high) or pd.isna(swing_low) or swing_high == swing_low:
            return SignalResult(reason="NaN in swings or flat range")

        swing_high = float(swing_high)
        swing_low = float(swing_low)
        diff = swing_high - swing_low
        # Golden zone: 38.2% – 61.8% of the move
        fib_382 = swing_high - (0.382 * diff)
        fib_618 = swing_high - (0.618 * diff)

        close = float(last["close"])
        rsi = float(last.get("rsi_14", 50))
        atr = float(last.get("atr_14", close * 0.01))
        indicators = self._extract_indicators(df)

        pocket_high = fib_382  # closer to swing_high
        pocket_low  = fib_618  # deeper retrace

        # ---- LONG: Price in golden zone + RSI < 55 ----
        # "Pullback" implies continuation with the higher-timeframe trend, but
        # this had no trend check at all — it bought any retrace into the zone
        # regardless of direction. Live data: LONG win rate 32% overall, 0/4 when
        # regime=='trending_down'. validate_mtf() (same helper breakout.py already
        # uses) makes the entry actually match what "pullback" is supposed to mean.
        in_pocket_long = pocket_low <= close <= pocket_high
        rsi_reset = rsi < 55
        if in_pocket_long and rsi_reset:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                stop_loss = swing_low - atr
                if stop_loss >= close:
                    stop_loss = self.get_stop_loss(close, atr, "long", 1.5)
                # 2026-08-12: was swing_high — a full round-trip back to the same
                # high that just got pulled back from, on top of a stop already
                # spanning the pullback zone. Same failure shape as the old
                # MeanReversion bug (tight-ish stop, target at the far structural
                # extreme): averaged 2.65 RR with a 0% win rate live. ATR-multiple
                # target matches what the better-performing strategies in this repo
                # use (MarketStructure, SmartMoneyFlow, MACDCrossover) and lands in
                # the empirically sane ~1.5-2.0 RR band instead.
                take_profit = self.get_take_profit(close, atr, "long", 3.0)
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=f"Fib golden-zone LONG at {close:.4f} (38.2%={fib_382:.4f}, 61.8%={fib_618:.4f}), RSI={rsi:.1f}, {mtf_reason}",
                    indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: Price in golden zone + RSI > 45 ----
        in_pocket_short = pocket_low <= close <= pocket_high
        rsi_extended = rsi > 45
        if in_pocket_short and rsi_extended:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                stop_loss = swing_high + atr
                if stop_loss <= close:
                    stop_loss = self.get_stop_loss(close, atr, "short", 1.5)
                take_profit = self.get_take_profit(close, atr, "short", 3.0)
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=f"Fib golden-zone SHORT at {close:.4f} (38.2%={fib_382:.4f}, 61.8%={fib_618:.4f}), RSI={rsi:.1f}, {mtf_reason}",
                    indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(reason=f"Not in Fib golden zone ({fib_618:.4f}–{fib_382:.4f}), close={close:.4f}, RSI={rsi:.1f}")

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

        # Trend break exit
        ema50 = last.get("ema_50")
        ema200 = last.get("ema_200")
        if ema50 and ema200:
            if is_short and ema50 > ema200:
                return True, "Golden cross exit (short reversal)"
            if not is_short and ema50 < ema200:
                return True, "Death cross exit"

        return False, ""
