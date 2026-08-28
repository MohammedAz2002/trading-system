"""
Liquidity Sweep Strategy — fades stop-hunts. Enters when price wicks beyond a recent
swing high/low (sweeping resting liquidity) and closes back inside the prior range —
the classic "grab the stops, then reverse" pattern. The stop sits just beyond the
sweep wick, which keeps risk naturally tight and R:R naturally high.

Assets: same universe as the other strategies (see SUPPORTED_SYMBOLS).
"""

from typing import Optional

import pandas as pd

from src.indicators.smart_money import detect_liquidity_sweep
from src.indicators.technical import calculate_atr, calculate_rsi
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class LiquiditySweepStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA",
        "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    def __init__(self, risk_manager: RiskManager, lookback: int = 20) -> None:
        super().__init__("LiquiditySweep", risk_manager)
        self.lookback = lookback

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        min_bars = self.lookback + 5
        if len(df) < min_bars:
            return SignalResult(reason="Insufficient data for sweep analysis")

        try:
            df = calculate_atr(df)
            df = calculate_rsi(df)
        except Exception as exc:
            self.log.error(f"Indicator error: {exc}")
            return SignalResult(reason="Indicator error")

        sweep = detect_liquidity_sweep(df, lookback=self.lookback)
        if sweep is None:
            return SignalResult(reason="No liquidity sweep on last bar")

        close = float(df["close"].iloc[-1])
        atr_val = df["atr_14"].iloc[-1]
        atr = float(atr_val) if not pd.isna(atr_val) else close * 0.01
        rsi_val = df["rsi_14"].iloc[-1]
        rsi = float(rsi_val) if not pd.isna(rsi_val) else 50.0

        # A sweep into overbought/oversold RSI territory is a stronger reversal tell —
        # not a hard requirement, just noted in the reason.
        rsi_note = ""
        if sweep.direction == "long" and rsi < 35:
            rsi_note = f", RSI={rsi:.1f} oversold"
        elif sweep.direction == "short" and rsi > 65:
            rsi_note = f", RSI={rsi:.1f} overbought"

        indicators = self._extract_indicators(df)

        # 2026-08-07: no trend check — df_4h was accepted but never read, same
        # gap as the 4 strategies fixed 2026-08-04 and RSIDivergence fixed
        # today. Live data: LONG win rate 29% vs SHORT 47% (n=55/79) — fading a
        # sweep against the 4H trend loses far more than fading one with it.
        mtf_ok, mtf_reason = self.validate_mtf(df_4h, sweep.direction)
        if not mtf_ok:
            return SignalResult(reason=f"Sweep found but {mtf_reason}")

        # Stop just beyond the actual wick extreme (structural, not ATR-based) — this
        # is what keeps the R:R naturally high on this setup. The buffer needs to be
        # wide enough to survive ordinary retest noise on a 1h chart — 0.15x ATR
        # (2026-07-19 original) was too tight and got clipped before the reversal
        # played out (live data: 25% win rate vs 42% for everything else combined).
        buffer = 0.5 * atr
        if sweep.direction == "long":
            stop_loss = sweep.wick_extreme - buffer
            take_profit = self.get_take_profit(close, atr, "long", 3.0)
        else:
            stop_loss = sweep.wick_extreme + buffer
            take_profit = self.get_take_profit(close, atr, "short", 3.0)

        reason = (
            f"Liquidity sweep {sweep.direction.upper()}: swept {sweep.sweep_level:.4f} "
            f"(wick to {sweep.wick_extreme:.4f}), closed back @ {close:.4f}{rsi_note}, {mtf_reason}"
        )

        return SignalResult(
            signal=True, direction=sweep.direction, entry_price=close,
            stop_loss=stop_loss, take_profit=take_profit,
            reason=reason, indicators=indicators, mtf_aligned=True,
        )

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
