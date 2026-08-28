"""
Market Structure Strategy — Break of Structure (BOS) continuation and Change of
Character (CHoCH) reversal entries, derived from fractal swing highs/lows.

Entry rules:
  BOS (continuation):  close breaks a swing high/low in the direction the last two
                        swings were already trending -> ride the trend.
  CHoCH (reversal):    close breaks a swing high/low AGAINST the prevailing trend for
                        the first time -> early reversal call, tighter stop.

Assets: same universe as the other strategies (see SUPPORTED_SYMBOLS).
"""

from typing import Optional

import pandas as pd

from src.indicators.smart_money import (
    find_swing_points,
    detect_bos_choch,
    detect_fair_value_gap,
)
from src.indicators.technical import calculate_atr
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class MarketStructureStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA",
        "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    def __init__(self, risk_manager: RiskManager, swing_lookback: int = 5) -> None:
        super().__init__("MarketStructure", risk_manager)
        self.swing_lookback = swing_lookback

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        min_bars = self.swing_lookback * 2 + 20
        if len(df) < min_bars:
            return SignalResult(reason="Insufficient data for structure analysis")

        try:
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator error: {exc}")
            return SignalResult(reason="Indicator error")

        close = float(df["close"].iloc[-1])
        atr_val = df["atr_14"].iloc[-1]
        atr = float(atr_val) if not pd.isna(atr_val) else close * 0.01

        swings = find_swing_points(df, lookback=self.swing_lookback)
        event = detect_bos_choch(df, swings)
        if event is None:
            return SignalResult(reason="No fresh break of structure")

        indicators = self._extract_indicators(df)

        fvg = detect_fair_value_gap(df)
        fvg_note = ""
        wanted_fvg_dir = "bullish" if event.direction == "long" else "bearish"
        if fvg is not None and fvg.direction == wanted_fvg_dir:
            fvg_note = f", FVG confluence [{fvg.gap_low:.4f}-{fvg.gap_high:.4f}]"

        is_choch = event.kind == "CHoCH"
        stop_mult = 1.5 if is_choch else 2.0
        tp_mult = 3.0 if is_choch else 3.5

        reason = (
            f"{event.kind} {event.direction.upper()}: broke "
            f"{'high' if event.direction == 'long' else 'low'} @ {event.level:.4f}, "
            f"close={close:.4f}{fvg_note}"
        )

        return SignalResult(
            signal=True, direction=event.direction, entry_price=close,
            stop_loss=self.get_stop_loss(close, atr, event.direction, stop_mult),
            take_profit=self.get_take_profit(close, atr, event.direction, tp_mult),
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

        # Exit on a fresh opposing structure break (structure has reversed against us)
        swings = find_swing_points(df, lookback=self.swing_lookback)
        event = detect_bos_choch(df, swings)
        if event is not None and event.direction != position.direction:
            return True, f"Opposing {event.kind} detected @ {event.level:.4f}"

        return False, ""
