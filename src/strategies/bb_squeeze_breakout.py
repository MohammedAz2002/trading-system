"""
Bollinger Band Squeeze Breakout Strategy — volatility contraction/expansion.

Distinct from the other two "breakout-family" strategies already in the book:
  - Breakout (Donchian channel break) reacts to a PRICE-range extreme.
  - VolumeBreakout reacts to an ATR/volume SPIKE.
  - This one reacts to a VOLATILITY-REGIME change: Bollinger Band width
    (bb_width_{period}, src/indicators/technical.py) compressing to a
    multi-bar low ("the squeeze") — a market coiling before a move — then
    price breaking a band as that coil releases.

2026-08-07: added after a review of the existing book found every
underperforming strategy shared two traits: (1) no 4H trend filter, and
(2) fundamentally counter-trend/mean-reversion entry logic (fading a band
touch or a stop-hunt). This strategy is built the other way from day one —
trend-following in nature (trades WITH the breakout direction, gated by
validate_mtf() from the start, same helper breakout.py already proved out)
— specifically to diversify the signal mix away from the reversal-heavy
cluster that's been struggling on its long side.

Entry rules:
  1. bb_width_{period} was near its own N-bar low on the PRIOR bar (a squeeze
     was actually in effect right before this bar — not just "bands are
     narrow," but "bands were AT THEIR NARROWEST recently").
  2. This bar closes outside the band it was inside the bar before (a fresh
     break, not price that's already been running outside the band for a
     while).
  3. Volume >= vol_multiplier x its 20-bar average (real participation in the
     release, not a thin-liquidity wick).
  4. 4H EMA-50/200 trend agrees with the breakout direction (validate_mtf()).

Exit rules:
  1. Hard stop-loss / take-profit (ATR-based, same convention as
     SmartMoneyFlow/RSIDivergence).
  2. Early exit: bb_width re-expands to swallow price back inside the middle
     band — the "release" fizzled, don't wait for the hard stop.

Assets: same universe as the other strategies; volume-gated centrally by
main_signals.py's VOLUME_STRATEGIES set (see BB_SQUEEZE gets added there),
same as Breakout/VolumeBreakout/SmartMoneyFlow — forex has no reliable Yahoo
volume data (see vwap_bounce.py's docstring for the full explanation).
"""

from typing import Optional

import pandas as pd

from src.indicators.technical import (
    calculate_atr,
    calculate_bollinger_bands,
    calculate_volume_avg,
)
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class BBSqueezeBreakoutStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA",
        "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    def __init__(
        self,
        risk_manager: RiskManager,
        bb_period: int = 20,
        bb_std: float = 2.0,
        squeeze_lookback: int = 60,
        squeeze_tolerance: float = 1.10,  # within 10% of the N-bar min width counts as "squeezed"
        vol_multiplier: float = 1.3,
        atr_stop_mult: float = 1.5,
    ) -> None:
        super().__init__("BBSqueezeBreakout", risk_manager)
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.squeeze_lookback = squeeze_lookback
        self.squeeze_tolerance = squeeze_tolerance
        self.vol_multiplier = vol_multiplier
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
        no_signal = SignalResult(signal=False)
        min_bars = self.squeeze_lookback + 5
        if len(df) < min_bars:
            self.log.debug(f"Insufficient bars ({len(df)} < {min_bars})")
            return no_signal

        try:
            df = calculate_bollinger_bands(df, self.bb_period, self.bb_std)
            df = calculate_atr(df)
            df = calculate_volume_avg(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return no_signal

        bb_upper = f"bb_upper_{self.bb_period}"
        bb_lower = f"bb_lower_{self.bb_period}"
        bb_width = f"bb_width_{self.bb_period}"
        vol_avg_col = f"vol_avg_20"

        width_series = df[bb_width]
        min_width = width_series.rolling(
            window=self.squeeze_lookback, min_periods=self.squeeze_lookback
        ).min()

        last = df.iloc[-1]
        prev = df.iloc[-2]

        for name, val in [
            (bb_upper, last[bb_upper]), (bb_lower, last[bb_lower]),
            ("atr_14", last["atr_14"]), (vol_avg_col, last.get(vol_avg_col)),
        ]:
            if val is None or pd.isna(val):
                self.log.debug(f"NaN in {name} — skipping")
                return no_signal

        prev_width = width_series.iloc[-2]
        prev_min_width = min_width.iloc[-2]
        if pd.isna(prev_width) or pd.isna(prev_min_width):
            return no_signal

        was_squeezed = prev_width <= prev_min_width * self.squeeze_tolerance
        if not was_squeezed:
            return SignalResult(reason="No squeeze in effect on the prior bar")

        close = float(last["close"])
        prev_close = float(prev["close"])
        upper = float(last[bb_upper])
        lower = float(last[bb_lower])
        prev_upper = float(prev[bb_upper]) if not pd.isna(prev[bb_upper]) else upper
        prev_lower = float(prev[bb_lower]) if not pd.isna(prev[bb_lower]) else lower
        atr_val = float(last["atr_14"])
        vol = float(last["volume"])
        vol_avg = float(last[vol_avg_col])
        vol_ratio = vol / vol_avg if vol_avg > 0 else 0.0

        indicators = self._extract_indicators(df)

        # ---- LONG: fresh break above the upper band ----
        fresh_break_long = prev_close <= prev_upper and close > upper
        if fresh_break_long and vol_ratio >= self.vol_multiplier:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                stop_loss = self.get_stop_loss(close, atr_val, "long", self.atr_stop_mult)
                take_profit = self.get_take_profit(close, atr_val, "long", 3.0)
                reason = (
                    f"BB squeeze release LONG: width was {prev_width:.4f} (squeeze floor "
                    f"{prev_min_width:.4f}), close={close:.4f} broke upper={upper:.4f}, "
                    f"vol={vol_ratio:.1f}x, {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (BBSqueezeBreakout LONG): {reason}")
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: fresh break below the lower band ----
        fresh_break_short = prev_close >= prev_lower and close < lower
        if fresh_break_short and vol_ratio >= self.vol_multiplier:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                stop_loss = self.get_stop_loss(close, atr_val, "short", self.atr_stop_mult)
                take_profit = self.get_take_profit(close, atr_val, "short", 3.0)
                reason = (
                    f"BB squeeze release SHORT: width was {prev_width:.4f} (squeeze floor "
                    f"{prev_min_width:.4f}), close={close:.4f} broke lower={lower:.4f}, "
                    f"vol={vol_ratio:.1f}x, {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (BBSqueezeBreakout SHORT): {reason}")
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(
            reason=(
                f"Squeeze was in effect but no qualifying break this bar "
                f"(close={close:.4f}, upper={upper:.4f}, lower={lower:.4f}, vol={vol_ratio:.1f}x)"
            )
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(self, position: Position, df: pd.DataFrame) -> tuple[bool, str]:
        if df.empty:
            return False, ""
        try:
            df = calculate_bollinger_bands(df, self.bb_period, self.bb_std)
        except Exception as exc:
            self.log.error(f"Exit indicator calc failed: {exc}")
            return False, ""

        bb_middle = f"bb_middle_{self.bb_period}"
        last = df.iloc[-1]
        close = float(last["close"])
        is_short = position.direction == "short"

        sl_hit = (close >= position.stop_loss) if is_short else (close <= position.stop_loss)
        if sl_hit:
            return True, "Stop loss hit"

        tp_hit = (close <= position.take_profit) if is_short else (close >= position.take_profit)
        if tp_hit:
            return True, "Take profit hit"

        middle_val = last.get(bb_middle)
        if not pd.isna(middle_val):
            middle = float(middle_val)
            # The release fizzled — price fell back through the middle band
            # instead of continuing to run. Don't wait for the hard stop.
            if is_short and close > middle:
                return True, "Failed release: price back above middle band"
            if not is_short and close < middle:
                return True, "Failed release: price back below middle band"

        return False, ""
