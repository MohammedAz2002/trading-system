"""
VWAP Bounce Strategy — rolling VWAP bands + RSI.

Entry rules:
  LONG:  price touches/breaches the lower VWAP band + RSI(14) < 40
  SHORT: price touches/breaches the upper VWAP band + RSI(14) > 60

The deliberate difference from MeanReversionStrategy (Bollinger Bands + RSI):
target is the VWAP centerline itself (reversion to fair value), not the
opposite band. VWAP is a volume-weighted anchor — a genuinely different center
of gravity than BB's close-based rolling mean — so this resolves faster and
more conservatively than a full-band-width mean-reversion trade. See
src/indicators/technical.py:calculate_vwap_bands for why this is a rolling,
not session-anchored, VWAP.

Assets: same universe as the other strategies (see SUPPORTED_SYMBOLS) MINUS pure
FX pairs — confirmed 2026-07-22 that Yahoo's free feed reports exactly 0% non-
zero volume for EURUSD/GBPUSD/USDJPY/AUDUSD/USDCAD across their full history
(not a gap — a structural absence of real FX volume data, unlike crypto's
partial ~50% zero-fill gaps, which get corrected in yahoo_data.py instead).
calculate_vwap_bands()'s vol_sum.replace(0, NaN) makes VWAP permanently NaN for
an all-zero-volume symbol, so this strategy could never actually fire on those
5 pairs anyway (safely, via the NaN-skip guard — no wrong signals, just wasted
evaluation) — removed from SUPPORTED_SYMBOLS so it stops being asked to look at
data it structurally cannot use, rather than silently doing nothing forever.
"""

from typing import Optional

import pandas as pd

from src.indicators.technical import calculate_atr, calculate_rsi, calculate_vwap_bands
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class VWAPBounceStrategy(BaseStrategy):
    SUPPORTED_SYMBOLS = [
        "XAUUSD", "XPTUSD",
        "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA",
        "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL",
    ]

    def __init__(
        self,
        risk_manager: RiskManager,
        vwap_period: int = 20,
        band_mult: float = 2.0,
        atr_stop_mult: float = 1.0,
    ) -> None:
        super().__init__("VWAPBounce", risk_manager)
        self.vwap_period = vwap_period
        self.band_mult = band_mult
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
        min_bars = self.vwap_period + 15
        if len(df) < min_bars:
            self.log.debug(f"Insufficient bars ({len(df)} < {min_bars})")
            return no_signal

        try:
            df = calculate_vwap_bands(df, self.vwap_period, self.band_mult)
            df = calculate_rsi(df)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return no_signal

        vwap_col = f"vwap_{self.vwap_period}"
        upper_col = f"vwap_upper_{self.vwap_period}"
        lower_col = f"vwap_lower_{self.vwap_period}"

        last = df.iloc[-1]
        for name, val in [
            (vwap_col, last[vwap_col]), (upper_col, last[upper_col]),
            (lower_col, last[lower_col]), ("rsi_14", last["rsi_14"]),
            ("atr_14", last["atr_14"]),
        ]:
            if pd.isna(val):
                self.log.debug(f"NaN in {name} — skipping")
                return no_signal

        close = float(last["close"])
        vwap = float(last[vwap_col])
        upper = float(last[upper_col])
        lower = float(last[lower_col])
        rsi_val = float(last["rsi_14"])
        atr_val = float(last["atr_14"])

        indicators = self._extract_indicators(df)

        # ---- LONG: touch/breach lower VWAP band + RSI oversold ----
        near_lower = close <= lower * 1.001
        if near_lower and rsi_val < 40.0:
            # 2026-08-04: was firing on any oversold band touch with no trend
            # check at all. Live data: LONG win rate 19% overall, 9% when
            # regime=='trending_down' (11 trades) — buying a "bounce" straight
            # into a real downtrend. Same fix as MeanReversion: gate on the
            # existing validate_mtf() 4H EMA check instead of leaving df_4h unused.
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                stop_loss = lower - self.atr_stop_mult * atr_val
                min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                if close - stop_loss < min_distance:
                    stop_loss = close - min_distance
                reason = (
                    f"VWAP lower band touch: close={close:.4f} <= lower={lower:.4f} "
                    f"(vwap={vwap:.4f}), RSI={rsi_val:.1f} (< 40), {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (VWAPBounce LONG): {reason}")
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=stop_loss, take_profit=vwap,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: touch/breach upper VWAP band + RSI overbought ----
        near_upper = close >= upper * 0.999
        if near_upper and rsi_val > 60.0:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                stop_loss = upper + self.atr_stop_mult * atr_val
                min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                if stop_loss - close < min_distance:
                    stop_loss = close + min_distance
                reason = (
                    f"VWAP upper band touch: close={close:.4f} >= upper={upper:.4f} "
                    f"(vwap={vwap:.4f}), RSI={rsi_val:.1f} (> 60), {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (VWAPBounce SHORT): {reason}")
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=stop_loss, take_profit=vwap,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(
            reason=(
                f"No VWAP band touch: close={close:.4f}, upper={upper:.4f}, "
                f"lower={lower:.4f}, RSI={rsi_val:.1f}"
            )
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
            return True, "Take profit hit (VWAP reached)"

        return False, ""
