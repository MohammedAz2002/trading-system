"""
Mean Reversion Strategy — Bollinger Bands + RSI.

Entry rules (LONG only on paper account):
  1. Latest close touches or breaches the Lower Bollinger Band
  2. RSI(14) < 30  (oversold confirmation)
  3. 4H EMA-50 > EMA-200  (avoid entries in strong downtrends)

Exit rules:
  1. Price reaches the Upper Bollinger Band (mean reversion complete)  OR
  2. RSI(14) > 70  (overbought — reversal of the reversal)              OR
  3. Hard stop-loss: below Lower BB - 1×ATR                             OR
  4. Take-profit: 1×ATR above Upper BB

Assets: XAUUSD, CL
"""

from typing import Optional

import pandas as pd

from src.indicators.technical import (
    calculate_atr,
    calculate_bollinger_bands,
    calculate_ema,
    calculate_rsi,
)
from src.strategies.base_strategy import BaseStrategy, Position, SignalResult
from src.utils.risk_manager import RiskManager


class MeanReversionStrategy(BaseStrategy):
    """Bollinger Bands + RSI mean-reversion strategy."""

    SUPPORTED_SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "BTC", "ETH", "SOL", "XRP", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "CL", "AMZN", "META", "INTC", "GOOGL"]

    def __init__(
        self,
        risk_manager: RiskManager,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 65.0,
        atr_stop_mult: float = 1.0,
    ) -> None:
        super().__init__("MeanReversion", risk_manager)
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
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
        """
        Evaluate mean-reversion entry on the latest bar.

        Args:
            df:       15-minute OHLCV DataFrame.
            timeframe: Informational.
            df_4h:    4-hour DataFrame for MTF validation.

        Returns:
            SignalResult.
        """
        no_signal = SignalResult(signal=False)
        min_bars = max(self.bb_period, self.rsi_period) + 2
        if len(df) < min_bars:
            self.log.debug(f"Insufficient bars ({len(df)} < {min_bars})")
            return no_signal

        try:
            df = calculate_bollinger_bands(df, self.bb_period, self.bb_std)
            df = calculate_rsi(df, self.rsi_period)
            df = calculate_atr(df)
        except Exception as exc:
            self.log.error(f"Indicator calculation failed: {exc}")
            return no_signal

        bb_lower = f"bb_lower_{self.bb_period}"
        bb_upper = f"bb_upper_{self.bb_period}"
        bb_middle = f"bb_middle_{self.bb_period}"
        rsi_col = f"rsi_{self.rsi_period}"
        atr_col = "atr_14"

        last = df.iloc[-1]
        close = last["close"]

        # Guard NaN
        for name, val in [
            (bb_lower, last[bb_lower]),
            (bb_upper, last[bb_upper]),
            (bb_middle, last[bb_middle]),
            (rsi_col, last[rsi_col]),
            (atr_col, last[atr_col]),
        ]:
            if pd.isna(val):
                self.log.debug(f"NaN in {name} — skipping")
                return no_signal

        lower_bb = float(last[bb_lower])
        upper_bb = float(last[bb_upper])
        middle_bb = float(last[bb_middle])
        rsi_val = float(last[rsi_col])
        atr_val = float(last[atr_col])

        indicators = self._extract_indicators(df)

        # ---- LONG: Price actually touches lower BB + RSI < 40 ----
        bb_dist_lower = (close - lower_bb) / lower_bb * 100
        near_lower = close <= lower_bb * 1.001   # actual touch (within 0.1%)
        if near_lower and rsi_val < self.rsi_oversold:
            # 2026-08-04: this docstring has promised a 4H EMA trend filter
            # ("avoid entries in strong downtrends") since the strategy was
            # written, but check_entry_signal never actually called it —
            # df_4h sat unused. Live data (127 closed trades) showed exactly
            # the failure mode that gap predicts: LONG win rate 31% overall,
            # 15% specifically when regime=='trending_down' — buying oversold
            # dips straight into a confirmed downtrend. validate_mtf() already
            # exists and is proven in breakout.py; wiring it in here just
            # makes the code do what the docstring always claimed.
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "long")
            if mtf_ok:
                stop_loss = lower_bb - self.atr_stop_mult * atr_val
                # Floor the risk distance: when ATR is tiny relative to price (a brief
                # low-volatility moment) and close sits almost exactly on the lower
                # band, lower_bb - ATR-offset can land right next to entry — a near-
                # zero-risk stop that produces an absurd, meaningless R:R (seen live:
                # 165+) and gets stopped out by the first tick of normal noise.
                min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                if close - stop_loss < min_distance:
                    stop_loss = close - min_distance
                # 2026-08-12: was upper_bb (the full opposite band) — a strategy
                # named "mean reversion" was targeting the far extreme instead of
                # the mean. Live data: this strategy's signals averaged 3.9 RR vs.
                # ~1.9 for strategies that target the centerline (MarketStructure),
                # and win rate collapses well past RR~1.5-2.0 (see scoring.py
                # _rr_points). Targeting the actual mean matches the stated thesis
                # and produces a realistic, more-often-reached target.
                take_profit = middle_bb
                reason = (
                    f"Lower BB touch: close={close:.4f} <= lower={lower_bb:.4f}, "
                    f"RSI={rsi_val:.1f} (< {self.rsi_oversold}), {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (MeanReversion LONG): {reason}")
                return SignalResult(
                    signal=True, direction="long", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        # ---- SHORT: Price actually touches upper BB + RSI > 60 ----
        bb_dist_upper = (upper_bb - close) / upper_bb * 100
        near_upper = close >= upper_bb * 0.999   # actual touch (within 0.1%)
        if near_upper and rsi_val > self.rsi_overbought:
            mtf_ok, mtf_reason = self.validate_mtf(df_4h, "short")
            if mtf_ok:
                stop_loss = upper_bb + self.atr_stop_mult * atr_val
                min_distance = max(self.atr_stop_mult * atr_val, close * 0.0015)
                if stop_loss - close < min_distance:
                    stop_loss = close + min_distance
                take_profit = middle_bb
                reason = (
                    f"Upper BB touch: close={close:.4f} >= upper={upper_bb:.4f}, "
                    f"RSI={rsi_val:.1f} (> {self.rsi_overbought}), {mtf_reason}"
                )
                self.log.info(f"ENTRY SIGNAL (MeanReversion SHORT): {reason}")
                return SignalResult(
                    signal=True, direction="short", entry_price=close,
                    stop_loss=stop_loss, take_profit=take_profit,
                    reason=reason, indicators=indicators, mtf_aligned=True,
                )

        return SignalResult(
            signal=False,
            reason=(
                f"No BB setup: close={close:.4f}, lower={lower_bb:.4f} (dist={bb_dist_lower:.2f}%), "
                f"upper={upper_bb:.4f} (dist={bb_dist_upper:.2f}%), RSI={rsi_val:.1f}"
            ),
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit_signal(
        self, position: Position, df: pd.DataFrame
    ) -> tuple[bool, str]:
        """
        Check whether the mean-reversion position should be closed.

        Exit triggers:
            1. Stop-loss hit
            2. Take-profit hit
            3. Price reaches middle Bollinger Band
            4. RSI > 70 (overbought)

        Args:
            position: Open Position.
            df:       Latest OHLCV DataFrame.

        Returns:
            (should_exit: bool, reason: str)
        """
        try:
            df = calculate_bollinger_bands(df, self.bb_period, self.bb_std)
            df = calculate_rsi(df, self.rsi_period)
        except Exception as exc:
            self.log.error(f"Exit indicator calc failed: {exc}")
            return False, ""

        bb_upper = f"bb_upper_{self.bb_period}"
        bb_lower = f"bb_lower_{self.bb_period}"
        rsi_col = f"rsi_{self.rsi_period}"

        last = df.iloc[-1]
        close = last["close"]
        is_short = position.direction == "short"

        # ---- Stop-loss ----
        sl_hit = (close >= position.stop_loss) if is_short else (close <= position.stop_loss)
        if sl_hit:
            reason = f"Stop-loss hit: close={close:.4f}, stop={position.stop_loss:.4f}"
            self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
            return True, reason

        # ---- Take-profit ----
        tp_hit = (close <= position.take_profit) if is_short else (close >= position.take_profit)
        if tp_hit:
            reason = f"Take-profit hit: close={close:.4f}, tp={position.take_profit:.4f}"
            self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
            return True, reason

        if is_short:
            # Short exits when price falls to lower BB or RSI becomes oversold
            lower_val = last.get(bb_lower)
            if not pd.isna(lower_val) and close <= float(lower_val):
                reason = f"Price reached lower BB: close={close:.4f} <= lower={float(lower_val):.4f}"
                self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
                return True, reason
            rsi_val = last.get(rsi_col)
            if not pd.isna(rsi_val) and float(rsi_val) <= self.rsi_oversold:
                reason = f"RSI oversold: {float(rsi_val):.1f} <= {self.rsi_oversold}"
                self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
                return True, reason
        else:
            # Long exits when price reaches upper BB or RSI becomes overbought
            upper_val = last.get(bb_upper)
            if not pd.isna(upper_val) and close >= float(upper_val):
                reason = f"Price reached upper BB: close={close:.4f} >= upper={float(upper_val):.4f}"
                self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
                return True, reason
            rsi_val = last.get(rsi_col)
            if not pd.isna(rsi_val) and float(rsi_val) >= self.rsi_overbought:
                reason = f"RSI overbought: {float(rsi_val):.1f} >= {self.rsi_overbought}"
                self.log.info(f"EXIT (MeanReversion/{position.symbol}): {reason}")
                return True, reason

        return False, ""
