"""
Abstract base class for all trading strategies.
Every concrete strategy must inherit from BaseStrategy and implement the
abstract methods.  Shared logic (position sizing, ATR stops, MTF validation)
lives here so it never has to be duplicated.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger
from src.utils.risk_manager import RiskManager

logger = get_logger("base_strategy")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SignalResult:
    """
    Returned by check_entry_signal().

    Attributes:
        signal:     True = enter trade, False = no trade.
        direction:  'long' | 'short' | None.
        entry_price: Suggested entry price (usually latest close).
        stop_loss:  Hard stop-loss price.
        take_profit: Target take-profit price.
        reason:     Human-readable explanation logged to the database.
        indicators: Snapshot of indicator values at signal time (saved for AI).
        mtf_aligned: Whether multi-timeframe analysis agreed.
    """
    signal: bool = False
    direction: Optional[str] = None       # 'long' | 'short'
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    reason: str = ""
    indicators: dict = field(default_factory=dict)
    mtf_aligned: bool = False


@dataclass
class Position:
    """
    Tracks an open position for exit-signal checking.

    Attributes:
        trade_id:    Database trade ID (set after successful DB insert).
        symbol:      Trading symbol.
        strategy:    Strategy name.
        direction:   'long' | 'short'.
        entry_price: Fill price.
        entry_time:  Fill timestamp.
        quantity:    Number of units / contracts.
        stop_loss:   Current stop-loss price.
        take_profit: Current take-profit price.
        entry_indicators: Indicator snapshot at entry (for AI data collection).
        market_regime:    Regime string at entry.
    """
    trade_id: Optional[int]
    symbol: str
    strategy: str
    direction: str
    entry_price: float
    entry_time: datetime
    quantity: float
    stop_loss: float
    take_profit: float
    entry_indicators: dict = field(default_factory=dict)
    market_regime: str = ""


# ---------------------------------------------------------------------------
# Abstract Base
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    """
    Abstract base for Trend Following, Mean Reversion, and Breakout strategies.

    Subclasses must implement:
        - check_entry_signal(df, timeframe) -> SignalResult
        - check_exit_signal(position, df) -> tuple[bool, str]

    Concrete implementations inherit:
        - Multi-timeframe validation (_validate_mtf)
        - ATR-based stop / take-profit helpers
        - Position sizing delegation to RiskManager
    """

    #: Subclasses set this to filter which symbols are valid for the strategy
    SUPPORTED_SYMBOLS: list[str] = []

    def __init__(self, name: str, risk_manager: RiskManager) -> None:
        self.name = name
        self._rm = risk_manager
        self._enabled = True
        self.log = get_logger(name)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def check_entry_signal(
        self,
        df: pd.DataFrame,
        timeframe: str = "15m",
        df_4h: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        """
        Analyse the most recent bar of *df* and decide whether to enter.

        Args:
            df:        OHLCV DataFrame with indicators pre-calculated (15m bars).
            timeframe: Bar size of *df* (used for logging and MTF routing).
            df_4h:     Optional 4-hour DataFrame for multi-timeframe validation.

        Returns:
            SignalResult (signal=False means no trade).
        """

    @abstractmethod
    def check_exit_signal(
        self, position: Position, df: pd.DataFrame
    ) -> tuple[bool, str]:
        """
        Check whether an open position should be closed.

        Args:
            position: The current open Position.
            df:       Latest OHLCV DataFrame (with indicators).

        Returns:
            (should_exit: bool, reason: str)
        """

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def calculate_position_size(
        self,
        account_value: float,
        entry_price: float,
        stop_loss_price: float,
        override_risk_pct: Optional[float] = None,
    ) -> float:
        """Delegate to RiskManager."""
        return self._rm.calculate_position_size(
            account_value, entry_price, stop_loss_price, override_risk_pct
        )

    def get_stop_loss(
        self, entry_price: float, atr: float, direction: str = "long", multiplier: float = 2.0
    ) -> float:
        """ATR-based dynamic stop-loss."""
        if direction == "long":
            return self._rm.get_stop_loss_long(entry_price, atr, multiplier)
        return self._rm.get_stop_loss_short(entry_price, atr, multiplier)

    def get_take_profit(
        self, entry_price: float, atr: float, direction: str = "long", multiplier: float = 3.0
    ) -> float:
        """ATR-based take-profit (default 3:1 R:R)."""
        if direction == "long":
            return self._rm.get_take_profit_long(entry_price, atr, multiplier)
        return self._rm.get_take_profit_short(entry_price, atr, multiplier)

    # ------------------------------------------------------------------
    # Multi-timeframe validation
    # ------------------------------------------------------------------

    def validate_mtf(
        self,
        df_4h: Optional[pd.DataFrame],
        required_direction: str,
    ) -> tuple[bool, str]:
        """
        Check that the 4-hour trend aligns with the intended trade direction.

        Strategy:
            - Uses EMA-50 vs EMA-200 relationship on the 4H chart.
            - 'long'  → EMA-50 must be above EMA-200 on 4H.
            - 'short' → EMA-50 must be below EMA-200 on 4H.

        Args:
            df_4h:              4-hour OHLCV DataFrame (with ema_50, ema_200 columns).
            required_direction: 'long' | 'short'.

        Returns:
            (aligned: bool, reason: str)
        """
        if df_4h is None or df_4h.empty:
            return True, "MTF check skipped (no 4H data)"

        if "ema_50" not in df_4h.columns or "ema_200" not in df_4h.columns:
            # Try to compute them
            try:
                from src.indicators.technical import calculate_ema
                df_4h = calculate_ema(df_4h, 50)
                df_4h = calculate_ema(df_4h, 200)
            except Exception as exc:
                return False, f"Cannot compute 4H EMAs: {exc}"

        last = df_4h.iloc[-1]
        ema50 = last.get("ema_50")
        ema200 = last.get("ema_200")

        if ema50 is None or ema200 is None or pd.isna(ema50) or pd.isna(ema200):
            return False, "4H EMAs are NaN (insufficient data)"

        if required_direction == "long" and ema50 > ema200:
            return True, f"4H aligned long: EMA50={ema50:.4f} > EMA200={ema200:.4f}"
        if required_direction == "short" and ema50 < ema200:
            return True, f"4H aligned short: EMA50={ema50:.4f} < EMA200={ema200:.4f}"

        return False, (
            f"4H NOT aligned for {required_direction}: "
            f"EMA50={ema50:.4f}, EMA200={ema200:.4f}"
        )

    # ------------------------------------------------------------------
    # Enable / disable
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self, reason: str = "") -> None:
        self._enabled = False
        self.log.warning(f"Strategy '{self.name}' DISABLED. Reason: {reason}")

    def enable(self) -> None:
        self._enabled = True
        self.log.info(f"Strategy '{self.name}' re-enabled")

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def _extract_indicators(self, df: pd.DataFrame) -> dict:
        """
        Snapshot all numeric indicator columns from the last row.
        Used to populate SignalResult.indicators for AI data collection.
        """
        last = df.iloc[-1]
        indicators = {}
        for col in df.columns:
            val = last[col]
            try:
                indicators[col] = float(val)
            except (TypeError, ValueError):
                indicators[col] = str(val)
        return indicators

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} enabled={self._enabled}>"
