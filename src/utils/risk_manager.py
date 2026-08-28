"""
Risk management — position sizing, limit enforcement, and kill-switch logic.
"""

from dataclasses import dataclass
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("risk_manager")


@dataclass
class RiskLimits:
    account_risk_pct: float        # Fraction of account risked per trade (e.g. 0.01)
    max_drawdown_pct: float        # Kill-switch threshold (e.g. 0.15)
    max_consecutive_losses: int    # Kill-switch threshold (e.g. 5)
    max_position_size_pct: float   # Max single position as fraction of account (e.g. 0.10)


class RiskManager:
    """
    Centralised risk engine shared by all strategies.

    Usage:
        rm = RiskManager(limits)
        qty = rm.calculate_position_size(account_value, entry, stop_loss)
        if rm.should_disable_strategy(metrics):
            ...
    """

    def __init__(self, limits: RiskLimits) -> None:
        self._limits = limits

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    # Forex pairs that use unit-based (not share-based) sizing on IBKR
    _FOREX_SYMBOLS = frozenset({
        "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "USDCHF", "NZDUSD", "EURGBP", "EURJPY", "GBPJPY",
    })
    # Crypto traded in fractional units
    _CRYPTO_SYMBOLS = frozenset({"BTC", "ETH", "BTCUSD", "ETHUSD", "BTC-USD", "ETH-USD"})

    def calculate_position_size(
        self,
        account_value: float,
        entry_price: float,
        stop_loss_price: float,
        override_risk_pct: Optional[float] = None,
        symbol: Optional[str] = None,
    ) -> float:
        """
        Fixed-fractional position sizing with asset-class-aware rounding.

        size = (account_value * risk_pct) / |entry_price - stop_loss_price|

        Forex  → rounded to nearest 1,000 units, min 20,000, max 100,000
        Crypto → rounded to 6 decimal places
        Stocks → whole shares, minimum 1

        Args:
            account_value:    Current net liquidation value.
            entry_price:      Intended entry price.
            stop_loss_price:  Hard stop-loss price.
            override_risk_pct: Temporarily override default risk %.
            symbol:           Asset symbol — used for lot-size rounding.
        """
        if account_value <= 0:
            raise ValueError(f"account_value must be > 0, got {account_value}")
        if entry_price <= 0:
            raise ValueError(f"entry_price must be > 0, got {entry_price}")

        risk_distance = abs(entry_price - stop_loss_price)
        if risk_distance == 0:
            logger.warning("Stop loss equals entry price — cannot size position (distance=0)")
            return 0.0

        risk_pct = override_risk_pct if override_risk_pct is not None else self._limits.account_risk_pct
        dollar_risk = account_value * risk_pct
        raw_size = dollar_risk / risk_distance

        # Cap at max position size
        max_units = (account_value * self._limits.max_position_size_pct) / entry_price
        size = min(raw_size, max_units)

        # ── Asset-class rounding ──────────────────────────────────────────
        sym = (symbol or "").upper()

        if sym in self._FOREX_SYMBOLS:
            # Round to nearest 1,000 units (micro lot)
            size = round(size / 1_000) * 1_000
            size = max(size, 20_000)    # IBKR paper minimum
            size = min(size, 100_000)   # 1 standard lot cap
            size = float(size)

        elif sym in self._CRYPTO_SYMBOLS:
            size = round(size, 6)       # Fractional crypto units

        else:
            # Stocks / ETFs / futures — whole units, minimum 1
            size = max(1.0, float(int(size)))

        logger.debug(
            f"Position size [{sym}]: account={account_value:.2f}, risk_pct={risk_pct:.3f}, "
            f"entry={entry_price}, stop={stop_loss_price}, distance={risk_distance:.6f}, "
            f"raw={raw_size:.2f}, final={size}"
        )
        return size

    # ------------------------------------------------------------------
    # Stop-loss / take-profit helpers
    # ------------------------------------------------------------------

    def get_stop_loss_long(self, entry_price: float, atr: float, multiplier: float = 2.0) -> float:
        """Dynamic ATR stop for a long position."""
        if atr <= 0:
            raise ValueError(f"ATR must be > 0, got {atr}")
        return entry_price - multiplier * atr

    def get_stop_loss_short(self, entry_price: float, atr: float, multiplier: float = 2.0) -> float:
        """Dynamic ATR stop for a short position."""
        if atr <= 0:
            raise ValueError(f"ATR must be > 0, got {atr}")
        return entry_price + multiplier * atr

    def get_take_profit_long(self, entry_price: float, atr: float, multiplier: float = 3.0) -> float:
        """ATR-based take-profit for a long position (default 3:1 R:R)."""
        return entry_price + multiplier * atr

    def get_take_profit_short(self, entry_price: float, atr: float, multiplier: float = 3.0) -> float:
        """ATR-based take-profit for a short position."""
        return entry_price - multiplier * atr

    # ------------------------------------------------------------------
    # Trade validation
    # ------------------------------------------------------------------

    def can_open_trade(
        self,
        current_drawdown_pct: float,
        consecutive_losses: int,
        news_risk_level: str = "low",
    ) -> tuple[bool, str]:
        """
        Check whether it is safe to open a new trade right now.

        Args:
            current_drawdown_pct: Current peak-to-trough drawdown as a fraction.
            consecutive_losses: Number of consecutive losing trades.
            news_risk_level: Risk level string from NewsAnalyzer ('low', 'medium', 'high').

        Returns:
            (allowed: bool, reason: str)
        """
        if current_drawdown_pct >= self._limits.max_drawdown_pct:
            return False, (
                f"Max drawdown breached: {current_drawdown_pct:.1%} >= "
                f"{self._limits.max_drawdown_pct:.1%}"
            )
        if consecutive_losses >= self._limits.max_consecutive_losses:
            return False, (
                f"Consecutive loss limit hit: {consecutive_losses} >= "
                f"{self._limits.max_consecutive_losses}"
            )
        if news_risk_level == "high":
            return False, "High-impact news event — trading paused"

        return True, "ok"

    # ------------------------------------------------------------------
    # Strategy kill-switch
    # ------------------------------------------------------------------

    def should_disable_strategy(self, strategy_metrics: dict) -> tuple[bool, str]:
        """
        Determine whether a strategy should be disabled based on its daily metrics.

        Args:
            strategy_metrics: Dict containing at minimum:
                - max_drawdown (float, fraction)
                - consecutive_losses (int)
                Optionally: total_trades, win_rate, profit_factor.

        Returns:
            (should_disable: bool, reason: str)
        """
        max_dd = float(strategy_metrics.get("max_drawdown", 0.0))
        consec_losses = int(strategy_metrics.get("consecutive_losses", 0))

        if max_dd >= self._limits.max_drawdown_pct:
            reason = (
                f"Max drawdown {max_dd:.1%} >= threshold {self._limits.max_drawdown_pct:.1%}"
            )
            logger.warning(f"Kill-switch triggered: {reason}")
            return True, reason

        if consec_losses >= self._limits.max_consecutive_losses:
            reason = (
                f"Consecutive losses {consec_losses} >= threshold "
                f"{self._limits.max_consecutive_losses}"
            )
            logger.warning(f"Kill-switch triggered: {reason}")
            return True, reason

        return False, "ok"

    # ------------------------------------------------------------------
    # Performance metrics calculator
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_metrics(trades: list[dict]) -> dict:
        """
        Compute strategy performance metrics from a list of closed trade dicts.

        Each trade dict must have:
            - pnl (float)
            - outcome ('win' | 'loss' | 'breakeven')

        Returns:
            Dict with: total_trades, wins, losses, win_rate, total_pnl,
                       avg_win, avg_loss, profit_factor, max_drawdown,
                       sharpe_ratio, consecutive_losses.
        """
        if not trades:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "consecutive_losses": 0,
            }

        pnls = [float(t.get("pnl", 0.0)) for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        total_trades = len(trades)
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = n_wins / total_trades if total_trades else 0.0
        total_pnl = sum(pnls)
        avg_win = sum(wins) / n_wins if wins else 0.0
        avg_loss = sum(losses) / n_losses if losses else 0.0
        profit_factor = (
            sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
        )

        # Max drawdown (peak-to-trough on cumulative PnL)
        import numpy as np
        cum_pnl = np.cumsum(pnls)
        peak = np.maximum.accumulate(cum_pnl)
        drawdowns = (cum_pnl - peak) / np.where(peak != 0, np.abs(peak), 1)
        max_drawdown = float(abs(drawdowns.min())) if len(drawdowns) else 0.0

        # Sharpe ratio (annualised, assume 252 trading days, 15m bars ~ 26/day)
        if len(pnls) > 1:
            import statistics
            mean_r = statistics.mean(pnls)
            std_r = statistics.stdev(pnls)
            sharpe = (mean_r / std_r * (252 ** 0.5)) if std_r != 0 else 0.0
        else:
            sharpe = 0.0

        # Current consecutive losses (from most recent trades)
        consec = 0
        for t in reversed(trades):
            if float(t.get("pnl", 0.0)) < 0:
                consec += 1
            else:
                break

        return {
            "total_trades": total_trades,
            "wins": n_wins,
            "losses": n_losses,
            "win_rate": round(win_rate, 4),
            "total_pnl": round(total_pnl, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 4) if profit_factor != float("inf") else 999.0,
            "max_drawdown": round(max_drawdown, 4),
            "sharpe_ratio": round(sharpe, 4),
            "consecutive_losses": consec,
        }
