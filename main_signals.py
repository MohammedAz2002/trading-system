"""
Signals-only orchestrator — NO broker, NO database, NO order execution.
Fetches Yahoo data every 5 minutes, runs your existing strategies,
and sends entry signals to Telegram.

Run:
    python -m src.main_signals
"""

import time
from datetime import datetime, timezone

from src.utils.logger import setup_logging, get_logger
from src.utils.risk_manager import RiskManager, RiskLimits
from src.indicators.technical import apply_all_indicators
from src.data import yahoo_data
from src.utils import telegram_notifier as tg

from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.volume_breakout import VolumeBreakoutStrategy
from src.strategies.fibonacci_pullback import FibonacciPullbackStrategy
from src.strategies.smart_money_flow import SmartMoneyFlowStrategy

logger = get_logger("main_signals")

CYCLE_SECONDS = 5 * 60          # check every 5 minutes
COOLDOWN_SECONDS = 4 * 3600     # don't repeat same signal for 4 hours

# Mohammed's instruments
SYMBOLS = ["XAUUSD", "XPTUSD", "EURUSD", "GBPUSD", "USDJPY", "INTC", "GOOGL"]

# Strategies that need real volume — skipped for forex (Yahoo forex has none)
VOLUME_STRATEGIES = {"Breakout", "VolumeBreakout", "SmartMoneyFlow"}


def build_strategies() -> list:
    try:
        limits = RiskLimits()                      # use dataclass defaults
    except TypeError:
        limits = RiskLimits(                       # fallback if no defaults
            account_risk_pct=1.0, max_drawdown_pct=10.0,
            max_consecutive_losses=3, max_position_size_pct=10.0,
        )
    rm = RiskManager(limits)
    return [
        TrendFollowingStrategy(rm),
        MeanReversionStrategy(rm),
        BreakoutStrategy(rm),
        MomentumStrategy(rm),
        VolumeBreakoutStrategy(rm),
        FibonacciPullbackStrategy(rm),
        SmartMoneyFlowStrategy(rm),
    ]


def main() -> None:
    setup_logging(level="INFO", log_file="signals.log")
    strategies = build_strategies()
    last_sent: dict[str, float] = {}   # "Strategy:SYMBOL:direction" -> unix time

    tg.send("✅ Signal bot started — watching: " + ", ".join(SYMBOLS))
    logger.info(f"Started. Symbols={SYMBOLS}, cycle={CYCLE_SECONDS}s")

    while True:
        cycle_start = time.time()
        for symbol in SYMBOLS:
            try:
                df15 = yahoo_data.fetch_15m(symbol)
                if df15.empty or len(df15) < 30:
                    logger.warning(f"{symbol}: no/insufficient 15m data — skipped")
                    continue
                df4h = yahoo_data.fetch_4h(symbol)
                df15 = apply_all_indicators(df15)
                if not df4h.empty:
                    df4h = apply_all_indicators(df4h)
                symbol_has_vol = yahoo_data.has_volume(df15)

                for strat in strategies:
                    if symbol not in strat.SUPPORTED_SYMBOLS:
                        continue
                    if strat.name in VOLUME_STRATEGIES and not symbol_has_vol:
                        continue  # forex has no volume on Yahoo

                    try:
                        sig = strat.check_entry_signal(df15, "15m", df4h if not df4h.empty else None)
                    except Exception as exc:
                        logger.error(f"{strat.name}/{symbol} signal error: {exc}")
                        continue

                    if not sig.signal:
                        continue

                    key = f"{strat.name}:{symbol}:{sig.direction}"
                    now = time.time()
                    if now - last_sent.get(key, 0) < COOLDOWN_SECONDS:
                        continue  # already alerted recently

                    msg = tg.format_signal(
                        strat.name, symbol, sig.direction or "long",
                        sig.entry_price, sig.stop_loss, sig.take_profit, sig.reason,
                    )
                    if tg.send(msg):
                        last_sent[key] = now
                        logger.info(f"SIGNAL SENT: {key} @ {sig.entry_price:.4f}")

            except Exception as exc:
                logger.error(f"Cycle error for {symbol}: {exc}", exc_info=True)

        elapsed = time.time() - cycle_start
        sleep_for = max(10, CYCLE_SECONDS - elapsed)
        logger.info(f"Cycle done in {elapsed:.0f}s "
                    f"({datetime.now(timezone.utc):%H:%M} UTC). Sleeping {sleep_for:.0f}s.")
        time.sleep(sleep_for)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        tg.send("🛑 Signal bot stopped.")
        logger.info("Stopped by user.")
