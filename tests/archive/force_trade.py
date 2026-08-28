"""
Force a test trade to verify the system works end-to-end.

Usage:
    python force_trade.py

Places a market BUY of 1 SPY share, waits for fill confirmation,
then logs the trade to the database.  Run this ONCE to confirm the
full pipeline (IBKR connection → order execution → DB write) works
before relying on the automated strategy cycle.
"""

import asyncio
from datetime import datetime, timezone

from src.config import config
from src.data.ibkr_connector import IBKRConnector
from src.data.database import Database
from src.utils.logger import setup_logging, get_logger

setup_logging(level="DEBUG")
logger = get_logger("force_trade")


async def force_spy_trade() -> None:
    logger.warning("=" * 60)
    logger.warning("🚨 FORCING TEST TRADE — SPY BUY (1 share)")
    logger.warning("=" * 60)

    ibkr = IBKRConnector(config)
    db = Database(config)

    try:
        # Connect
        await ibkr.connect()
        db.connect()

        # Get current SPY price
        df = await ibkr.get_historical_bars("SPY", "1m", "1 D")
        if df is None or df.empty:
            logger.error("Could not fetch SPY bars — aborting")
            return
        current_price = float(df["close"].iloc[-1])
        logger.info(f"Current SPY price: ${current_price:.2f}")

        # Place a market BUY of 1 share
        trade = await ibkr.place_order("SPY", "BUY", 1, order_type="MKT")
        if trade is None:
            logger.error("place_order returned None — order not submitted")
            return

        # Wait up to 10 s for acknowledgement
        for _ in range(10):
            await asyncio.sleep(1)
            status = trade.orderStatus.status
            logger.info(f"Order status: {status}")
            if status in ("Filled", "Submitted", "PreSubmitted"):
                break

        status = trade.orderStatus.status
        fill_price = trade.orderStatus.avgFillPrice or current_price

        if status in ("Filled", "Submitted", "PreSubmitted"):
            logger.info(f"✅ TRADE ACCEPTED — status={status}  fill=${fill_price:.2f}")

            # Log to database
            trade_record = {
                "strategy": "FORCED_TEST",
                "symbol": "SPY",
                "entry_time": datetime.now(timezone.utc).isoformat(),
                "entry_price": fill_price,
                "quantity": 1,
                "exit_time": None,
                "exit_price": None,
                "pnl": None,
                "pnl_pct": None,
                "indicators_at_entry": {"test": True, "forced": True},
                "market_regime": "test",
                "exit_reason": None,
                "outcome": None,
            }

            try:
                result = db.save_trade(trade_record)
                trade_id = result.get("id", "unknown")
                logger.info(f"✅ Logged to database — Trade ID: {trade_id}")
                logger.info("🎉 SYSTEM WORKS END-TO-END!")
            except Exception as exc:
                logger.error(f"DB write failed: {exc}")
                logger.info("Trade executed on IBKR but NOT saved to DB — check DB connection")

        else:
            logger.error(f"❌ Trade not confirmed — final status: {status}")
            logger.error("Check TWS/Gateway logs for rejection reason")

    except Exception as exc:
        logger.error(f"Unexpected error: {exc}")
        import traceback
        traceback.print_exc()

    finally:
        await ibkr.disconnect()


if __name__ == "__main__":
    asyncio.run(force_spy_trade())
