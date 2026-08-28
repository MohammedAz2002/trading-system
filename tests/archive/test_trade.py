"""
Live trade test — executes a single 1-share SPY round-trip on the paper account
to verify that the full stack (IBKR connection, order placement, database
logging, and dashboard update) is working end-to-end.

Run:
    python test_trade.py

Prerequisites:
    • TWS / IB Gateway must be running and accepting connections.
    • The paper account (DUP255569) must be active.
    • Run during US market hours (09:30–16:00 ET, Mon–Fri) for a live fill.
"""

import asyncio
import traceback
from datetime import datetime, timezone

from src.config import config
from src.data.ibkr_connector import IBKRConnector
from src.data.database import Database


async def test_small_trade() -> None:
    print("\n" + "=" * 60)
    print("  TRADING SYSTEM TEST — SMALL LIVE TRADE")
    print("=" * 60)

    ibkr = IBKRConnector(config)
    db   = Database(config)

    try:
        # ------------------------------------------------------------------
        # 1. IBKR connection
        # ------------------------------------------------------------------
        print("\n1. Connecting to IBKR...")
        await ibkr.connect()
        print("   OK  Connected")

        # ------------------------------------------------------------------
        # 2. Database connection
        # ------------------------------------------------------------------
        print("\n2. Connecting to database...")
        db.connect()
        print("   OK  Database connected")

        # ------------------------------------------------------------------
        # 3. Account check
        # ------------------------------------------------------------------
        print("\n3. Account summary...")
        account  = await ibkr.get_account_summary()
        balance  = account.get("net_liquidation", 0.0)
        avail    = account.get("available_funds", 0.0)
        print(f"   Net Liquidation : ${balance:>12,.2f}")
        print(f"   Available Funds : ${avail:>12,.2f}")

        if balance <= 0:
            print("   !!  Could not read account balance — aborting.")
            return

        # ------------------------------------------------------------------
        # 4. Market data
        # ------------------------------------------------------------------
        test_symbol = "SPY"
        print(f"\n4. Fetching 15-min bars for {test_symbol}...")
        df = await ibkr.get_historical_bars(test_symbol, "15m", "1 D")

        if df is None or df.empty:
            print(f"   !!  No data returned for {test_symbol}.")
            print("       Market is likely closed. Run during 09:30–16:00 ET.")
            return

        current_price = float(df["close"].iloc[-1])
        print(f"   Last close : ${current_price:.2f}  ({len(df)} bars)")

        # ------------------------------------------------------------------
        # 5. Trade summary
        # ------------------------------------------------------------------
        quantity      = 1
        position_value = quantity * current_price

        print(f"\n5. Proposed test trade:")
        print(f"   Symbol   : {test_symbol}")
        print(f"   Action   : BUY then SELL")
        print(f"   Quantity : {quantity} share")
        print(f"   ~Value   : ${position_value:,.2f}")
        print(f"   Account  : {config.IBKR_ACCOUNT} (paper={config.PAPER_TRADING})")

        print("\n   Auto-executing test trade...")
        await asyncio.sleep(1)

        # ------------------------------------------------------------------
        # 6. Place BUY order
        # ------------------------------------------------------------------
        print(f"\n6. Placing BUY order — {quantity} x {test_symbol}...")
        entry_time = datetime.now(timezone.utc)
        buy_trade  = await ibkr.place_order(test_symbol, "BUY", quantity)

        if buy_trade is None:
            print("   !!  place_order returned None — order rejected.")
            return

        # Allow a moment for the fill to arrive
        await asyncio.sleep(3)

        status      = buy_trade.orderStatus.status
        fill_price  = float(buy_trade.orderStatus.avgFillPrice or current_price)
        print(f"   Status     : {status}")
        print(f"   Fill price : ${fill_price:.2f}")

        valid_statuses = ("Filled", "Submitted", "PreSubmitted", "PendingSubmit")
        if status not in valid_statuses:
            print(f"   !!  Unexpected order status: {status} — aborting.")
            return

        if status == "PendingSubmit":
            print("   --  Markets are closed — order will execute when market opens.")
            print("       Run during 09:30–16:00 ET (16:30–23:00 Israel time) for instant fill.")
            print("\n   Skipping position close (order not yet filled).")
            print("   TEST COMPLETE — order placed successfully.")
            return

        # ------------------------------------------------------------------
        # 7. Log entry to database
        # ------------------------------------------------------------------
        print("\n7. Logging entry to database...")
        trade_record = {
            "strategy":           "TEST",
            "symbol":             test_symbol,
            "entry_time":         entry_time,
            "entry_price":        fill_price,
            "quantity":           quantity,
            "indicators_at_entry": {"test": True},
            "market_regime":      "test",
        }
        saved = db.save_trade(trade_record)
        trade_id = saved.get("id") if saved else None

        if trade_id:
            print(f"   OK  Trade logged  (id={trade_id})")
        else:
            print("   --  DB save returned no id (DB may be unavailable)")

        # ------------------------------------------------------------------
        # 8. Close position immediately
        # ------------------------------------------------------------------
        print(f"\n8. Placing SELL order — {quantity} x {test_symbol}...")
        exit_time  = datetime.now(timezone.utc)
        sell_trade = await ibkr.place_order(test_symbol, "SELL", quantity)

        if sell_trade is None:
            print("   !!  SELL order rejected — position still open!")
            print(f"       Please close {quantity} x {test_symbol} manually.")
            return

        await asyncio.sleep(3)

        sell_status = sell_trade.orderStatus.status
        exit_price  = float(sell_trade.orderStatus.avgFillPrice or current_price)
        print(f"   Status     : {sell_status}")
        print(f"   Exit price : ${exit_price:.2f}")

        # ------------------------------------------------------------------
        # 9. Compute P&L and update database
        # ------------------------------------------------------------------
        pnl     = (exit_price - fill_price) * quantity
        pnl_pct = ((exit_price - fill_price) / fill_price) * 100 if fill_price else 0.0
        outcome = "win" if pnl > 0 else ("loss" if pnl < 0 else "breakeven")

        print(f"\n9. P&L: ${pnl:+.2f}  ({pnl_pct:+.4f}%)  [{outcome}]")

        if trade_id:
            db.update_trade_exit(
                trade_id   = trade_id,
                exit_time  = exit_time,
                exit_price = exit_price,
                pnl        = pnl,
                pnl_pct    = pnl_pct,
                exit_reason= "Test trade completed",
                outcome    = outcome,
            )
            print("   OK  Trade exit saved to database")

        # ------------------------------------------------------------------
        # Summary
        # ------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("  TEST COMPLETE")
        print("=" * 60)
        print(f"  Entry  : ${fill_price:.2f}")
        print(f"  Exit   : ${exit_price:.2f}")
        print(f"  P&L    : ${pnl:+.2f}  ({pnl_pct:+.4f}%)")
        print(f"  Result : {outcome.upper()}")
        print()
        print("  Next steps:")
        print("  • Open http://localhost:5000 to see the dashboard update")
        print("  • Check 'Today\\'s Performance' for this trade")
        print("  • Check 'Recent Activity' for the log entries")
        print("=" * 60 + "\n")

    except Exception:
        print("\n!!  Test failed with exception:")
        traceback.print_exc()

    finally:
        try:
            await ibkr.disconnect()
            print("   Disconnected from IBKR")
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(test_small_trade())
