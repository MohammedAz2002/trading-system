"""
Trading System Monitor
Refreshes every 10 seconds. Run with: python monitor.py
"""

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.config import config

LOG_FILE = Path(config.LOG_FILE)
REFRESH_SECONDS = 10


# ── helpers ──────────────────────────────────────────────────────────────────

def clear():
    os.system("cls" if os.name == "nt" else "clear")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def tail(path: Path, lines: int = 12) -> list[str]:
    if not path.exists():
        return ["(log file not found)"]
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        all_lines = f.readlines()
    return [l.rstrip() for l in all_lines[-lines:]]


# ── data fetchers ─────────────────────────────────────────────────────────────

def fetch_ibkr() -> dict:
    """Synchronously pull account summary and open positions from IB."""
    try:
        from ib_insync import IB
        ib = IB()
        ib.connect(config.IBKR_HOST, config.IBKR_PORT,
                   clientId=config.IBKR_CLIENT_ID + 99)  # separate clientId for monitor
        try:
            vals = {v.tag: v.value for v in ib.accountValues()
                    if v.tag in ("NetLiquidation", "AvailableFunds",
                                 "TotalCashValue", "UnrealizedPnL")}
            positions = [
                {
                    "symbol": p.contract.symbol,
                    "qty":    p.position,
                    "cost":   round(p.avgCost, 4),
                }
                for p in ib.positions()
            ]
        finally:
            ib.disconnect()
        return {"ok": True, "vals": vals, "positions": positions}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def fetch_supabase() -> dict:
    """Pull last 5 trades from Supabase."""
    try:
        from supabase import create_client
        sb = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
        rows = (
            sb.table("trades")
            .select("strategy,symbol,entry_time,exit_time,pnl,outcome")
            .order("entry_time", desc=True)
            .limit(5)
            .execute()
            .data
        )
        return {"ok": True, "trades": rows}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── display ───────────────────────────────────────────────────────────────────

SEP = "═" * 51


def render(ibkr: dict, db: dict, logs: list[str], countdown: int):
    clear()
    print(SEP)
    print(f"  TRADING MONITOR  │  {now_utc()}")
    print(SEP)

    # ── IBKR account ──────────────────────────────────────
    print("\n📊 IBKR ACCOUNT")
    if ibkr["ok"]:
        v = ibkr["vals"]
        print(f"  Net Liquidation : ${float(v.get('NetLiquidation', 0)):>14,.2f}")
        print(f"  Available Funds : ${float(v.get('AvailableFunds', 0)):>14,.2f}")
        print(f"  Total Cash      : ${float(v.get('TotalCashValue', 0)):>14,.2f}")
        pnl = float(v.get("UnrealizedPnL", 0))
        sign = "+" if pnl >= 0 else ""
        print(f"  Unrealized P&L  : {sign}${pnl:>13,.2f}")
    else:
        print(f"  ✗ {ibkr['error']}")

    # ── Open positions ────────────────────────────────────
    print("\n📈 OPEN POSITIONS")
    positions = ibkr.get("positions", []) if ibkr["ok"] else []
    if positions:
        print(f"  {'Symbol':<8} {'Qty':>10} {'Avg Cost':>12}")
        print(f"  {'-'*8} {'-'*10} {'-'*12}")
        for p in positions:
            print(f"  {p['symbol']:<8} {p['qty']:>10.4f} {p['cost']:>12.4f}")
    else:
        print("  (none)")

    # ── Recent trades ─────────────────────────────────────
    print("\n📋 RECENT TRADES (last 5)")
    if db["ok"]:
        trades = db.get("trades", [])
        if trades:
            for t in trades:
                pnl_str = ""
                if t.get("pnl") is not None:
                    p = float(t["pnl"])
                    pnl_str = f"  {'+'if p>=0 else ''}${p:.2f}"
                outcome = {"win": "✓", "loss": "✗", "breakeven": "~"}.get(
                    t.get("outcome", ""), "·"
                )
                ts = (t.get("entry_time") or "")[:16].replace("T", " ")
                print(f"  {outcome} {t.get('strategy','?'):<16} {t.get('symbol','?'):<6} {ts}{pnl_str}")
        else:
            print("  (no trades recorded yet)")
    else:
        print(f"  ✗ {db['error']}")

    # ── System status ─────────────────────────────────────
    from src.utils.filters import TradingFilters
    session_ok = TradingFilters.is_safe_trading_window()
    session_str = "OPEN (10:00-15:30 ET)" if session_ok else "CLOSED"
    print(f"\n⚙️  SYSTEM STATUS")
    print(f"  Session   : {session_str}")
    print(f"  Strategies: TrendFollowing · MeanReversion · Breakout · Momentum · VolumeBreakout")
    print(f"  Universe  : AAPL MSFT NVDA TSLA AMD GOOGL | SPY QQQ DIA IWM XLF XLE XLK VXX")
    print(f"  Filters   : Session · NewsWindow · Correlation · TrailingStop")

    # ── Log tail ──────────────────────────────────────────
    print(f"\n📄 RECENT LOG  ({LOG_FILE})")
    for line in logs:
        print(f"  {line}")

    # ── Footer ────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  🔄 Next refresh in: {countdown}s   │  Ctrl+C to exit")
    print(SEP)


# ── main loop ─────────────────────────────────────────────────────────────────

def main():
    ibkr_data: dict = {"ok": False, "error": "not fetched yet"}
    db_data:   dict = {"ok": False, "error": "not fetched yet"}

    try:
        while True:
            logs = tail(LOG_FILE)
            ibkr_data = fetch_ibkr()
            db_data   = fetch_supabase()

            for countdown in range(REFRESH_SECONDS, 0, -1):
                render(ibkr_data, db_data, logs, countdown)
                time.sleep(1)

    except KeyboardInterrupt:
        clear()
        print("Monitor stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
