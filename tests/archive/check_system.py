"""
System Health Check — verify all connections and data flow.

Run:
    python check_system.py
"""

import asyncio
import json
from pathlib import Path


async def check_all_systems() -> None:
    print("=" * 60)
    print("TRADING SYSTEM HEALTH CHECK")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Configuration
    # ------------------------------------------------------------------
    print("\n1. Configuration:")
    try:
        from src.config import config
        print(f"   OK  IBKR Host:      {config.IBKR_HOST}:{config.IBKR_PORT}")
        print(f"   OK  IBKR Account:   {config.IBKR_ACCOUNT or '(not set)'}")
        print(f"   OK  Paper Trading:  {config.PAPER_TRADING}")
        print(f"   OK  Gemini API:     {'SET' if config.GEMINI_API_KEY else 'MISSING'}")
        print(f"   OK  Supabase URL:   {'SET' if config.SUPABASE_URL else 'MISSING'}")
        print(f"   OK  Supabase Key:   {'SET' if config.SUPABASE_KEY else 'MISSING'}")
        print(f"   OK  Initial Cap:    ${config.INITIAL_CAPITAL:,.0f}")
    except Exception as exc:
        print(f"   !!  Config Error: {exc}")

    # ------------------------------------------------------------------
    # 2. IBKR connection
    # ------------------------------------------------------------------
    print("\n2. IBKR Connection:")
    ibkr = None
    try:
        from src.data.ibkr_connector import IBKRConnector
        ibkr = IBKRConnector(config)
        await ibkr.connect()
        print("   OK  Connected to IBKR")

        summary = await ibkr.get_account_summary()
        bal = summary.get("net_liquidation", 0)
        avail = summary.get("available_funds", 0)
        print(f"   OK  Net Liquidation: ${bal:,.2f}")
        print(f"   OK  Available Funds: ${avail:,.2f}")

        positions = await ibkr.get_open_positions()
        print(f"   OK  Open Positions:  {len(positions)}")
        for p in positions:
            print(f"        {p['symbol']:<10} {p['action']}  qty={p['quantity']}")

    except Exception as exc:
        print(f"   !!  IBKR Error: {exc}")
    finally:
        if ibkr:
            try:
                await ibkr.disconnect()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 3. Database
    # ------------------------------------------------------------------
    print("\n3. Database (Supabase):")
    try:
        from src.data.database import Database
        db = Database(config)
        db.connect()
        print("   OK  Supabase connected")

        all_trades = db._client.table("trades").select("id, pnl, outcome").execute()
        rows = all_trades.data or []
        total_pnl = sum(float(r["pnl"]) for r in rows if r.get("pnl") is not None)
        wins = sum(1 for r in rows if r.get("outcome") == "win")
        print(f"   OK  Total trades:    {len(rows)}")
        print(f"   OK  Total P&L:       ${total_pnl:,.2f}")
        print(f"   OK  Win trades:      {wins}")

        today_trades = db.get_trades_today()
        print(f"   OK  Today's trades:  {len(today_trades)}")

    except Exception as exc:
        print(f"   !!  Database Error: {exc}")

    # ------------------------------------------------------------------
    # 4. News AI (Gemini)
    # ------------------------------------------------------------------
    print("\n4. News AI (Gemini):")
    try:
        from src.models.news_analyzer import NewsAnalyzer
        analyzer = NewsAnalyzer(config)
        print(f"   OK  NewsAnalyzer ready (model: gemini-2.5-flash)")
        print("   --  Skipping live API call to preserve quota")
        print(f"   OK  API key:         {'SET' if config.GEMINI_API_KEY else 'MISSING'}")
    except Exception as exc:
        print(f"   !!  Gemini Error: {exc}")

    # ------------------------------------------------------------------
    # 5. Web dashboard
    # ------------------------------------------------------------------
    print("\n5. Web Dashboard:")
    root = Path(__file__).parent
    dashboard_html = root / "dashboard.html"
    dashboard_data = root / "dashboard_data.json"

    if dashboard_html.exists():
        size = dashboard_html.stat().st_size
        print(f"   OK  dashboard.html   ({size:,} bytes)")
    else:
        print("   !!  dashboard.html   NOT FOUND")

    if dashboard_data.exists():
        try:
            with open(dashboard_data) as fh:
                data = json.load(fh)
            ts = data.get("timestamp", "unknown")
            n_pos = len(data.get("positions", []))
            conn = data.get("connected", {})
            print(f"   OK  dashboard_data.json  last_update={ts}")
            print(f"   OK  Open positions:       {n_pos}")
            print(f"   OK  Connection status:    {conn}")
        except Exception as exc:
            print(f"   !!  dashboard_data.json parse error: {exc}")
    else:
        print("   --  dashboard_data.json  not generated yet (start web_api.py first)")

    # ------------------------------------------------------------------
    # 6. Strategies
    # ------------------------------------------------------------------
    print("\n6. Strategies:")
    try:
        from src.utils.risk_manager import RiskManager, RiskLimits
        from src.strategies.trend_following import TrendFollowingStrategy
        from src.strategies.mean_reversion import MeanReversionStrategy
        from src.strategies.breakout import BreakoutStrategy
        from src.strategies.momentum import MomentumStrategy
        from src.strategies.volume_breakout import VolumeBreakoutStrategy
        from src.strategies.fibonacci_pullback import FibonacciPullbackStrategy
        from src.strategies.smart_money_flow import SmartMoneyFlowStrategy

        rm = RiskManager(RiskLimits(
            account_risk_pct=config.RISK_PER_TRADE,
            max_drawdown_pct=config.MAX_DRAWDOWN_PCT,
            max_consecutive_losses=config.MAX_CONSECUTIVE_LOSSES,
            max_position_size_pct=config.MAX_POSITION_SIZE_PCT,
        ))
        strategies = [
            TrendFollowingStrategy(rm),
            MeanReversionStrategy(rm),
            BreakoutStrategy(rm),
            MomentumStrategy(rm),
            VolumeBreakoutStrategy(rm),
            FibonacciPullbackStrategy(rm),
            SmartMoneyFlowStrategy(rm),
        ]
        print(f"   OK  Loaded {len(strategies)} strategies")
        for s in strategies:
            status = "ON " if s.enabled else "OFF"
            print(f"   [{status}] {s.name:<20} {len(s.SUPPORTED_SYMBOLS)} symbols: {s.SUPPORTED_SYMBOLS}")
    except Exception as exc:
        print(f"   !!  Strategy Error: {exc}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("HEALTH CHECK COMPLETE")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(check_all_systems())
