"""
Asset connectivity test — verifies that IBKR can fetch bars for every
instrument used by the trading strategies.

Run:
    python test_assets.py

Requires TWS / IB Gateway to be running and accepting connections.
"""

import asyncio
from src.data.ibkr_connector import IBKRConnector
from src.config import config


TEST_SYMBOLS = {
    "Forex":       ["EURUSD", "GBPUSD", "USDJPY"],
    "Metals":      ["XAUUSD", "XAGUSD"],
    "Commodities": ["CL", "NG"],
    "Crypto":      ["BTC", "ETH"],
    "Stocks":      ["AAPL", "MSFT", "NVDA", "TSLA", "AMD", "GOOGL"],
    "ETFs":        ["SPY", "QQQ", "DIA", "VXX"],
}


async def test_all_assets() -> None:
    ibkr = IBKRConnector(config)
    await ibkr.connect()

    passed = 0
    failed = 0

    for category, symbols in TEST_SYMBOLS.items():
        print(f"\n  {category}:")
        for symbol in symbols:
            try:
                df = await ibkr.get_historical_bars(symbol, "15m", "1 D")
                if df is not None and not df.empty:
                    last_close = df["close"].iloc[-1]
                    print(f"    OK  {symbol:<10} {len(df):>4} bars  last={last_close:.5g}")
                    passed += 1
                else:
                    print(f"    --  {symbol:<10} no data returned")
                    failed += 1
            except Exception as exc:
                print(f"    !!  {symbol:<10} ERROR: {exc}")
                failed += 1

    print(f"\n  Results: {passed} passed, {failed} failed\n")
    await ibkr.disconnect()


if __name__ == "__main__":
    asyncio.run(test_all_assets())
