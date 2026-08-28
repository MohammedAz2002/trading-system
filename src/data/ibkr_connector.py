"""
Interactive Brokers connector via ib_insync.
Handles connection, historical data retrieval, order placement, and positions.
"""

import asyncio
from datetime import datetime
from typing import Optional

import pandas as pd
from ib_insync import (
    IB,
    Contract,
    Forex,
    Stock,
    Future,
    Crypto,
    BarData,
    MarketOrder,
    LimitOrder,
    Trade,
    util,
)
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger("ibkr")


def _cl_front_month() -> str:
    """Return the front-month CL expiry (YYYYMM). Rolls to next month after the 20th."""
    from datetime import datetime
    now = datetime.utcnow()
    if now.day > 20:
        month = now.month % 12 + 1
        year = now.year + (1 if now.month == 12 else 0)
    else:
        month = now.month
        year = now.year
    return f"{year}{month:02d}"


def _ng_front_month() -> str:
    """Return the front-month NG expiry (YYYYMM). Rolls to next month after the 25th."""
    from datetime import datetime
    now = datetime.utcnow()
    if now.day > 25:
        month = now.month % 12 + 1
        year = now.year + (1 if now.month == 12 else 0)
    else:
        month = now.month
        year = now.year
    return f"{year}{month:02d}"


# Symbols that require MIDPOINT for historical data (spot forex / metals).
_MIDPOINT_SYMBOLS = frozenset({
    "EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "XAGUSD",
})

# Symbols that require AGGTRADES for historical data (crypto on PAXOS).
_AGGTRADES_SYMBOLS = frozenset({
    "BTC", "ETH", "BTC-USD", "ETH-USD", "BTCUSD", "ETHUSD",
})

# Map non-stock symbols → IB contract factory
# Stocks fall through to the Stock() default in _get_contract.
_SYMBOL_MAP = {
    # Spot forex / precious metals
    "EURUSD":  lambda: Forex("EURUSD"),
    "GBPUSD":  lambda: Forex("GBPUSD"),
    "USDJPY":  lambda: Forex("USDJPY"),
    "XAUUSD":  lambda: Forex("XAUUSD"),
    "XAGUSD":  lambda: Forex("XAGUSD"),
    # Crypto (short names used by strategies; also keep legacy -USD aliases)
    "BTC":     lambda: Crypto("BTC", "PAXOS", "USD"),
    "ETH":     lambda: Crypto("ETH", "PAXOS", "USD"),
    "BTC-USD": lambda: Crypto("BTC", "PAXOS", "USD"),
    "ETH-USD": lambda: Crypto("ETH", "PAXOS", "USD"),
    # Futures
    "CL": lambda: Future(
        symbol="CL",
        lastTradeDateOrContractMonth=_cl_front_month(),
        exchange="NYMEX", currency="USD",
    ),
    "NG": lambda: Future(
        symbol="NG",
        lastTradeDateOrContractMonth=_ng_front_month(),
        exchange="NYMEX", currency="USD",
    ),
}

# Map timeframe strings → IB barSizeSetting
_TIMEFRAME_MAP = {
    "1m": "1 min",
    "5m": "5 mins",
    "15m": "15 mins",
    "1h": "1 hour",
    "4h": "4 hours",
    "1d": "1 day",
}


_FOREX_LOT_SYMBOLS = frozenset({
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
    "USDCHF", "NZDUSD", "EURGBP", "EURJPY", "GBPJPY",
})
_CRYPTO_LOT_SYMBOLS = frozenset({
    "BTC", "ETH", "BTC-USD", "ETH-USD", "BTCUSD", "ETHUSD",
})

_FOREX_MIN_UNITS  = 20_000   # IBKR paper minimum
_FOREX_MAX_UNITS  = 100_000  # 1 standard lot
_FOREX_LOT_STEP   = 1_000    # micro-lot granularity


def _sanitize_quantity(symbol: str, quantity: float) -> float:
    """
    Enforce asset-class lot rules before an order reaches IBKR.

    Forex  → integer multiple of 1,000 units, clamped [20,000 – 100,000]
    Crypto → 6 decimal places (fractional allowed)
    Stocks → whole number ≥ 1
    """
    sym = symbol.upper()
    if sym in _FOREX_LOT_SYMBOLS:
        units = round(quantity / _FOREX_LOT_STEP) * _FOREX_LOT_STEP
        units = max(_FOREX_MIN_UNITS, min(_FOREX_MAX_UNITS, units))
        return float(units)
    if sym in _CRYPTO_LOT_SYMBOLS:
        return round(float(quantity), 6)
    # Stocks / ETFs / futures
    return max(1.0, float(int(quantity)))


class IBKRConnector:
    """
    Async-friendly wrapper around ib_insync.IB.
    All public methods are coroutines and handle reconnection transparently.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._ib = IB()
        self._connected = False

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Connect to IB Gateway / TWS. Retries up to 5 times."""
        for attempt in range(1, 6):
            try:
                await self._ib.connectAsync(
                    host=self._config.IBKR_HOST,
                    port=self._config.IBKR_PORT,
                    clientId=self._config.IBKR_CLIENT_ID,
                    timeout=20,
                )
                self._connected = True
                logger.info(
                    f"Connected to IBKR at {self._config.IBKR_HOST}:{self._config.IBKR_PORT} "
                    f"(clientId={self._config.IBKR_CLIENT_ID})"
                )
                await self._verify_permissions()
                return
            except PermissionError:
                raise   # Don't retry permission errors — fix required first
            except Exception as exc:
                logger.warning(f"IBKR connect attempt {attempt}/5 failed: {exc}")
                if attempt < 5:
                    await asyncio.sleep(5 * attempt)
        raise ConnectionError("Failed to connect to IBKR after 5 attempts")

    async def _verify_permissions(self) -> None:
        """
        Verify that the connected session has both read and trading permissions.
        Logs a clear, actionable error if anything is missing.
        """
        # ── Read permission: account summary ──────────────────────────────
        try:
            summary = await self.get_account_summary()
            net_liq = summary.get("net_liquidation", 0.0)
            logger.info(f"✅ Read permission OK — NetLiquidation: ${net_liq:,.2f}")
        except Exception as exc:
            logger.error(f"❌ Read permission check failed: {exc}")
            self._log_permission_help()
            raise PermissionError(f"IBKR read permission denied: {exc}") from exc

        # ── Trading permission: place + cancel a zero-qty test ─────────────
        # ib_insync doesn't expose a dry-run; instead check that the account
        # is not flagged read-only via accountValues tag "TradingTypeS".
        try:
            read_only = False
            for item in self._ib.accountValues():
                if item.tag == "TradingTypeS" and "READONLYAPI" in str(item.value).upper():
                    read_only = True
                    break

            # Fallback: check ib.client.serverVersion — read-only sessions
            # still connect but order submissions immediately error.
            managed = self._ib.managedAccounts()
            if not managed:
                raise RuntimeError("No managed accounts returned — may be read-only")

            if read_only:
                logger.error("❌ Account is in READ-ONLY API mode — orders will be rejected")
                self._log_permission_help()
                raise PermissionError("IBKR API is set to read-only. Enable trading in TWS/Gateway settings.")

            logger.info(f"✅ Trading permission OK — managed accounts: {managed}")

        except PermissionError:
            raise
        except Exception as exc:
            # Non-fatal: warn but don't abort — some paper accounts don't expose TradingTypeS
            logger.warning(f"⚠️  Could not verify trading permission (non-fatal): {exc}")
            logger.warning("   If orders are rejected, see TWS API settings below.")
            self._log_permission_help()

    @staticmethod
    def _log_permission_help() -> None:
        logger.error("=" * 60)
        logger.error("⚠️  IBKR API PERMISSIONS — HOW TO FIX")
        logger.error("=" * 60)
        logger.error("1. Open TWS or IB Gateway")
        logger.error("2. Go to:  Edit → Global Configuration → API → Settings")
        logger.error("3. Check:  ✅ 'Enable ActiveX and Socket Clients'")
        logger.error("4. Uncheck: ❌ 'Read-Only API'  (if checked, orders are blocked)")
        logger.error("5. Trusted IPs: add  127.0.0.1")
        logger.error("6. Click OK, then restart TWS/Gateway")
        logger.error("")
        logger.error("For PAPER account (DUP255569):")
        logger.error("   Log into paper account TWS separately — settings are")
        logger.error("   independent from your live account.")
        logger.error("=" * 60)

    async def disconnect(self) -> None:
        """Gracefully disconnect."""
        if self._connected:
            self._ib.disconnect()
            self._connected = False
            logger.info("Disconnected from IBKR")

    async def _ensure_connected(self) -> None:
        if not self._ib.isConnected():
            logger.warning("IBKR connection lost — reconnecting…")
            self._connected = False
            await self.connect()

    # ------------------------------------------------------------------
    # Contract resolution
    # ------------------------------------------------------------------

    def _get_contract(self, symbol: str) -> Contract:
        factory = _SYMBOL_MAP.get(symbol)
        if factory is not None:
            return factory()
        # Default: treat as a US stock on SMART routing
        return Stock(symbol, "SMART", "USD")

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    async def get_historical_bars(
        self,
        symbol: str,
        timeframe: str = "15m",
        duration: str = "5 D",
        use_rth: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV bars from IBKR.

        Args:
            symbol: Symbol string (e.g. 'XAUUSD', 'BTC-USD').
            timeframe: Bar size (e.g. '15m', '1h', '4h').
            duration: IB duration string (e.g. '5 D', '1 M').
            use_rth: Regular trading hours only.

        Returns:
            DataFrame with columns: open, high, low, close, volume, timestamp (index).
        """
        await self._ensure_connected()

        ib_timeframe = _TIMEFRAME_MAP.get(timeframe)
        if ib_timeframe is None:
            raise ValueError(f"Unknown timeframe '{timeframe}'. Options: {list(_TIMEFRAME_MAP)}")

        contract = self._get_contract(symbol)

        try:
            bars: list[BarData] = await self._ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=ib_timeframe,
                whatToShow=(
                    "AGGTRADES" if symbol in _AGGTRADES_SYMBOLS else
                    "MIDPOINT"  if symbol in _MIDPOINT_SYMBOLS  else
                    "TRADES"
                ),
                useRTH=use_rth,
                formatDate=1,
            )
        except Exception as exc:
            logger.error(f"Failed to fetch historical bars for {symbol}/{timeframe}: {exc}")
            raise

        if not bars:
            logger.warning(f"No bars returned for {symbol}/{timeframe}")
            return pd.DataFrame()

        df = util.df(bars)
        df = df.rename(columns={"date": "timestamp"})
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp").sort_index()

        # Coerce numeric types
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        logger.debug(f"Fetched {len(df)} bars for {symbol}/{timeframe}")
        return df

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    async def place_order(
        self,
        symbol: str,
        action: str,
        quantity: float,
        order_type: str = "MKT",
        limit_price: Optional[float] = None,
    ) -> Optional[Trade]:
        """
        Place an order with IBKR.

        Args:
            symbol: Trading symbol.
            action: 'BUY' or 'SELL'.
            quantity: Number of units / contracts.
            order_type: 'MKT' or 'LMT'.
            limit_price: Required when order_type='LMT'.

        Returns:
            ib_insync Trade object, or None on failure.
        """
        await self._ensure_connected()

        action = action.upper()
        if action not in ("BUY", "SELL"):
            raise ValueError(f"action must be 'BUY' or 'SELL', got '{action}'")

        # ── Quantity sanitization (safety net before the order hits IBKR) ──
        quantity = _sanitize_quantity(symbol, quantity)
        if quantity <= 0:
            logger.error(f"Quantity resolved to 0 for {symbol} — order aborted")
            return None

        contract = self._get_contract(symbol)

        if order_type == "MKT":
            order = MarketOrder(action, quantity)
        elif order_type == "LMT":
            if limit_price is None:
                raise ValueError("limit_price is required for LMT orders")
            order = LimitOrder(action, quantity, limit_price)
        else:
            raise ValueError(f"Unsupported order_type '{order_type}'")

        try:
            trade = self._ib.placeOrder(contract, order)
            logger.info(
                f"Order placed: {action} {quantity} {symbol} @ {order_type}"
                + (f" {limit_price}" if limit_price else "")
            )
            # Give IB a moment to acknowledge
            await asyncio.sleep(1)
            return trade
        except Exception as exc:
            logger.error(f"Failed to place order for {symbol}: {exc}")
            return None

    # ------------------------------------------------------------------
    # Account / Position queries
    # ------------------------------------------------------------------

    async def get_open_positions(self) -> list[dict]:
        """
        Return all open positions as a list of dicts.

        Returns:
            List of dicts with keys: symbol, action, quantity, avg_cost, market_value, unrealized_pnl.
        """
        await self._ensure_connected()

        positions = self._ib.positions()
        result = []
        for pos in positions:
            result.append({
                "symbol": pos.contract.symbol,
                "action": "LONG" if pos.position > 0 else "SHORT",
                "quantity": abs(pos.position),
                "avg_cost": pos.avgCost,
                "market_value": getattr(pos, "marketValue", None),
                "unrealized_pnl": getattr(pos, "unrealizedPNL", None),
            })
        return result

    async def get_account_summary(self) -> dict:
        """
        Return key account metrics.

        Returns:
            Dict with keys: net_liquidation, available_funds, total_cash, unrealized_pnl.
        """
        await self._ensure_connected()

        tag_map = {
            "NetLiquidation": "net_liquidation",
            "AvailableFunds": "available_funds",
            "TotalCashValue": "total_cash",
            "UnrealizedPnL": "unrealized_pnl",
        }
        result: dict[str, float] = {v: 0.0 for v in tag_map.values()}

        for item in self._ib.accountValues():
            key = tag_map.get(item.tag)
            if key:
                try:
                    result[key] = float(item.value)
                except ValueError:
                    pass

        logger.debug(f"Account summary: {result}")
        return result
