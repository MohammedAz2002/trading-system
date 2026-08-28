"""
Supabase database operations.
Creates schema on first run and provides typed methods for all read/write operations.
"""

import json
from datetime import datetime, timezone
from typing import Any, Optional

from supabase import create_client, Client
from tenacity import retry, stop_after_attempt, wait_exponential  # used for reads only

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger("database")


# ---------------------------------------------------------------------------
# SQL Schema — executed once at startup if tables are absent
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
-- Trades: one row per completed trade
CREATE TABLE IF NOT EXISTS trades (
    id               BIGSERIAL PRIMARY KEY,
    strategy         TEXT        NOT NULL,
    symbol           TEXT        NOT NULL,
    entry_time       TIMESTAMPTZ NOT NULL,
    entry_price      NUMERIC     NOT NULL,
    exit_time        TIMESTAMPTZ,
    exit_price       NUMERIC,
    quantity         NUMERIC     NOT NULL DEFAULT 0,
    pnl              NUMERIC,
    pnl_pct          NUMERIC,
    indicators_at_entry JSONB,
    market_regime    TEXT,
    exit_reason      TEXT,
    outcome          TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Strategy daily performance metrics
CREATE TABLE IF NOT EXISTS strategy_metrics (
    id               BIGSERIAL PRIMARY KEY,
    strategy_name    TEXT        NOT NULL,
    date             DATE        NOT NULL,
    total_trades     INTEGER     NOT NULL DEFAULT 0,
    wins             INTEGER     NOT NULL DEFAULT 0,
    losses           INTEGER     NOT NULL DEFAULT 0,
    win_rate         NUMERIC,
    total_pnl        NUMERIC,
    avg_win          NUMERIC,
    avg_loss         NUMERIC,
    profit_factor    NUMERIC,
    sharpe_ratio     NUMERIC,
    max_drawdown     NUMERIC,
    best_asset       TEXT,
    worst_asset      TEXT,
    enabled          BOOLEAN     NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (strategy_name, date)
);

-- Raw market data (optional — for backtesting / AI training)
CREATE TABLE IF NOT EXISTS market_data (
    id        BIGSERIAL PRIMARY KEY,
    symbol    TEXT        NOT NULL,
    timeframe TEXT        NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    open      NUMERIC     NOT NULL,
    high      NUMERIC     NOT NULL,
    low       NUMERIC     NOT NULL,
    close     NUMERIC     NOT NULL,
    volume    NUMERIC     NOT NULL,
    UNIQUE (symbol, timeframe, timestamp)
);
"""


class Database:
    """
    Thin async-friendly wrapper around the Supabase Python client.
    Uses the synchronous client internally (Supabase Python SDK is sync).
    All methods are regular (blocking) — call from a thread pool if needed.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client: Optional[Client] = None

    def connect(self) -> None:
        """Initialise the Supabase client."""
        self._client = create_client(self._config.SUPABASE_URL, self._config.SUPABASE_KEY)
        logger.info("Supabase client initialised")

    def ensure_schema(self) -> None:
        """
        Create tables if they do not exist.
        Requires the service-role key or a user with DDL privileges.
        Supabase Python SDK doesn't expose raw SQL directly — we use the
        REST RPC endpoint via postgrest-py's rpc() or the management API.
        In practice, run the SQL via the Supabase dashboard once; this method
        attempts it via rpc('exec_sql') if available, otherwise logs the DDL.
        """
        if self._client is None:
            raise RuntimeError("Database not connected. Call connect() first.")

        # Attempt to run via custom RPC if the user has created one
        try:
            self._client.rpc("exec_sql", {"query": _SCHEMA_SQL}).execute()
            logger.info("Schema ensured via exec_sql RPC")
        except Exception:
            # Fallback: just log the SQL for the user to run manually
            logger.warning(
                "Could not auto-create schema (exec_sql RPC not available). "
                "Please run the following SQL in your Supabase SQL editor:\n"
                + _SCHEMA_SQL
            )

    def _check_client(self) -> Client:
        if self._client is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._client

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    def save_trade(self, trade_data: dict) -> dict:
        """
        Insert or update a trade record. Returns the saved row or {} on failure.
        Never raises — DB errors must not interrupt trading.
        """
        try:
            client = self._check_client()
            row = _serialise_datetimes(trade_data)
            if "indicators_at_entry" in row and isinstance(row["indicators_at_entry"], dict):
                row["indicators_at_entry"] = json.dumps(row["indicators_at_entry"])
            result = client.table("trades").upsert(row).execute()
            if result.data:
                logger.info(f"Trade saved: {trade_data.get('symbol')} / {trade_data.get('strategy')} (id={result.data[0].get('id')})")
                return result.data[0]
            return {}
        except Exception as exc:
            logger.warning(f"Could not save trade ({trade_data.get('symbol')} / {trade_data.get('strategy')}): {exc}")
            return {}

    def update_trade_exit(
        self,
        trade_id: int,
        exit_time: datetime,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        exit_reason: str,
        outcome: str,
    ) -> None:
        """Update an existing trade with exit details. Never raises."""
        try:
            client = self._check_client()
            client.table("trades").update({
                "exit_time": exit_time.isoformat(),
                "exit_price": exit_price,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "exit_reason": exit_reason,
                "outcome": outcome,
            }).eq("id", trade_id).execute()
            logger.info(f"Trade {trade_id} exit saved — pnl={pnl:+.2f} ({outcome})")
        except Exception as exc:
            logger.warning(f"Could not update trade {trade_id} exit: {exc}")

    def get_open_trades(self, strategy: Optional[str] = None) -> list[dict]:
        """Return trades without an exit_time (still open). Returns [] on failure."""
        try:
            client = self._check_client()
            query = client.table("trades").select("*").is_("exit_time", "null")
            if strategy:
                query = query.eq("strategy", strategy)
            result = query.execute()
            return result.data or []
        except Exception as exc:
            logger.warning(f"Could not fetch open trades: {exc}")
            return []

    def get_trades_today(self) -> list[dict]:
        """Return all trades (open or closed) entered today (UTC midnight onward). Returns [] on failure."""
        try:
            from datetime import timedelta
            client = self._check_client()
            today_midnight = datetime.now(timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0
            ).isoformat()
            result = (
                client.table("trades")
                .select("*")
                .gte("entry_time", today_midnight)
                .order("entry_time", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.warning(f"Could not fetch today's trades: {exc}")
            return []

    # ------------------------------------------------------------------
    # Strategy metrics
    # ------------------------------------------------------------------

    def save_strategy_metrics(self, strategy_name: str, metrics: dict) -> None:
        """Upsert daily strategy metrics. Never raises — metrics are non-critical."""
        try:
            client = self._check_client()
            today = datetime.now(timezone.utc).date().isoformat()
            row = {
                "strategy_name": strategy_name,
                "date":          metrics.get("date", today),
                "total_trades":  metrics.get("total_trades", 0),
                "wins":          metrics.get("wins", 0),
                "losses":        metrics.get("losses", 0),
                "win_rate":      metrics.get("win_rate"),
                "total_pnl":     metrics.get("total_pnl"),
                "avg_win":       metrics.get("avg_win"),
                "avg_loss":      metrics.get("avg_loss"),
                "profit_factor": metrics.get("profit_factor"),
                "sharpe_ratio":  metrics.get("sharpe_ratio"),
                "max_drawdown":  metrics.get("max_drawdown"),
                "best_asset":    metrics.get("best_asset"),
                "worst_asset":   metrics.get("worst_asset"),
                "enabled":       metrics.get("enabled", True),
            }
            client.table("strategy_metrics").upsert(
                row, on_conflict="strategy_name,date"
            ).execute()
            logger.debug(f"Metrics saved for {strategy_name} on {row['date']}")
        except Exception as exc:
            logger.warning(f"Could not save metrics for {strategy_name}: {exc}")

    def get_strategy_performance(self, strategy_name: str, days: int = 30) -> list[dict]:
        """Fetch the last N days of daily metrics for a strategy. Returns [] on failure."""
        try:
            from datetime import timedelta
            client = self._check_client()
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
            result = (
                client.table("strategy_metrics")
                .select("*")
                .eq("strategy_name", strategy_name)
                .gte("date", cutoff)
                .order("date", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.warning(f"Could not fetch performance for {strategy_name}: {exc}")
            return []

    def is_strategy_enabled(self, strategy_name: str) -> bool:
        """Return True if the strategy's most recent metric row has enabled=True. Defaults to True on failure."""
        try:
            client = self._check_client()
            result = (
                client.table("strategy_metrics")
                .select("enabled")
                .eq("strategy_name", strategy_name)
                .order("date", desc=True)
                .limit(1)
                .execute()
            )
            if result.data:
                return bool(result.data[0].get("enabled", True))
            return True
        except Exception as exc:
            logger.warning(f"Could not check enabled status for {strategy_name}: {exc}")
            return True  # fail open — don't disable strategies due to DB issues

    def disable_strategy(self, strategy_name: str) -> None:
        """Set enabled=False for today's metric row. Never raises."""
        try:
            client = self._check_client()
            today = datetime.now(timezone.utc).date().isoformat()
            client.table("strategy_metrics").upsert({
                "strategy_name": strategy_name,
                "date": today,
                "enabled": False,
            }).execute()
            logger.warning(f"Strategy '{strategy_name}' disabled in database")
        except Exception as exc:
            logger.warning(f"Could not disable {strategy_name} in database: {exc}")

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    def save_market_data(self, symbol: str, timeframe: str, df) -> int:
        """Bulk-upsert market data bars. Returns rows saved, or 0 on failure."""
        try:
            client = self._check_client()
            records = []
            for ts, row in df.iterrows():
                records.append({
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "timestamp": ts.isoformat(),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                })
            if not records:
                return 0
            chunk_size = 500
            total = 0
            for i in range(0, len(records), chunk_size):
                client.table("market_data").upsert(records[i : i + chunk_size]).execute()
                total += len(records[i : i + chunk_size])
            logger.debug(f"Saved {total} market_data rows for {symbol}/{timeframe}")
            return total
        except Exception as exc:
            logger.warning(f"Could not save market data for {symbol}/{timeframe}: {exc}")
            return 0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _serialise_datetimes(d: dict) -> dict:
    """Convert datetime values to ISO-8601 strings for JSON serialisation."""
    out = {}
    for k, v in d.items():
        if isinstance(v, datetime):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out
