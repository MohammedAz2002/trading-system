"""
Main Orchestrator — the trading system's heartbeat.

Loop schedule:
  • 08:00 UTC daily  → Run NewsAnalyzer, update risk parameters
  • Every 15 minutes → Full strategy cycle (fetch → indicators → signals → execute → log)

Run:
    python -m src.main
"""

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---- Internal imports ----
from src.config import config, Config
from src.utils.logger import setup_logging, get_logger
from src.utils.risk_manager import RiskManager, RiskLimits
from src.indicators.technical import apply_all_indicators
from src.data.ibkr_connector import IBKRConnector
from src.data.database import Database
from src.models.market_regime import MarketRegimeDetector, MarketRegime
from src.models.news_analyzer import NewsAnalyzer, NewsContext
from src.strategies.base_strategy import Position, SignalResult
from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.volume_breakout import VolumeBreakoutStrategy
from src.strategies.fibonacci_pullback import FibonacciPullbackStrategy
from src.strategies.smart_money_flow import SmartMoneyFlowStrategy
from src.utils.filters import TradingFilters

logger = get_logger("main")

# ---------------------------------------------------------------------------
# TEST MODE — set True to bypass ALL session/news filters and log every check
# Remove/set False once the system is confirmed working end-to-end.
# ---------------------------------------------------------------------------

TEST_MODE = True

# ---------------------------------------------------------------------------
# MTF filter toggle
# Set False to allow trades without 4H alignment (useful when testing signals)
# ---------------------------------------------------------------------------

USE_MTF_FILTER = False

# ---------------------------------------------------------------------------
# Symbols config
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "symbols.json"


def _load_symbols() -> list[str]:
    with open(_CONFIG_PATH) as f:
        data = json.load(f)
    symbols = []
    for key, category in data.items():
        if key == "disabled":
            continue
        for item in category:
            symbols.append(item["symbol"])
    return symbols


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class TradingOrchestrator:
    """
    Coordinates all subsystems: IBKR, database, strategies, risk, and news.

    Design principles:
    - Never crash: every coroutine is wrapped in try/except
    - Log every decision at INFO level; internals at DEBUG
    - Save to DB only after confirmed execution
    """

    CYCLE_SECONDS = 15 * 60          # 15-minute main loop
    NEWS_HOUR_UTC = 8                 # Analyse news at 08:00 UTC

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._symbols: list[str] = _load_symbols()

        # TEMPORARY: in TEST_MODE restrict to forex only (open 24/5 — no session gate)
        if TEST_MODE:
            _FOREX_TEST = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"]
            self._symbols = [s for s in self._symbols if s in _FOREX_TEST]
            # Add any that weren't in symbols.json (shouldn't happen, but be safe)
            for fx in _FOREX_TEST:
                if fx not in self._symbols:
                    self._symbols.append(fx)
            logger.info(f"🧪 TEST MODE: Forex only — {self._symbols}")

        # Subsystems
        self._ibkr = IBKRConnector(cfg)
        self._db = Database(cfg)
        self._regime_detector = MarketRegimeDetector()
        self._news_analyzer = NewsAnalyzer(cfg)

        # Risk
        limits = RiskLimits(
            account_risk_pct=cfg.RISK_PER_TRADE,
            max_drawdown_pct=cfg.MAX_DRAWDOWN_PCT,
            max_consecutive_losses=cfg.MAX_CONSECUTIVE_LOSSES,
            max_position_size_pct=cfg.MAX_POSITION_SIZE_PCT,
        )
        self._rm = RiskManager(limits)

        # Strategies
        self._strategies = [
            TrendFollowingStrategy(self._rm),
            MeanReversionStrategy(self._rm),
            BreakoutStrategy(self._rm),
            MomentumStrategy(self._rm),
            VolumeBreakoutStrategy(self._rm),
            FibonacciPullbackStrategy(self._rm),
            SmartMoneyFlowStrategy(self._rm),
        ]

        # Runtime state
        self._open_positions: dict[str, Position] = {}   # key = symbol
        self._news_context: Optional[NewsContext] = None
        self._last_news_date: Optional[str] = None
        self._current_risk_override: Optional[float] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Connect to all services and start the main loop."""
        logger.info("=== Trading System Starting ===")

        if TEST_MODE:
            logger.warning("=" * 60)
            logger.warning("🚨 RUNNING IN TEST MODE — ALL FILTERS DISABLED")
            logger.warning("   Session filter : BYPASSED")
            logger.warning("   News blackout  : BYPASSED")
            logger.warning("   Every signal check will be logged at INFO level")
            logger.warning("=" * 60)

        # ---- Startup verification ----
        _CRYPTO = frozenset({"BTC", "ETH", "BTCUSD", "ETHUSD"})
        _FOREX  = frozenset({"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "XAUUSD", "XAGUSD"})

        # All unique symbols configured across every strategy
        all_configured: set[str] = set()
        for s in self._strategies:
            all_configured.update(s.SUPPORTED_SYMBOLS)
        cfg_crypto = sorted(s for s in all_configured if s in _CRYPTO)
        cfg_forex  = sorted(s for s in all_configured if s in _FOREX)
        cfg_stocks = sorted(s for s in all_configured if s not in _CRYPTO and s not in _FOREX)

        logger.info(f"📊 {len(self._strategies)} strategies configured:")
        for s in self._strategies:
            logger.info(f"   • {s.name}: {len(s.SUPPORTED_SYMBOLS)} symbols")

        logger.info(f"📈 Full strategy coverage ({len(all_configured)} unique symbols):")
        if cfg_crypto: logger.info(f"   🪙 Crypto 24/7 : {', '.join(cfg_crypto)}")
        if cfg_forex:  logger.info(f"   💱 Forex  24/5 : {', '.join(cfg_forex)}")
        if cfg_stocks: logger.info(f"   📊 Stocks US   : {', '.join(cfg_stocks)}")

        # Symbols actually fetched this session (may be restricted by TEST_MODE)
        active_crypto  = [s for s in self._symbols if s in _CRYPTO]
        active_forex   = [s for s in self._symbols if s in _FOREX]
        active_stocks  = [s for s in self._symbols if s not in _CRYPTO and s not in _FOREX]

        logger.info(f"🎯 Active this session ({len(self._symbols)} symbols):")
        if active_crypto: logger.info(f"   🪙 Crypto 24/7 : {', '.join(active_crypto)}")
        if active_forex:  logger.info(f"   💱 Forex  24/5 : {', '.join(active_forex)}")
        if active_stocks: logger.info(f"   📊 Stocks US   : {', '.join(active_stocks)}")
        logger.info("=" * 60)

        # Connect IBKR
        try:
            await self._ibkr.connect()
        except Exception as exc:
            logger.critical(f"Cannot connect to IBKR: {exc}. Exiting.")
            sys.exit(1)

        # Connect Supabase
        try:
            self._db.connect()
            self._db.ensure_schema()
        except Exception as exc:
            logger.error(f"Database connection failed: {exc}. Continuing without DB.")

        # Restore open positions from DB (in case of restart)
        await self._restore_positions()

        # Run news analysis immediately on start
        await self._run_news_cycle()

        # Main loop
        await self._main_loop()

    async def stop(self) -> None:
        logger.info("Stopping trading system…")
        await self._ibkr.disconnect()
        logger.info("=== Trading System Stopped ===")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _main_loop(self) -> None:
        logger.info(f"Main loop started — cycle every {self.CYCLE_SECONDS}s")
        while True:
            cycle_start = datetime.now(timezone.utc)

            # Daily news at 08:00 UTC
            if (
                cycle_start.hour == self.NEWS_HOUR_UTC
                and cycle_start.strftime("%Y-%m-%d") != self._last_news_date
            ):
                await self._run_news_cycle()

            # Main strategy cycle
            await self._run_strategy_cycle()

            # Sleep until next cycle
            elapsed = (datetime.now(timezone.utc) - cycle_start).total_seconds()
            sleep_for = max(0, self.CYCLE_SECONDS - elapsed)
            logger.debug(f"Cycle complete in {elapsed:.1f}s. Sleeping {sleep_for:.0f}s.")
            await asyncio.sleep(sleep_for)

    # ------------------------------------------------------------------
    # News cycle
    # ------------------------------------------------------------------

    async def _run_news_cycle(self) -> None:
        logger.info("Running daily news analysis…")
        try:
            self._news_context = await self._news_analyzer.analyze_today()
            self._last_news_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            # News is informational only — it never reduces size or blocks trades.
            self._current_risk_override = None

            level = self._news_context.risk_level
            if level == "high":
                logger.warning(
                    f"📰 HIGH-IMPACT news day (informational) — "
                    f"affected: {self._news_context.affected_assets}"
                )
            elif level == "medium":
                logger.info(
                    f"📰 MEDIUM-risk news day (informational) — "
                    f"affected: {self._news_context.affected_assets}"
                )
            else:
                logger.info("📰 Low-risk news day — no major events")

            if self._news_context.event_times_israel:
                logger.info(f"📅 Event times (Israel): {self._news_context.event_times_israel}")

        except Exception as exc:
            logger.error(f"News cycle failed: {exc}")
            self._news_context = None

    # ------------------------------------------------------------------
    # Strategy cycle
    # ------------------------------------------------------------------

    async def _run_strategy_cycle(self) -> None:
        utc_now = datetime.now(timezone.utc)
        logger.info(f"--- Strategy cycle {utc_now.strftime('%Y-%m-%d %H:%M:%S')} UTC ---")

        # Build a dict from today's NewsContext for filter helpers
        news_dict: dict = {}
        if self._news_context:
            news_dict = {
                "high_impact_events": self._news_context.high_impact_events,
                "event_times_utc":    self._news_context.event_times_utc,
                "affected_assets":    self._news_context.affected_assets,
                "risk_level":         self._news_context.risk_level,
            }

        # Log news position-size multiplier for this cycle
        news_mult = TradingFilters.get_news_position_multiplier(news_dict)
        logger.info(f"News sizing: {news_mult['reason']}")

        # Account state
        try:
            account = await self._ibkr.get_account_summary()
            account_value = account.get("net_liquidation", 0.0)
            if account_value <= 0:
                logger.error("Could not retrieve valid account value — skipping cycle")
                return
        except Exception as exc:
            logger.error(f"Failed to get account summary: {exc}")
            return

        # Fetch 15m and 4H bars for all symbols
        bars_15m: dict = {}
        bars_4h: dict = {}
        for symbol in self._symbols:
            df15 = await self._safe_fetch(symbol, "15m", "5 D")
            df4h = await self._safe_fetch(symbol, "4h", "30 D")
            if df15 is not None and not df15.empty:
                bars_15m[symbol] = df15
            if df4h is not None and not df4h.empty:
                bars_4h[symbol] = df4h

        if not bars_15m:
            logger.warning("No market data received — skipping cycle")
            return

        # Calculate indicators on all frames
        enriched_15m: dict = {}
        enriched_4h: dict = {}
        for symbol, df in bars_15m.items():
            enriched_15m[symbol] = _safe_apply_indicators(symbol, df)
        for symbol, df in bars_4h.items():
            enriched_4h[symbol] = _safe_apply_indicators(symbol, df)

        # Detect regimes
        regimes: dict[str, MarketRegime] = {}
        for symbol, df in enriched_15m.items():
            try:
                regimes[symbol] = self._regime_detector.detect(df, symbol)
            except Exception as exc:
                logger.error(f"Regime detection failed for {symbol}: {exc}")
                regimes[symbol] = MarketRegime.RANGING

        logger.info(
            "Market regimes: "
            + ", ".join(f"{s}={r.value}" for s, r in regimes.items())
        )

        # Process each strategy
        for strategy in self._strategies:
            if not strategy.enabled:
                logger.debug(f"Strategy {strategy.name} is disabled — skipping")
                continue

            logger.info(f"🔍 Checking {strategy.name} on {len(strategy.SUPPORTED_SYMBOLS)} symbols...")

            for symbol in strategy.SUPPORTED_SYMBOLS:
                # Per-symbol session gate (stocks: 09:40–15:50 ET;
                #                          forex: 24/5; crypto: 24/7)
                session = TradingFilters.check_trading_session(symbol)
                if not TEST_MODE:
                    if not session["allowed"]:
                        logger.info(
                            f"   ⏸️ {symbol}: {session['reason']} [{session['market_status']}]"
                        )
                        continue
                    logger.info(f"   ✅ {symbol}: market {session['market_status']} — checking signals")

                # News is informational only — warn but never block.
                if news_dict:
                    blackout = TradingFilters.check_news_blackout(symbol, news_dict)
                    if not blackout["allowed"]:
                        logger.info(f"📰 {strategy.name}/{symbol}: {blackout['reason']} (trading anyway)")


                df15 = enriched_15m.get(symbol)
                df4h = enriched_4h.get(symbol)
                regime = regimes.get(symbol, MarketRegime.RANGING)

                if df15 is None or df15.empty:
                    logger.debug(f"No 15m data for {symbol} — skipping")
                    continue

                position = self._open_positions.get(f"{strategy.name}:{symbol}")

                if position:
                    # ---- Exit check ----
                    await self._check_and_execute_exit(
                        strategy, position, df15, account_value
                    )
                else:
                    # ---- Entry check ----
                    await self._check_and_execute_entry(
                        strategy, symbol, df15, df4h, regime,
                        account_value, utc_now
                    )

        # Update strategy metrics in DB
        await self._update_metrics()

        # Check kill switches
        await self._check_kill_switches()

    # ------------------------------------------------------------------
    # Entry execution
    # ------------------------------------------------------------------

    async def _check_and_execute_entry(
        self,
        strategy,
        symbol: str,
        df15,
        df4h,
        regime: MarketRegime,
        account_value: float,
        utc_now: datetime,
    ) -> None:
        logger.info(f"   Checking entry: {strategy.name} / {symbol}")

        # Risk gate (drawdown / consecutive losses only — news never blocks here)
        news_risk = self._news_context.risk_level if self._news_context else "low"
        can_trade, gate_reason = self._rm.can_open_trade(
            current_drawdown_pct=0.0,   # TODO: pull from live metrics
            consecutive_losses=0,        # TODO: pull from live metrics
            news_risk_level="low",       # News is informational only, not a gate
        )
        if not can_trade:
            logger.info(f"Trade gate blocked {strategy.name}/{symbol}: {gate_reason}")
            return

        # Run entry logic (pass df_4h only when MTF filter is active)
        df4h_to_pass = df4h if USE_MTF_FILTER else None
        try:
            signal: SignalResult = strategy.check_entry_signal(df15, "15m", df4h_to_pass)
        except Exception as exc:
            logger.error(f"Entry signal error {strategy.name}/{symbol}: {exc}")
            return

        if not signal.signal:
            logger.info(
                f"❌ {strategy.name}/{symbol}: NO SIGNAL — {signal.reason or 'conditions not met'}"
            )
            return

        logger.info(f"🎯🎯🎯 {strategy.name}/{symbol}: SIGNAL FOUND!!!")
        logger.info(f"       Reason: {signal.reason}")
        logger.info(f"       Direction: {signal.direction}")
        try:
            logger.info(f"       Entry: ${signal.entry_price:.4f}")
            logger.info(f"       Stop:  ${signal.stop_loss:.4f}")
            logger.info(f"       Target: ${signal.take_profit:.4f}")
        except Exception:
            pass

        # Size position (symbol drives forex/crypto/stock rounding)
        qty = self._rm.calculate_position_size(
            account_value=account_value,
            entry_price=signal.entry_price,
            stop_loss_price=signal.stop_loss,
            override_risk_pct=self._current_risk_override,
            symbol=symbol,
        )
        if qty <= 0:
            logger.warning(f"Zero quantity calculated for {strategy.name}/{symbol} — aborting")
            return

        order_side = "SELL" if signal.direction == "short" else "BUY"
        logger.info(
            f"EXECUTING ENTRY: {strategy.name}/{symbol} | "
            f"direction={signal.direction} side={order_side} qty={qty:.6f} "
            f"entry={signal.entry_price:.4f} sl={signal.stop_loss:.4f} "
            f"tp={signal.take_profit:.4f}"
        )

        # Place order
        trade = await self._ibkr.place_order(symbol, order_side, qty)
        if trade is None:
            logger.error(f"Order placement failed for {strategy.name}/{symbol}")
            return

        # Record in DB
        trade_record = {
            "strategy": strategy.name,
            "symbol": symbol,
            "entry_time": utc_now,
            "entry_price": signal.entry_price,
            "quantity": qty,
            "indicators_at_entry": {
                **signal.indicators,
                "mtf_aligned": signal.mtf_aligned,
                "regime": regime.value,
                "news_risk": news_risk,
                "time_of_day": utc_now.strftime("%H:%M"),
                "day_of_week": utc_now.strftime("%A"),
            },
            "market_regime": regime.value,
        }
        saved = {}
        try:
            saved = self._db.save_trade(trade_record)
        except Exception as exc:
            logger.error(f"Failed to save trade to DB: {exc}")

        # Track open position in memory
        pos_key = f"{strategy.name}:{symbol}"
        self._open_positions[pos_key] = Position(
            trade_id=saved.get("id"),
            symbol=symbol,
            strategy=strategy.name,
            direction=signal.direction or "long",
            entry_price=signal.entry_price,
            entry_time=utc_now,
            quantity=qty,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            entry_indicators=signal.indicators,
            market_regime=regime.value,
        )
        logger.info(f"Position opened: {pos_key}")

    # ------------------------------------------------------------------
    # Exit execution
    # ------------------------------------------------------------------

    async def _check_and_execute_exit(
        self,
        strategy,
        position: Position,
        df15,
        account_value: float,
    ) -> None:
        logger.debug(f"Checking exit: {strategy.name}/{position.symbol}")

        try:
            should_exit, reason = strategy.check_exit_signal(position, df15)
        except Exception as exc:
            logger.error(f"Exit signal error {strategy.name}/{position.symbol}: {exc}")
            return

        if not should_exit:
            return

        logger.info(
            f"EXECUTING EXIT: {strategy.name}/{position.symbol} | reason={reason}"
        )

        # Place close order (BUY to cover short, SELL to close long)
        exit_side = "BUY" if position.direction == "short" else "SELL"
        trade = await self._ibkr.place_order(position.symbol, exit_side, position.quantity)
        if trade is None:
            logger.error(f"Exit order failed for {strategy.name}/{position.symbol}")
            return

        # Calculate PnL (direction-aware)
        exit_price = float(df15.iloc[-1]["close"])
        if position.direction == "short":
            pnl = (position.entry_price - exit_price) * position.quantity
        else:
            pnl = (exit_price - position.entry_price) * position.quantity
        pnl_pct = pnl / (position.entry_price * position.quantity) if position.entry_price > 0 else 0.0
        outcome = "win" if pnl > 0 else ("loss" if pnl < 0 else "breakeven")
        exit_time = datetime.now(timezone.utc)

        logger.info(
            f"Trade closed: {strategy.name}/{position.symbol} | "
            f"pnl={pnl:.2f} ({pnl_pct:.2%}) | outcome={outcome}"
        )

        # Update DB
        try:
            if position.trade_id:
                self._db.update_trade_exit(
                    trade_id=position.trade_id,
                    exit_time=exit_time,
                    exit_price=exit_price,
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                    exit_reason=reason,
                    outcome=outcome,
                )
        except Exception as exc:
            logger.error(f"Failed to update trade exit in DB: {exc}")

        # Remove from open positions
        pos_key = f"{strategy.name}:{position.symbol}"
        self._open_positions.pop(pos_key, None)

    # ------------------------------------------------------------------
    # Metrics & kill switch
    # ------------------------------------------------------------------

    async def _update_metrics(self) -> None:
        for strategy in self._strategies:
            try:
                closed_trades = self._db.get_open_trades(strategy.name)
                # get_open_trades returns currently open — we want closed for metrics.
                # In practice you'd query closed trades; this is a placeholder.
                metrics = RiskManager.calculate_metrics(closed_trades)
                self._db.save_strategy_metrics(strategy.name, metrics)
            except Exception as exc:
                logger.error(f"Failed to update metrics for {strategy.name}: {exc}")

    async def _check_kill_switches(self) -> None:
        for strategy in self._strategies:
            if not strategy.enabled:
                continue
            try:
                rows = self._db.get_strategy_performance(strategy.name, days=1)
                if not rows:
                    continue
                latest = rows[-1]
                should_disable, reason = self._rm.should_disable_strategy(latest)
                if should_disable:
                    strategy.disable(reason)
                    self._db.disable_strategy(strategy.name)
            except Exception as exc:
                logger.error(f"Kill-switch check failed for {strategy.name}: {exc}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _safe_fetch(self, symbol: str, timeframe: str, duration: str):
        try:
            return await self._ibkr.get_historical_bars(symbol, timeframe, duration)
        except Exception as exc:
            logger.warning(f"Failed to fetch {symbol}/{timeframe}: {exc}")
            return None

    async def _restore_positions(self) -> None:
        """Re-hydrate open positions from IBKR on system restart."""
        try:
            ib_positions = await self._ibkr.get_open_positions()
            open_db = self._db.get_open_trades()
            logger.info(
                f"Restored state: {len(ib_positions)} IBKR positions, "
                f"{len(open_db)} open DB trades"
            )
            # Cross-match DB trades with live IBKR positions
            for db_trade in open_db:
                symbol = db_trade["symbol"]
                strategy_name = db_trade["strategy"]
                ib_pos = next((p for p in ib_positions if p["symbol"] == symbol), None)
                if ib_pos:
                    pos_key = f"{strategy_name}:{symbol}"
                    self._open_positions[pos_key] = Position(
                        trade_id=db_trade["id"],
                        symbol=symbol,
                        strategy=strategy_name,
                        direction=ib_pos["action"].lower(),
                        entry_price=float(db_trade["entry_price"]),
                        entry_time=datetime.fromisoformat(db_trade["entry_time"]),
                        quantity=float(db_trade.get("quantity", ib_pos["quantity"])),
                        stop_loss=0.0,   # Will be recalculated on next exit check
                        take_profit=0.0,
                        market_regime=db_trade.get("market_regime", ""),
                    )
                    logger.info(f"Restored position: {pos_key}")
        except Exception as exc:
            logger.error(f"Position restore failed: {exc}")


# ---------------------------------------------------------------------------
# Indicator application helper
# ---------------------------------------------------------------------------

def _safe_apply_indicators(symbol: str, df) -> object:
    try:
        return apply_all_indicators(df)
    except Exception as exc:
        logger.error(f"Indicator calculation failed for {symbol}: {exc}")
        return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def _run() -> None:
    setup_logging(level=config.LOG_LEVEL, log_file=config.LOG_FILE)

    orchestrator = TradingOrchestrator(config)
    try:
        await orchestrator.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt — shutting down")
    except Exception as exc:
        logger.critical(f"Unhandled exception in orchestrator: {exc}", exc_info=True)
    finally:
        await orchestrator.stop()


if __name__ == "__main__":
    asyncio.run(_run())
