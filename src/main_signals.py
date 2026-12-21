"""
Signals-only orchestrator — conviction-scored alerts.

Hard gates (data integrity / spam control — all must pass):
  1. Session gate      — US equities only during NYSE hours; forex/commodities only
                          while actually open (crypto is always open).
  2. Freshness gate     — last 1h bar must be within 90 min of now (UTC).
  3. R:R floor           — best signal must have reward/risk >= 1.0 (structurally sane).
  4. News blackout       — no signal within 30 min of a high-impact economic event
                            (Gemini economic-calendar analysis) for affected assets.
  5. Crypto sentiment    — suppress longs/shorts strongly contradicted by market sentiment.
  6. Cooldown gate        — same alert not repeated within 4 hours.

Everything else that used to be a hard AND-gate (confluence, strategy diversity, 4H EMA
alignment, R:R quality above the floor, session quality, market-regime fit) is now a
weighted 0-100 conviction score (see src/utils/scoring.py) — signals that clear the hard
gates but miss the score bar are logged as near-misses (signals.db / dashboard) instead of
silently disappearing, and signals that clear the score bar are sent with the full score
breakdown so you can see exactly why.

Also sends a Telegram morning briefing (AI/tech news, geopolitical risk, other
market-moving events for the next 3 days) once per day via Gemini.

Run:
    python -m src.main_signals
"""

import asyncio
import sys
import time
import math
from collections import defaultdict
from datetime import datetime, timezone, time as dtime

import pandas as pd
import pytz

# Windows console UTF-8 so emoji in log lines don't crash the handler
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.utils.logger import setup_logging, get_logger
from src.utils.risk_manager import RiskManager, RiskLimits
from src.indicators.technical import apply_all_indicators
from src.data import yahoo_data
from src.utils import telegram_notifier as tg
from src.utils.filters import TradingFilters
from src.utils.scoring import (
    score_signal,
    tier_for_score,
    ScoreResult,
    MIN_SCORE_TO_SEND,
    NEAR_MISS_LOG_THRESHOLD,
    MIN_RR_HARD_FLOOR,
    MAX_RR_SANITY_CEILING,
    MAX_SCORE,
)
from src.utils import signal_log
from src.utils import heartbeat
from src.utils import strategy_performance
from src.utils import symbol_performance
from src.utils import pair_performance
from src.models.market_regime import MarketRegimeDetector
from src.models.news_analyzer import (
    NewsAnalyzer, TradeVerdict, format_morning_digest_telegram, save_digest,
)
from src.config import config

from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.volume_breakout import VolumeBreakoutStrategy
from src.strategies.fibonacci_pullback import FibonacciPullbackStrategy
from src.strategies.smart_money_flow import SmartMoneyFlowStrategy
from src.strategies.macd_crossover import MACDCrossoverStrategy
from src.strategies.market_structure import MarketStructureStrategy
from src.strategies.liquidity_sweep import LiquiditySweepStrategy
from src.strategies.vwap_bounce import VWAPBounceStrategy
from src.strategies.rsi_divergence import RSIDivergenceStrategy
from src.strategies.bb_squeeze_breakout import BBSqueezeBreakoutStrategy
from src.utils import crypto_news as cn

logger = get_logger("main_signals")

CYCLE_SECONDS         = 15 * 60   # 1h bars don't need 5-min-granular polling
COOLDOWN_SECONDS      = 2 * 3600  # 2026-07-22: was 4h — shortened so a re-triggering
# setup can re-signal sooner; still fully re-scored each time, not a bypass.
NEAR_MISS_LOG_COOLDOWN_SECONDS = 3600   # don't re-log the same symbol+direction near-miss more than once/hour
FRESHNESS_MINS        = 90     # max age of last 1h bar (was 45 for 15m bars)
DIGEST_HOUR_LOCAL     = 7      # Israel-local hour to send the morning news digest

_DIGEST_TZ = pytz.timezone("Asia/Jerusalem")

# 2026-08-11: XPTUSD, SOL, INTC, GOOGL removed — consistently, substantially
# net-negative across their entire trade history (not a recent slump):
# XPTUSD -10.27R/36 trades (28% win), SOL -19.97R/56 trades (27% win),
# INTC -4.39R/21 trades (29% win), GOOGL -8.98R/19 trades (21% win). Every one
# of these already had its win rate down-weighted hard by symbol_performance.py
# (0.49x-0.68x) and still kept losing — down-weighting alone wasn't enough to
# make trading them worthwhile, so cut rather than continuing to spend gate
# slots and Yahoo API calls on symbols with no demonstrated edge. BTC is also
# net-negative (-12.20R/82) but kept: its win rate is fine (41%) and its R
# problem is the same trailing-stop win-shrinkage just fixed system-wide
# (2026-08-11) rather than a broken edge — worth letting that fix prove out on
# BTC's real volume before cutting a symbol with a working hit rate.
SYMBOLS = [
    # Crypto (24/7 — all strategies run, volume is real)
    "BTC", "ETH", "XRP",
    # Forex
    "EURUSD", "GBPUSD", "USDJPY",
    # XAUUSD (gold) removed 2026-12-18 per Optimizer backtest (user-approved):
    # net -0.06R over 302 simulated trades (gold longs -0.44R/120). It was the
    # single biggest drag; dropping it also retires the Momentum/VolumeBreakout/
    # long-side gold warnings the same run flagged.
]

VOLUME_STRATEGIES = {"Breakout", "VolumeBreakout", "SmartMoneyFlow", "Breakout_Sensitive", "BBSqueezeBreakout"}

# 2026-07-25: traced every recent losing MeanReversion-family long on BTC/ETH/SOL/XRP —
# every single one had daily_trend=downtrend already recorded on the row (computed by
# _daily_trend() below, just never acted on), while shorts taken in that same downtrend
# won repeatedly. Classic mean-reversion mistake: buying dips against a real, sustained
# trend instead of only trading pullbacks WITH the higher-timeframe trend. Blocked below,
# not inside the strategy classes — a gating decision, not a change to their entry logic.
#
# 2026-08-11: extended to every other strategy that got the validate_mtf() 4H-EMA trend
# filter (2026-08-04/07) — that filter and this one check DIFFERENT timeframes and can
# disagree. Traced two Aug-10 losses (USDJPY short via FibonacciPullback, EURUSD long via
# LiquiditySweep) where validate_mtf() correctly reported "4H aligned" but the DAILY trend
# was still the opposite way — a short-term 4H bounce inside a bigger opposing daily trend,
# exactly the higher-risk setup this gate exists to catch. The name said "mean reversion"
# for history's sake, gating every strategy whose entry logic was a reversal/pullback call
# rather than a breakout/continuation one.
#
# 2026-08-19: broadened to ALL strategies, not just the reversal family, based on a
# 671-trade breakdown showing the same long-side damage in TrendFollowing/Momentum.
# REVERTED 2026-08-24: live for 5 days, this blocked 491 candidates — 420 of them
# longs — while daily_trend sat on "downtrend" almost continuously (420/491 blocks).
# Only ~36 candidates a day survived to even reach scoring (near-miss + proven-edge-
# reject + veto + sent combined), a >10x collapse from the ~110/day historical rate,
# and zero signals sent in 6 days. The 671-trade finding was real, but a hard block
# on every continuation/breakout strategy's long leg — strategies whose entire job is
# to catch a trend turning before the lagging daily EMA confirms it — starves the
# system the moment daily_trend gets stuck on one label for more than a couple of
# days, which is exactly when a real reversal is most likely to be building. Back to
# hard-blocking only the reversal/pullback family, where "don't buy the dip against
# the trend" is unambiguously the strategy's own stated thesis, not a chance at
# catching a turn. The continuation families still get the softer, non-blocking
# signal from scoring.py's shrunk (not removed) 4H-trend component.
_MEAN_REVERSION_FAMILY = {
    "MeanReversion", "MeanReversion_Fast", "VWAPBounce",
    "FibonacciPullback", "SmartMoneyFlow", "RSIDivergence",
    "LiquiditySweep", "LiquiditySweep_Wide",
}


def _is_counter_trend_mean_reversion(strat_name: str, direction: str, daily_trend: str) -> bool:
    """True if this candidate should be blocked: a mean-reversion-family entry
    fighting a confirmed daily trend rather than trading a pullback within it.
    "ranging"/"unknown" pass through unfiltered — only a confirmed opposing
    trend blocks, not the absence of one."""
    if strat_name not in _MEAN_REVERSION_FAMILY:
        return False
    return (direction == "long" and daily_trend == "downtrend") or (
        direction == "short" and daily_trend == "uptrend"
    )

CRYPTO_SYMBOLS = cn.CRYPTO_SYMBOLS   # {"BTC", "ETH", "SOL", "XRP"}

US_EQUITIES = {"INTC", "GOOGL", "AAPL", "MSFT", "NVDA", "TSLA",
               "SPY", "QQQ", "AMZN", "META", "AMD"}

# Diversity groups — feed the scoring engine's diversity component (no longer a hard gate).
STRATEGY_GROUPS: dict[str, str] = {
    "TrendFollowing":    "trend",
    "MeanReversion":     "level",
    "Breakout":          "breakout",
    "Momentum":          "momentum",
    "VolumeBreakout":    "volume",
    "FibonacciPullback": "level",
    "SmartMoneyFlow":    "volume",
    "MACDCrossover":     "momentum",
    "MarketStructure":   "structure",
    "LiquiditySweep":    "liquidity",
    # VWAPBounce shares MeanReversion's group deliberately, not a separate "vwap"
    # one — real closed-trade data (2026-07-21) showed them firing together
    # constantly (8 of 19 losses) and always agreeing, because they're not
    # actually independent: both fire on "price touched a band + RSI extreme,"
    # just anchored to a different rolling average (BB vs VWAP). Counting that
    # as 2 diverse confirmations gave weak counter-trend setups a false
    # confidence boost (every one of those 8 losses had diversity=15, the max).
    "VWAPBounce":        "level",
    "RSIDivergence":     "divergence",
    # New group, not "breakout" or "volume" — it reacts to a volatility-REGIME
    # change (band width hitting an N-bar low), a structurally different signal
    # from Breakout's price-range extreme or VolumeBreakout's volume spike, so
    # it shouldn't be treated as correlated with either for diversity scoring.
    "BBSqueezeBreakout": "volatility",
    # 2026-07-22: parameter-variant instances (see build_strategies()) — each maps
    # to its BASE strategy's group, not a new one. They're a different lookback on
    # the same underlying edge, not an independent source of evidence, so treating
    # them as diverse would reintroduce the exact false-diversity bug fixed above
    # for VWAPBounce/MeanReversion.
    "MeanReversion_Fast":   "level",
    "LiquiditySweep_Wide":  "liquidity",
    "MarketStructure_Fast": "structure",
    "Breakout_Sensitive":   "breakout",
    # Synthetic, not a real strategy instance — never appears in strat_names
    # during scoring (score_signal only sees actual firing strategies), so this
    # group label is never looked up there. It exists purely so this key shows
    # up in dashboard_server.py's STRATEGY_GROUPS.keys() -> get_all_performance()
    # call, giving the "Mix" pseudo-strategy (see MIX_STRATEGY_NAME below) its
    # own row on the Live Strategy Weighting panel.
    "Mix": "mix",
}

# 2026-07-30: a "strategy" that isn't a detector at all — it's a tag applied
# after scoring, at the moment a signal is logged, whenever MIX_MIN_CONFLUENCE+
# independent strategies agreed on the same symbol+direction in the same cycle.
# Piggybacks on the existing methods-list win/loss machinery (signal_log +
# strategy_performance) so "how do 3-way-agreement trades perform as a group"
# is tracked exactly like any real strategy, with zero new plumbing — just an
# extra name appended to the methods list at storage time, never fed into
# score_signal()'s diversity/confluence math itself (that already ran on the
# real strat_names before this tag exists).
MIX_STRATEGY_NAME = "Mix"
MIX_MIN_CONFLUENCE = 3


def _augment_with_mix(strat_names: list[str]) -> list[str]:
    """Return strat_names, plus MIX_STRATEGY_NAME appended when at least
    MIX_MIN_CONFLUENCE strategies fired together — for DB storage only, never
    for scoring (call this after score_signal(), not before)."""
    if len(strat_names) >= MIX_MIN_CONFLUENCE:
        return strat_names + [MIX_STRATEGY_NAME]
    return strat_names


# ---------------------------------------------------------------------------
# AI news sanity check (2026-07-30) — a real-time Gemini + Google Search look
# at the specific symbol right before a signal that already cleared the
# technical score bar actually sends. Technicals stay the sole decision-maker
# in the normal case (this only nudges the score by a few points either way);
# the one exception is a genuine, search-verified "avoid" — something a purely
# technical system structurally cannot see coming (a hack, a surprise rate
# decision, a regulatory shock) — which is treated the same as the existing
# news-blackout / crypto-sentiment hard gates already in this file, not as a
# new kind of rigid indicator gate. Fails open: any API error/timeout means
# "no opinion," never a block — see TradeVerdict.checked.
# ---------------------------------------------------------------------------
NEWS_VETO_MIN_CONFIDENCE = 6
# 2026-12-18: these were -10/-6/+4, sized for the old ~90-point score. After the
# 2026-08-28 collapse to MAX_SCORE=24 they were disproportionate — a single
# "caution" subtracted ~40% of the whole scale and could unilaterally drop a
# signal below MIN_SCORE_TO_SEND, contradicting this check's own "only nudges a
# few points, never replaces technicals" intent. Re-expressed as the SAME
# fractions of the live scale (~11% / ~7% / ~4.5%) so they stay proportionate to
# whatever MAX_SCORE is, and are still further scaled by confidence/10 at the
# call site. The strong "avoid at confidence>=6" case remains a hard veto below,
# unaffected by this rescale — that one is meant to be decisive.
_NEWS_ADJUSTMENT_CAUTION = -0.11 * MAX_SCORE     # risk_flag == "caution", scaled by confidence/10
_NEWS_ADJUSTMENT_CONTRADICTS = -0.07 * MAX_SCORE  # supports_trade == False (and not already vetoed above)
_NEWS_ADJUSTMENT_CONFIRMED = 0.045 * MAX_SCORE   # supports_trade == True and risk_flag == "none"


def _get_trade_verdict(
    news_analyzer: NewsAnalyzer, symbol: str, direction: str, methods: list[str],
    reason: str, entry: float, stop: float, target: float, rr: float,
) -> TradeVerdict:
    """Sync bridge to NewsAnalyzer.analyze_trade() — mirrors the asyncio.run()
    pattern _refresh_news_context() already uses for the daily calendar check.
    Never raises: analyze_trade() already fails open internally, this is just
    an extra layer of defense around asyncio.run() itself."""
    try:
        return asyncio.run(
            news_analyzer.analyze_trade(symbol, direction, methods, reason, entry, stop, target, rr)
        )
    except Exception as exc:
        logger.warning(f"AI trade-verdict call failed for {symbol} {direction}: {exc}")
        return TradeVerdict(checked=False, error=str(exc))


# 2026-07-31: a persisting news condition (e.g. a central-bank intervention
# that plays out over hours) was triggering an identical fresh Gemini call
# every single ~15min cycle for as long as a stale technical setup kept
# re-proposing the same symbol+direction — confirmed live: USDJPY LONG alone
# re-queried and re-vetoed 8 times in 24h for the same BOJ intervention.
# Reuse the last verdict per symbol+direction within COOLDOWN_SECONDS (same
# window the signal-repeat cooldown already uses) instead — a genuinely new
# event still gets caught the moment the cache entry expires, this only
# collapses the redundant re-asks of the same question in between.
def _get_trade_verdict_cached(
    verdict_cache: dict[str, tuple[float, TradeVerdict]],
    news_analyzer: NewsAnalyzer, symbol: str, direction: str, methods: list[str],
    reason: str, entry: float, stop: float, target: float, rr: float,
) -> TradeVerdict:
    key = f"{symbol}:{direction}"
    now = time.time()
    cached = verdict_cache.get(key)
    if cached and now - cached[0] < COOLDOWN_SECONDS:
        logger.debug(f"{key}: reusing AI verdict from {now - cached[0]:.0f}s ago (< {COOLDOWN_SECONDS}s TTL)")
        return cached[1]
    verdict = _get_trade_verdict(news_analyzer, symbol, direction, methods, reason, entry, stop, target, rr)
    verdict_cache[key] = (now, verdict)
    return verdict


def _news_score_adjustment(verdict: TradeVerdict) -> float:
    """Bounded nudge to the technical score from the AI news check. Small on
    purpose — this supplements a technical read, it never replaces one. The
    separate, larger "avoid at high confidence" case is handled as a veto by
    the caller before this is even reached."""
    if not verdict.checked:
        return 0.0
    scale = verdict.confidence / 10.0
    if verdict.risk_flag == "caution":
        return _NEWS_ADJUSTMENT_CAUTION * scale
    if not verdict.supports_trade:
        return _NEWS_ADJUSTMENT_CONTRADICTS * scale
    if verdict.supports_trade and verdict.risk_flag == "none":
        return _NEWS_ADJUSTMENT_CONFIRMED * scale
    return 0.0

_ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_market_open(symbol: str) -> bool:
    """Return False for US equities outside NYSE hours (09:30–16:00 ET, Mon–Fri)."""
    if symbol not in US_EQUITIES:
        return True
    now_et = datetime.now(_ET)
    if now_et.weekday() >= 5:
        return False
    t = now_et.time()
    return dtime(9, 30) <= t <= dtime(16, 0)


def _h4_status(df4h: pd.DataFrame | None, direction: str) -> str:
    """Return 'aligned' | 'opposed' | 'unavailable' — 4H EMA-50/200 vs direction."""
    if df4h is None or df4h.empty or len(df4h) < 5:
        return "unavailable"
    if "ema_50" not in df4h.columns or "ema_200" not in df4h.columns:
        return "unavailable"
    last = df4h.iloc[-1]
    e50  = last.get("ema_50")
    e200 = last.get("ema_200")
    if pd.isna(e50) or pd.isna(e200):
        return "unavailable"
    aligned = (float(e50) > float(e200)) if direction == "long" else (float(e50) < float(e200))
    return "aligned" if aligned else "opposed"


def _daily_trend(df_daily: pd.DataFrame | None) -> str:
    """Return 'uptrend', 'downtrend', or 'ranging' from daily EMA-50/200."""
    if df_daily is None or df_daily.empty or len(df_daily) < 5:
        return "unknown"
    try:
        from src.indicators.technical import calculate_ema
        df = calculate_ema(df_daily, 50)
        df = calculate_ema(df, 200)
        last = df.iloc[-1]
        e50  = last.get("ema_50")
        e200 = last.get("ema_200")
        if pd.isna(e50) or pd.isna(e200):
            return "unknown"
        diff_pct = (float(e50) - float(e200)) / float(e200) * 100
        if diff_pct > 0.5:
            return "uptrend"
        if diff_pct < -0.5:
            return "downtrend"
        return "ranging"
    except Exception:
        return "unknown"


def _rr(entry: float, sl: float, tp: float) -> float:
    """Reward:risk ratio. Returns 0 if risk == 0."""
    risk   = abs(entry - sl)
    reward = abs(tp - entry)
    return reward / risk if risk > 0 else 0.0


def _rsi_adx_snapshot(df: pd.DataFrame) -> tuple[float, float]:
    """Return (rsi_14, adx_14) from the last bar. Returns (nan, nan) on error."""
    try:
        last = df.iloc[-1]
        rsi = float(last.get("rsi_14", float("nan")))
        adx = float(last.get("adx_14", float("nan")))
        return rsi, adx
    except Exception:
        return float("nan"), float("nan")


def _build_message(
    trade_id: int,
    symbol: str,
    direction: str,
    strat_names: list[str],
    entry: float,
    sl: float,
    tp: float,
    reason: str,
    h4_dir: str,
    daily_trend: str,
    session_info: dict,
    rsi: float,
    adx: float,
    score,
    regime_label: str,
    crypto_ctx: str = "",
) -> str:
    from src.utils.telegram_notifier import _esc
    arrow    = "🟢 LONG" if direction == "long" else "🔴 SHORT"
    rr_val   = _rr(entry, sl, tp)
    rr_str   = f"{rr_val:.1f}" if rr_val > 0 else "?"
    n        = len(strat_names)
    strat_list = " · ".join(strat_names)
    session_q  = session_info.get("quality", "")
    session_lbl = {"optimal": "🟢 Optimal", "normal": "🟡 Normal", "off-peak": "🔴 Off-peak"}.get(session_q, session_q)
    rsi_str  = f"{rsi:.1f}" if not math.isnan(rsi) else "N/A"
    adx_str  = f"{adx:.1f}" if not math.isnan(adx) else "N/A"

    trend_emoji = {"uptrend": "📈", "downtrend": "📉", "ranging": "↔️"}.get(daily_trend, "")
    daily_str = f"{trend_emoji} {daily_trend.capitalize()}" if daily_trend != "unknown" else "N/A"

    # 2026-08-28: confluence/diversity/rr/trend/session/regime are zero-weighted
    # in scoring.py now (see that module) — only symbol + stacking_penalty
    # actually drive score.total, so that's what's worth showing here. The
    # informational trend/session/regime labels lower in this message are
    # unaffected (context, not score inputs).
    bd = score.breakdown
    score_line = (
        f"symbol {bd['symbol']:.0f}"
        + (f" · stacking penalty {bd['stacking_penalty']:.0f}" if bd["stacking_penalty"] else "")
    )

    msg = (
        f"\U0001f194 <b>Trade #{trade_id}</b>\n"
        f"<b>{arrow} — {_esc(symbol)}</b>  {score.tier}\n"
        f"<b>Score: {score.total:.0f}/{MAX_SCORE:.0f}</b> — {n} method{'s' if n != 1 else ''} agree: "
        f"{_esc(strat_list)}\n"
        f"<i>{_esc(score_line)}</i>\n\n"
        f"Entry:  <code>{entry:.5f}</code>\n"
        f"Stop:   <code>{sl:.5f}</code>\n"
        f"Target: <code>{tp:.5f}</code>  (R:R ≈ 1:{rr_str})\n\n"
        f"RSI(14): {rsi_str}  |  ADX(14): {adx_str}\n"
        f"4H trend:    {_esc(h4_dir)}\n"
        f"Daily trend: {daily_str}\n"
        f"Regime:      {_esc(regime_label)}\n"
        f"Session:     {_esc(session_lbl)} — {_esc(session_info.get('session',''))}\n"
    )
    if crypto_ctx:
        msg += f"\n{crypto_ctx}\n"
    msg += (
        f"\n— {_esc(reason)}\n"
        f"<i>⚠️ Signal only — you decide. Not financial advice.</i>"
    )
    return msg


def build_strategies() -> list:
    limits = RiskLimits(
        account_risk_pct=1.0,
        max_drawdown_pct=10.0,
        max_consecutive_losses=3,
        max_position_size_pct=10.0,
    )
    rm = RiskManager(limits)

    # Parameter-variant instances (2026-07-22): same strategy class, a genuinely
    # different (faster/wider) parameter set, given a distinct .name so
    # strategy_performance.py tracks each one's live record separately — the
    # "find the best-performing parameterization" learning loop the user asked
    # for. BaseStrategy.__init__ only ever sets .name as a plain attribute and
    # every consumer looks strategies up by .name, never by class, so overriding
    # it post-construction is safe and requires no changes to the strategy
    # classes themselves. Each variant's name MUST also be registered in
    # STRATEGY_GROUPS (mapped to its base's group, not a new one) — see above.
    mean_reversion_fast = MeanReversionStrategy(
        rm, bb_period=14, rsi_period=9, rsi_oversold=30.0, rsi_overbought=70.0
    )
    mean_reversion_fast.name = "MeanReversion_Fast"

    liquidity_sweep_wide = LiquiditySweepStrategy(rm, lookback=35)
    liquidity_sweep_wide.name = "LiquiditySweep_Wide"

    market_structure_fast = MarketStructureStrategy(rm, swing_lookback=3)
    market_structure_fast.name = "MarketStructure_Fast"

    breakout_sensitive = BreakoutStrategy(rm, dc_period=14, vol_multiplier=1.0)
    breakout_sensitive.name = "Breakout_Sensitive"

    mean_reversion = MeanReversionStrategy(rm)
    liquidity_sweep = LiquiditySweepStrategy(rm)
    vwap_bounce = VWAPBounceStrategy(rm)
    fibonacci_pullback = FibonacciPullbackStrategy(rm)

    # 2026-07-28: per-symbol restrictions backed by real per-(strategy, symbol)
    # closed-trade data since the 2026-07-20 reset (n>=5 each) — the same
    # strategy performs completely differently by symbol, so stop letting each
    # one trade symbols its own live track record shows it can't handle.
    # Instance-level overrides here (not editing the strategy class files'
    # defaults) since this is a live, revisit-as-more-data-arrives judgment
    # call, not a permanent structural fact like VWAPBounce's zero-real-FX-
    # volume removal above.
    mean_reversion.SUPPORTED_SYMBOLS = [
        s for s in mean_reversion.SUPPORTED_SYMBOLS if s not in {
            "SOL",     # 17% win, -0.57R avg (n=12)
            "XAUUSD",  # 11% win, -0.72R avg (n=9)
            "ETH",     # 27% win, -0.42R avg (n=11)
            "XPTUSD",  # 0% win,  -0.94R avg (n=9)
            "USDJPY",  # 33% win, -0.33R avg (n=9)
            "BTC",     # 50% win, -0.05R avg (n=12) — already net negative before spread
        }
    ]  # keeps EURUSD (+0.50R, n=11) and XRP (+0.35R, n=11), its two real edges
    mean_reversion_fast.SUPPORTED_SYMBOLS = [
        s for s in mean_reversion_fast.SUPPORTED_SYMBOLS if s not in {
            "SOL",  # 13% win, -0.68R avg (n=15)
            "ETH",  # 20% win, -0.30R avg (n=10)
        }
    ]  # deliberately KEEPS XAUUSD (+0.20R, n=7) — the exact symbol vanilla
    # MeanReversion fails on hardest; same edge, different parameters, opposite
    # result — direct evidence the parameter-variant approach has real signal.
    # Also keeps EURUSD (+0.24R), XRP (+0.15R), BTC (+0.08R).
    vwap_bounce.SUPPORTED_SYMBOLS = [
        s for s in vwap_bounce.SUPPORTED_SYMBOLS if s not in {
            "XPTUSD",  # 10% win, -0.72R avg (n=10)
            "SOL",     # 18% win, -0.53R avg (n=11)
            "XAUUSD",  # 11% win, -0.60R avg (n=9)
            "ETH",     # 33% win, -0.36R avg (n=6)
        }
    ]  # keeps XRP (+0.27R, n=9) and BTC (~flat, -0.01R, n=10 — not clearly bad, watch)
    fibonacci_pullback.SUPPORTED_SYMBOLS = [
        s for s in fibonacci_pullback.SUPPORTED_SYMBOLS if s not in {
            "BTC",     # 0% win,  -1.00R avg (n=5)
            "XPTUSD",  # 0% win,  -0.80R avg (n=5)
            "SOL",     # 20% win, -0.50R avg (n=5)
        }
    ]  # keeps EURUSD (+0.50R, n=7) and ETH (+0.07R, n=6)
    liquidity_sweep.SUPPORTED_SYMBOLS = [
        s for s in liquidity_sweep.SUPPORTED_SYMBOLS if s != "XPTUSD"
    ]  # 22% win, -0.39R avg (n=9)
    liquidity_sweep_wide.SUPPORTED_SYMBOLS = [
        s for s in liquidity_sweep_wide.SUPPORTED_SYMBOLS if s not in {
            "XPTUSD",  # 12% win, -0.56R avg (n=8)
            # 2026-12-18 Optimizer backtest (recommend-only, user-approved): this
            # wide variant is clearly negative across all three — XRP -0.55R (n=25),
            # ETH -0.33R (n=33), USDJPY -0.31R (n=42). Keeps BTC (+0.37R live, n=6)
            # and the forex majors it isn't shown to lose on.
            "XRP", "ETH", "USDJPY",
        }
    ]

    return [
        TrendFollowingStrategy(rm),
        mean_reversion,
        BreakoutStrategy(rm),
        MomentumStrategy(rm),
        VolumeBreakoutStrategy(rm),
        fibonacci_pullback,
        SmartMoneyFlowStrategy(rm),
        MACDCrossoverStrategy(rm),
        MarketStructureStrategy(rm),
        liquidity_sweep,
        vwap_bounce,
        RSIDivergenceStrategy(rm),
        mean_reversion_fast,
        liquidity_sweep_wide,
        market_structure_fast,
        breakout_sensitive,
        BBSqueezeBreakoutStrategy(rm),
    ]


# ---------------------------------------------------------------------------
# Daily news refresh helpers
# ---------------------------------------------------------------------------

def _refresh_news_context(news_analyzer: NewsAnalyzer) -> dict:
    """Query Gemini's economic-calendar analysis. Returns a dict compatible with
    TradingFilters.check_news_blackout, or {} (no blackout) on failure."""
    try:
        ctx = asyncio.run(news_analyzer.analyze_today())
        logger.info(
            f"News context refreshed: risk={ctx.risk_level}, "
            f"high_impact={ctx.high_impact_events}, affected={ctx.affected_assets}"
        )
        return {
            "high_impact_events": ctx.high_impact_events,
            "event_times_utc": ctx.event_times_utc,
            "affected_assets": ctx.affected_assets,
            "risk_level": ctx.risk_level,
        }
    except Exception as exc:
        logger.warning(f"News analysis failed: {exc}")
        return {}


def _send_morning_digest(news_analyzer: NewsAnalyzer) -> None:
    try:
        digest = asyncio.run(news_analyzer.morning_digest(force_refresh=True))
        save_digest(digest)
        chunks = format_morning_digest_telegram(digest)
        failures = 0
        for i, chunk in enumerate(chunks):
            if not tg.send(chunk):
                failures += 1
                logger.error(f"Morning digest: chunk {i + 1}/{len(chunks)} failed to send")
        if failures:
            logger.error(
                f"Morning digest: {failures}/{len(chunks)} message(s) failed to send "
                f"({len(digest.items)} items, {len(digest.sources)} sources)"
            )
        else:
            logger.info(
                f"Morning digest sent ({len(digest.items)} items, {len(digest.sources)} "
                f"sources, {len(chunks)} message(s))"
            )
    except Exception as exc:
        logger.error(f"Morning digest failed: {exc}")


def _refresh_strategy_performance(
    strategies: list,
    last_perf_warned: dict[str, str],
    today_utc_str: str,
    warnings_out: "list | None" = None,
) -> dict[str, float]:
    """
    Recompute each strategy's live-performance multiplier from closed trades in
    signals.db (src/utils/strategy_performance.py). Any strategy that has turned
    bad enough to warrant a look (down-weighted automatically, never auto-disabled)
    contributes ONE compact line to `warnings_out` — the caller sends a single
    consolidated message rather than one Telegram message per strategy, which used
    to flood ~12 alerts in a burst on every (re)start.
    """
    try:
        perf = strategy_performance.get_all_performance([s.name for s in strategies])
    except Exception as exc:
        logger.error(f"Strategy performance refresh failed: {exc}")
        return {}

    for name, p in perf.items():
        if p.trades >= strategy_performance.MIN_SAMPLE_SIZE:
            logger.info(
                f"Strategy perf: {name} trades={p.trades} win_rate={p.win_rate:.0%} "
                f"expectancy={p.expectancy_r:+.2f}R multiplier={p.multiplier:.2f}x"
                + (f" ⚠️ {p.warn_reason}" if p.should_warn else "")
            )
        if p.should_warn and last_perf_warned.get(name) != today_utc_str:
            if warnings_out is not None:
                warnings_out.append(
                    f"• <b>{name}</b>: {p.warn_reason} "
                    f"({p.win_rate:.0%} win, {p.expectancy_r:+.2f}R → ×{p.multiplier:.2f})"
                )
            last_perf_warned[name] = today_utc_str

    return {name: p.multiplier for name, p in perf.items()}


def _refresh_pair_performance(
    symbols: list[str],
) -> dict[tuple[str, str], pair_performance.PairPerformance]:
    """Recompute every (symbol, strategy) pair's live performance
    (src/utils/pair_performance.py) — backs the hard proven-edge gate applied
    just before send. Unlike the strategy/symbol refreshers this doesn't warn
    over Telegram (it's not down-weighting anything the user needs to review;
    a pair that never proves itself just quietly never unlocks sending)."""
    try:
        return pair_performance.get_all_performance(symbols, list(STRATEGY_GROUPS.keys()))
    except Exception as exc:
        logger.error(f"Pair performance refresh failed: {exc}")
        return {}


def _refresh_symbol_performance(
    symbols: list[str],
    last_perf_warned: dict[str, str],
    today_utc_str: str,
    warnings_out: "list | None" = None,
) -> dict[str, float]:
    """Same idea as _refresh_strategy_performance(), sliced by symbol instead of
    strategy (src/utils/symbol_performance.py) — down-weighted automatically,
    never auto-disabled. `last_perf_warned` is a separate dict from the
    strategy one (caller passes symbol_last_warned) since names could collide.
    Appends compact lines to `warnings_out` instead of sending per-symbol."""
    try:
        perf = symbol_performance.get_all_performance(symbols)
    except Exception as exc:
        logger.error(f"Symbol performance refresh failed: {exc}")
        return {}

    for name, p in perf.items():
        if p.trades >= symbol_performance.MIN_SAMPLE_SIZE:
            logger.info(
                f"Symbol perf: {name} trades={p.trades} win_rate={p.win_rate:.0%} "
                f"expectancy={p.expectancy_r:+.2f}R multiplier={p.multiplier:.2f}x"
                + (f" ⚠️ {p.warn_reason}" if p.should_warn else "")
            )
        if p.should_warn and last_perf_warned.get(name) != today_utc_str:
            if warnings_out is not None:
                warnings_out.append(
                    f"• <b>{name}</b>: {p.warn_reason} "
                    f"({p.win_rate:.0%} win, {p.expectancy_r:+.2f}R → ×{p.multiplier:.2f})"
                )
            last_perf_warned[name] = today_utc_str

    return {name: p.multiplier for name, p in perf.items()}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    setup_logging(level="INFO", log_file="logs/signals.log")
    strategies  = build_strategies()
    last_sent: dict[str, float] = {}
    # Separate, shorter cooldown for near-miss *logging* — a condition that stays
    # true for hours (e.g. a strategy sitting just under the score bar) would
    # otherwise write a near-identical row to signals.db every cycle.
    last_logged: dict[str, float] = {}
    # symbol:direction -> (fetched_at, TradeVerdict) — see _get_trade_verdict_cached.
    verdict_cache: dict[str, tuple[float, TradeVerdict]] = {}

    news_analyzer   = NewsAnalyzer(config)
    regime_detector = MarketRegimeDetector()
    last_news_date: str | None = None
    news_ctx_dict: dict = {}
    last_digest_date: str | None = None

    # Live per-strategy performance -> confluence-weight multipliers (down-weight
    # only — a strategy on a bad streak counts for less but is never auto-disabled;
    # should_warn just triggers a one-time Telegram notice for a human to review).
    strategy_multipliers: dict[str, float] = {}
    last_perf_date: str | None = None
    last_perf_warned: dict[str, str] = {}  # strategy -> date already warned about

    # Same idea, sliced by symbol (src/utils/symbol_performance.py) — see
    # _refresh_symbol_performance() below.
    symbol_multipliers: dict[str, float] = {}
    symbol_last_warned: dict[str, str] = {}  # symbol -> date already warned about

    # Per (symbol, strategy) pair — backs the hard proven-edge send gate, not
    # a score multiplier (src/utils/pair_performance.py).
    pair_perf: dict[tuple[str, str], pair_performance.PairPerformance] = {}

    tg.send(
        "✅ Signal bot started\n"
        f"Watching: {', '.join(SYMBOLS)}\n"
        f"{len(strategies)} strategies | Score-based (min {MIN_SCORE_TO_SEND:.0f}/{MAX_SCORE:.0f} to send) | "
        f"Freshness: {FRESHNESS_MINS}min | Morning digest: {DIGEST_HOUR_LOCAL}:00 IL"
    )
    logger.info(f"Started. symbols={SYMBOLS}")

    while True:
        cycle_start = time.time()
        utc_label   = datetime.now(timezone.utc).strftime("%H:%M UTC")
        logger.info(f"─── Cycle {utc_label} ───")

        # ── Daily news context refresh (economic-calendar blackout gate) ────
        today_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if last_news_date != today_utc_str:
            news_ctx_dict = _refresh_news_context(news_analyzer)
            last_news_date = today_utc_str

        # ── Morning digest (AI/tech + geopolitical + market news) ───────────
        now_il = datetime.now(timezone.utc).astimezone(_DIGEST_TZ)
        il_date_str = now_il.strftime("%Y-%m-%d")
        if last_digest_date != il_date_str and now_il.hour >= DIGEST_HOUR_LOCAL:
            _send_morning_digest(news_analyzer)
            last_digest_date = il_date_str

        # ── Daily strategy-performance refresh (adaptive confluence weighting) ──
        if last_perf_date != today_utc_str:
            perf_warnings: list[str] = []
            strategy_multipliers = _refresh_strategy_performance(
                strategies, last_perf_warned, today_utc_str, perf_warnings
            )
            symbol_multipliers = _refresh_symbol_performance(
                SYMBOLS, symbol_last_warned, today_utc_str, perf_warnings
            )
            pair_perf = _refresh_pair_performance(SYMBOLS)
            # One consolidated notice per day instead of ~16 separate messages.
            if perf_warnings:
                tg.send(
                    "⚠️ <b>Underperformers auto-down-weighted</b> "
                    f"({len(perf_warnings)}) — still active, review when you can:\n"
                    + "\n".join(perf_warnings)
                )
            last_perf_date = today_utc_str

        for symbol in SYMBOLS:
            # 1. Session gate for US stocks
            if not _is_market_open(symbol):
                logger.debug(f"{symbol}: US market closed — skipping")
                continue

            # 1b. Session gate for forex/commodities (crypto always passes this —
            # check_trading_session special-cases it to always-open). This is a hard
            # gate, not a score penalty: a closed market shouldn't produce signals no
            # matter how good the setup looks.
            is_forex = symbol not in US_EQUITIES
            if is_forex:
                trading_session = TradingFilters.check_trading_session(symbol)
                if not trading_session["allowed"]:
                    logger.debug(f"{symbol}: {trading_session['reason']} — skipping")
                    continue

            # Session quality info (for forex/commodities) — soft scoring input
            session_info = (
                TradingFilters.forex_session_quality(symbol)
                if is_forex else
                {"quality": "optimal", "session": "NYSE", "reason": ""}
            )

            try:
                # 2. Fetch data
                df1h = yahoo_data.fetch_1h(symbol)
                if df1h.empty or len(df1h) < 30:
                    logger.warning(f"{symbol}: insufficient 1h data — skipped")
                    continue

                # 3. Freshness gate
                if not yahoo_data.is_fresh(df1h, FRESHNESS_MINS):
                    last_bar_ts = df1h.index[-1]
                    logger.info(f"{symbol}: stale data (last bar={last_bar_ts}) — skipped")
                    continue

                df4h     = yahoo_data.fetch_4h(symbol)
                df_daily = yahoo_data.fetch_daily(symbol)

                df1h = apply_all_indicators(df1h)
                if not df4h.empty:
                    df4h = apply_all_indicators(df4h)

                has_vol     = yahoo_data.has_volume(df1h)
                rsi, adx    = _rsi_adx_snapshot(df1h)
                daily_trend = _daily_trend(df_daily)

                # Market regime (daily chart) — feeds the scoring engine's regime-fit
                # component. detect() itself falls back to RANGING on insufficient data.
                regime = None
                if not df_daily.empty:
                    try:
                        regime = regime_detector.detect(df_daily, symbol)
                    except Exception as exc:
                        logger.debug(f"{symbol}: regime detection failed: {exc}")
                regime_label = regime.value if regime is not None else "unknown"

                # 4H direction label (display only)
                if not df4h.empty and "ema_50" in df4h.columns:
                    e50  = df4h.iloc[-1].get("ema_50",  float("nan"))
                    e200 = df4h.iloc[-1].get("ema_200", float("nan"))
                    if not pd.isna(e50) and not pd.isna(e200):
                        h4_dir = (f"EMA50 {'>' if float(e50) > float(e200) else '<'} EMA200 "
                                  f"({float(e50):.2f} vs {float(e200):.2f})")
                    else:
                        h4_dir = "N/A"
                else:
                    h4_dir = "N/A"

                # ── Collect raw signals ──────────────────────────────────
                raw: dict[str, list] = defaultdict(list)

                for strat in strategies:
                    if symbol not in strat.SUPPORTED_SYMBOLS:
                        continue
                    if strat.name in VOLUME_STRATEGIES and not has_vol:
                        continue
                    try:
                        sig = strat.check_entry_signal(
                            df1h, "1h", df4h if not df4h.empty else None
                        )
                    except Exception as exc:
                        logger.error(f"{strat.name}/{symbol} error: {exc}")
                        continue
                    if sig.signal and sig.direction:
                        if _is_counter_trend_mean_reversion(strat.name, sig.direction, daily_trend):
                            logger.debug(
                                f"{symbol} {strat.name} {sig.direction} blocked — "
                                f"counter to daily {daily_trend}"
                            )
                        else:
                            raw[sig.direction].append((strat, sig))

                # ── Pass 1: score every direction that clears the hard gates ──
                # A symbol can have both a 'long' and a 'short' candidate in the
                # same cycle (e.g. a longer-term trend strategy vs. a short-term
                # structure break). Sending both at once is exactly the kind of
                # whipsaw that erodes trust, so only the stronger direction is
                # ever eligible to send — the weaker one is still logged (so it's
                # visible on the dashboard) but explicitly marked as outranked.
                candidates = []
                for direction, entries in raw.items():
                    strat_names = [s.name for s, _ in entries]

                    # 2026-08-12: was `max(entries, key=rr_score)` — picked whichever
                    # agreeing strategy promised the widest nominal reward:risk. Live
                    # data (~600 closed trades) showed that's backwards: win rate falls
                    # monotonically as RR widens (47.6% at RR~1.0 down to 2.3% at RR~4.0,
                    # far below the breakeven line at every step past ~1.5), because a
                    # farther take-profit is mechanically less likely to be reached
                    # before the stop — the score/selection logic was treating a bigger
                    # nominal number as "better" without accounting for the matching
                    # drop in hit-probability. Selecting by live strategy expectancy
                    # (strategy_performance.py's multiplier, already computed above)
                    # instead picks whichever agreeing strategy has actually been
                    # winning, not whichever one is promising the most.
                    def selection_score(item):
                        strat, _ = item
                        return strategy_multipliers.get(strat.name, 1.0)

                    best_strat, best_sig = max(entries, key=selection_score)
                    best_rr = _rr(best_sig.entry_price, best_sig.stop_loss, best_sig.take_profit)

                    # Hard gate: structurally bad R:R
                    if best_rr < MIN_RR_HARD_FLOOR:
                        logger.debug(
                            f"{symbol} {direction}: R:R={best_rr:.2f} < "
                            f"{MIN_RR_HARD_FLOOR} floor — skipped"
                        )
                        continue

                    # Hard gate: implausible R:R (near-zero-risk stop — a data/calc
                    # bug, not a real edge; live data showed one such signal at
                    # R:R=165 that lost instantly). Don't let "highest nominal R:R"
                    # selection ever trust a number this extreme.
                    if best_rr > MAX_RR_SANITY_CEILING:
                        logger.warning(
                            f"{symbol} {direction}: R:R={best_rr:.1f} exceeds sanity "
                            f"ceiling ({MAX_RR_SANITY_CEILING}) — likely a near-zero-risk "
                            f"stop bug, skipped ({strat_names})"
                        )
                        continue

                    # Hard gate: news blackout around high-impact economic events
                    blackout = TradingFilters.check_news_blackout(symbol, news_ctx_dict)
                    if not blackout["allowed"]:
                        logger.info(f"{symbol} {direction}: {blackout['reason']}")
                        continue

                    # Hard gate: news sentiment (crypto only)
                    if symbol in CRYPTO_SYMBOLS:
                        suppress, suppress_reason = cn.should_suppress(symbol, direction)
                        if suppress:
                            logger.info(f"{symbol} {direction}: {suppress_reason}")
                            continue

                    h4_status = _h4_status(df4h if not df4h.empty else None, direction)
                    result = score_signal(
                        strat_names, STRATEGY_GROUPS, best_rr, h4_status,
                        session_info.get("quality", "normal"), regime,
                        strategy_multipliers=strategy_multipliers,
                        symbol=symbol, symbol_multipliers=symbol_multipliers,
                    )

                    if result.total < NEAR_MISS_LOG_THRESHOLD:
                        logger.debug(
                            f"{symbol} {direction}: score={result.total:.0f} — too low, ignored"
                        )
                        continue

                    candidates.append((direction, strat_names, best_sig, best_rr, result))

                if not candidates:
                    continue

                # ── Pass 2: only the highest-scoring direction may send ──────
                candidates.sort(key=lambda c: c[4].total, reverse=True)
                (direction, strat_names, best_sig, best_rr, result), *losers = candidates

                now_ts = time.time()

                for l_direction, l_names, l_sig, l_rr, l_result in losers:
                    l_key = f"{symbol}:{l_direction}"
                    if now_ts - last_logged.get(l_key, 0) < NEAR_MISS_LOG_COOLDOWN_SECONDS:
                        continue
                    last_logged[l_key] = now_ts
                    signal_log.log_signal(
                        symbol=symbol, direction=l_direction, methods=_augment_with_mix(l_names),
                        score=l_result.total, score_breakdown=l_result.breakdown,
                        tier=l_result.tier, entry_price=l_sig.entry_price,
                        stop_loss=l_sig.stop_loss, take_profit=l_sig.take_profit,
                        rr=l_rr, regime=regime_label,
                        session_quality=session_info.get("quality"),
                        daily_trend=daily_trend,
                        reason=f"{l_sig.reason} [outranked: {direction} scored "
                               f"{result.total:.0f} vs {l_result.total:.0f} this cycle]",
                        status="rejected",
                    )
                    logger.info(
                        f"{symbol} {l_direction}: score={l_result.total:.0f} but outranked "
                        f"by {direction} ({result.total:.0f}) this cycle — logged, not sent"
                    )

                if result.total < MIN_SCORE_TO_SEND:
                    key = f"{symbol}:{direction}"
                    if now_ts - last_logged.get(key, 0) >= NEAR_MISS_LOG_COOLDOWN_SECONDS:
                        last_logged[key] = now_ts
                        signal_log.log_signal(
                            symbol=symbol, direction=direction, methods=_augment_with_mix(strat_names),
                            score=result.total, score_breakdown=result.breakdown,
                            tier=result.tier, entry_price=best_sig.entry_price,
                            stop_loss=best_sig.stop_loss, take_profit=best_sig.take_profit,
                            rr=best_rr, regime=regime_label,
                            session_quality=session_info.get("quality"),
                            daily_trend=daily_trend, reason=best_sig.reason,
                            status="rejected",
                        )
                        logger.info(
                            f"{symbol} {direction}: near-miss score={result.total:.0f} "
                            f"(<{MIN_SCORE_TO_SEND:.0f}) — logged, not sent"
                        )
                    else:
                        logger.debug(
                            f"{symbol} {direction}: near-miss score={result.total:.0f} "
                            f"— logging cooldown active, skipped"
                        )
                    continue

                # Hard gate: proven pair edge (src/utils/pair_performance.py).
                # 2026-08-05: user wants materially fewer, higher-conviction
                # signals — a backtest showed no single lever (score, symbol,
                # direction alone) gets there, but requiring at least one
                # contributing strategy to have an actually-proven win rate on
                # THIS symbol does. Logged as a near-miss (not silently
                # dropped) so it's still visible on the dashboard.
                if not pair_performance.has_proven_edge(symbol, strat_names, pair_perf):
                    key = f"{symbol}:{direction}"
                    if now_ts - last_logged.get(key, 0) >= NEAR_MISS_LOG_COOLDOWN_SECONDS:
                        last_logged[key] = now_ts
                        signal_log.log_signal(
                            symbol=symbol, direction=direction, methods=_augment_with_mix(strat_names),
                            score=result.total, score_breakdown=result.breakdown,
                            tier=result.tier, entry_price=best_sig.entry_price,
                            stop_loss=best_sig.stop_loss, take_profit=best_sig.take_profit,
                            rr=best_rr, regime=regime_label,
                            session_quality=session_info.get("quality"),
                            daily_trend=daily_trend,
                            reason=f"{best_sig.reason} [no proven pair edge for {symbol}]",
                            status="rejected",
                        )
                        logger.info(
                            f"{symbol} {direction}: score={result.total:.0f} OK but no strategy in "
                            f"{strat_names} has a proven edge on {symbol} — logged, not sent"
                        )
                    continue

                # Gate: cooldown
                key = f"{symbol}:{direction}"
                now = time.time()
                if now - last_sent.get(key, 0) < COOLDOWN_SECONDS:
                    logger.debug(f"{key}: cooldown active — skipped")
                    continue

                # ── AI news sanity check (last gate before send — see comment
                # near _get_trade_verdict for why this only runs here, not on
                # every candidate) ──────────────────────────────────────────
                verdict = _get_trade_verdict_cached(
                    verdict_cache, news_analyzer, symbol, direction, strat_names, best_sig.reason,
                    best_sig.entry_price, best_sig.stop_loss, best_sig.take_profit, best_rr,
                )
                send_score = result.total
                send_tier = result.tier
                send_breakdown = result.breakdown
                send_reason = best_sig.reason

                if verdict.checked and verdict.risk_flag == "avoid" and verdict.confidence >= NEWS_VETO_MIN_CONFIDENCE:
                    signal_log.log_signal(
                        symbol=symbol, direction=direction, methods=_augment_with_mix(strat_names),
                        score=result.total, score_breakdown=dict(result.breakdown, news_ai_veto=verdict.reasoning),
                        tier=result.tier, entry_price=best_sig.entry_price,
                        stop_loss=best_sig.stop_loss, take_profit=best_sig.take_profit,
                        rr=best_rr, regime=regime_label,
                        session_quality=session_info.get("quality"),
                        daily_trend=daily_trend,
                        reason=f"{best_sig.reason} [AI news veto: {verdict.reasoning}]",
                        status="rejected",
                    )
                    logger.info(f"{key}: AI news veto (confidence {verdict.confidence}/10) — {verdict.reasoning} — not sent")
                    continue

                if verdict.checked:
                    adjustment = _news_score_adjustment(verdict)
                    if adjustment != 0.0:
                        send_score = round(max(0.0, min(100.0, result.total + adjustment)), 2)
                        send_tier = tier_for_score(send_score)
                        send_breakdown = dict(result.breakdown, news_ai=round(adjustment, 2))
                        send_reason = f"{best_sig.reason} [AI news: {verdict.reasoning}]"

                    if send_score < MIN_SCORE_TO_SEND:
                        signal_log.log_signal(
                            symbol=symbol, direction=direction, methods=_augment_with_mix(strat_names),
                            score=send_score, score_breakdown=send_breakdown,
                            tier=send_tier, entry_price=best_sig.entry_price,
                            stop_loss=best_sig.stop_loss, take_profit=best_sig.take_profit,
                            rr=best_rr, regime=regime_label,
                            session_quality=session_info.get("quality"),
                            daily_trend=daily_trend, reason=send_reason,
                            status="rejected",
                        )
                        logger.info(
                            f"{key}: score {result.total:.0f}->{send_score:.0f} after AI news "
                            f"check ({verdict.reasoning}) — below bar, not sent"
                        )
                        continue

                # ── Build & send ────────────────────────────────────
                crypto_ctx = ""
                if symbol in CRYPTO_SYMBOLS:
                    try:
                        crypto_ctx = cn.format_crypto_context(symbol, direction)
                    except Exception:
                        pass

                # Log first to get a real trade ID, THEN build/send the message with
                # that ID embedded (2026-07-28 — the user wants every message
                # traceable to a specific trade, especially after being away for a
                # few hours and coming back to a wall of notifications). Side
                # benefit: a signal that clears the score bar is now always
                # recorded regardless of whether the Telegram send itself
                # succeeds — previously a flaky API call could silently drop a
                # real qualifying signal from signal_log/strategy_performance
                # tracking entirely, not just fail to notify about it.
                row_id = signal_log.log_signal(
                    symbol=symbol, direction=direction, methods=_augment_with_mix(strat_names),
                    score=send_score, score_breakdown=send_breakdown,
                    tier=send_tier, entry_price=best_sig.entry_price,
                    stop_loss=best_sig.stop_loss, take_profit=best_sig.take_profit,
                    rr=best_rr, regime=regime_label,
                    session_quality=session_info.get("quality"),
                    daily_trend=daily_trend, reason=send_reason,
                    status="sent",
                )
                send_result = ScoreResult(total=send_score, breakdown=send_breakdown, tier=send_tier)
                msg = _build_message(
                    row_id, symbol, direction, strat_names,
                    best_sig.entry_price, best_sig.stop_loss, best_sig.take_profit,
                    send_reason, h4_dir, daily_trend,
                    session_info, rsi, adx, send_result, regime_label, crypto_ctx,
                )
                if tg.send(msg):
                    last_sent[key] = now
                    logger.info(
                        f"✅ SIGNAL SENT: {key} (#{row_id}) | score={send_score:.0f} "
                        f"({send_tier}) | {len(strat_names)} methods "
                        f"({', '.join(strat_names)}) | R:R={best_rr:.1f} | "
                        f"entry={best_sig.entry_price:.5f} | regime={regime_label} | "
                        f"session={session_info['quality']}"
                    )
                else:
                    logger.error(f"Failed to send Telegram for {key} (trade #{row_id} still logged)")

            except Exception as exc:
                logger.error(f"Cycle error for {symbol}: {exc}", exc_info=True)

        elapsed   = time.time() - cycle_start
        # Liveness stamp for the supervisor / /api/health: written at the END of
        # every cycle so a hung fetch/scoring pass (process up but not working)
        # shows up as a stale heartbeat, not a false "alive".
        heartbeat.beat("main_signals", extra={"cycle_seconds": round(elapsed, 1),
                                              "symbols": len(SYMBOLS)})
        sleep_for = max(10, CYCLE_SECONDS - elapsed)
        logger.info(f"Cycle done in {elapsed:.0f}s. Sleeping {sleep_for:.0f}s.")
        time.sleep(sleep_for)


if __name__ == "__main__":
    from src.utils.single_instance import acquire_or_exit
    acquire_or_exit("main_signals")
    try:
        main()
    except KeyboardInterrupt:
        tg.send("🛑 Signal bot stopped.")
        logger.info("Stopped by user.")
