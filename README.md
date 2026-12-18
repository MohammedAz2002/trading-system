# Signal Bot — Multi-Strategy Trading Signals via Telegram

Signals-only bot. Every ~15 minutes it pulls live **1-hour** bars from Yahoo
Finance for 7 instruments, runs a battery of strategies, scores the survivors,
and sends high-conviction signals to Telegram. **No orders are placed** — you
decide whether to act on each signal and mirror it on your own broker.

On top of the signal engine run three in-bot **agents** — Tracker, Reporter,
Optimizer — that measure the live edge, show it, and propose improvements for
your approval (see [Agents](#agents)).

## Symbols (7)

| Symbol  | Type              | Yahoo Ticker | Session |
|---------|-------------------|--------------|---------|
| XAUUSD  | Gold Futures      | GC=F         | 24/5    |
| BTC     | Crypto (Bitcoin)  | BTC-USD      | 24/7    |
| ETH     | Crypto (Ethereum) | ETH-USD      | 24/7    |
| XRP     | Crypto (Ripple)   | XRP-USD      | 24/7    |
| EURUSD  | Forex             | EURUSD=X     | 24/5    |
| GBPUSD  | Forex             | GBPUSD=X     | 24/5    |
| USDJPY  | Forex             | USDJPY=X     | 24/5    |

Symbols with a consistently negative live edge (XPTUSD, SOL, INTC, GOOGL) were
retired — see the comment block in `src/main_signals.py`. The Optimizer agent
re-checks this against history and will flag a symbol to add or drop.

## How a signal is decided

There is no single AND-gate anymore. A candidate must clear the **hard gates**,
then clear a **conviction score**, then clear the **proven-edge gate**:

1. **Hard gates** (data integrity / spam control, in `src/main_signals.py`):
   session open · bar freshness (≤90 min) · R:R floor ≥ 1.0 and sanity ceiling
   ≤ 20 · counter-trend-mean-reversion daily block · Gemini news blackout ·
   crypto-sentiment suppression · per-symbol:direction cooldown (2h) · a
   real-time Gemini "AI news veto" just before send.
2. **Conviction score** (`src/utils/scoring.py`, 0–`MAX_SCORE`=24): after an
   audit found the old multi-factor score was non-predictive, the score was
   reduced to the two components that replicated out-of-sample — a **live
   symbol-edge** component and an **anti-stacking penalty** (4+ strategies
   piling on one call scores worse). Signals below the bar are logged as
   near-misses (visible on the dashboard), not sent.
3. **Proven-edge gate** (`src/utils/pair_performance.py`): at least one
   contributing (symbol, strategy) pair must have a **positive expectancy**
   (≥0.10R) over ≥10 closed trades. This is the main selectivity lever.

Per-strategy and per-symbol live performance (`strategy_performance.py`,
`symbol_performance.py`) **down-weight** — never auto-disable — and raise a
one-time Telegram notice for you to review.

## Strategies

17 strategy instances run (11 base strategies + a few faster/wider
parameter-variants that track their own live record separately — see
`build_strategies()`). Volume strategies are skipped for forex (no reliable
Yahoo forex volume). Note: with the current score, strategy *identity* mostly
affects which agreeing strategy's entry/stop/target is used and the proven-edge
gate; the edge lives in the per-pair statistics, not in the count of strategies.

## Crypto analysis layers

For BTC / ETH / XRP each signal also checks:
- **Fear & Greed Index** (alternative.me) — shown in the message.
- **CoinGecko** 24h/7d price-change sentiment — a strongly bearish reading
  suppresses longs, strongly bullish suppresses shorts.

## Agents

Three software agents run inside the dashboard process (`src/agents/`), built on
a shared pure analytics core (`analytics.py`) and a no-lookahead **backtest
engine** (`src/backtest/engine.py`).

| Agent | Role | Where it shows up |
|-------|------|-------------------|
| **Tracker** | Measures the live edge: expectancy / win-rate / drawdown overall and by symbol, direction, strategy, (symbol,strategy) pair, daily-trend; score **calibration**; and edge **drift**. Records a daily snapshot for long-term trend. | `/api/tracker`, `/api/tracker/history`, `/api/tracker/equity` |
| **Reporter** | Turns the Tracker snapshot into a daily Telegram performance briefing (+ an optional Gemini-written narrative). | Telegram, `/report` page |
| **Optimizer** | Replays months of history through the real engine and proposes **evidence-backed changes** (drop/add a symbol, restrict a weak pair, raise the score bar, direction skew). **Recommend-only — it never edits config or trades.** | `/report` page, `/api/optimizer/recommendations`, Telegram |

The Optimizer runs weekly in the background (and on demand via the **Run
Optimizer** button on `/report`). It runs one expensive replay and then answers
every "what-if" analytically on that trade set.

### Backtest engine

Replays real 1h history through the *same* strategies, gates, scoring and
outcome logic as live, with strict no-lookahead. It deliberately does **not**
model the live news/AI gates, the proven-edge learning gate, or post-open trade
management — so absolute numbers are a relative/upper-bound read, ideal for
comparing configurations. Run it directly:

```bash
python -m src.backtest.engine            # all live symbols
python -m src.backtest.engine BTC EURUSD # specific symbols
python -m src.agents.optimizer           # replay + print recommendations
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

Configure `.env` (git-ignored): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`,
`GEMINI_API_KEY`.

## Run

```bash
python -m src.main_signals        # the signal engine (sends to Telegram)
python -m src.dashboard_server    # dashboard + agents  ->  http://localhost:5050
```

The dashboard serves the signals view at `/` and the **agents report**
(performance + recommendations) at `/report`.

## Tests

```bash
python -m pytest tests/ -q --ignore=tests/archive
```

257 tests covering indicators, strategies, risk manager, signal log (incl. the
bar-by-bar outcome resolver), scoring, trade management, the backtest engine,
and the agents. (`tests/archive/` holds legacy async scripts that need extra
plugins — not part of the suite.)

## Architecture

```
src/main_signals.py            — signal engine (15-min cycle, 1h bars)
src/data/yahoo_data.py         — Yahoo fetcher (1h / 4h / daily, retries)
src/indicators/technical.py    — EMA, RSI, ADX, BB, Donchian, ATR, OBV, MACD, VWAP, swings
src/strategies/                — strategy implementations (+ parameter variants)
src/utils/scoring.py           — conviction score (symbol edge + anti-stacking)
src/utils/pair_performance.py  — per-(symbol,strategy) proven-edge gate
src/utils/*_performance.py     — adaptive down-weighting (strategy / symbol)
src/utils/trade_management.py  — breakeven / trailing / thesis-invalidation (advisory)
src/utils/signal_log.py        — SQLite store + bar-by-bar outcome resolver
src/models/news_analyzer.py    — grounded Gemini news (blackout, veto, morning digest)
src/backtest/engine.py         — no-lookahead replay engine
src/agents/                    — analytics, tracker, reporter, optimizer
src/dashboard_server.py        — Flask dashboard + agent endpoints + background loops
```

> Legacy, not used by the signal path: `src/main.py`, `src/web_api.py`,
> `src/data/ibkr_connector.py`, `src/data/database.py` (old IBKR/Supabase build).
