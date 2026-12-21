# Signal Bot — Multi-Strategy Trading Signals via Telegram

Signals-only bot. On a short cycle it pulls live **1-hour** bars from Yahoo
Finance for 6 instruments, runs a battery of strategies, scores the survivors,
and sends high-conviction signals to Telegram. **No orders are placed** — you
decide whether to act on each signal and mirror it on your own broker.

On top of the signal engine runs a small **team of in-bot agents** that measure
the live edge, report it as a single daily briefing, propose improvements for
your approval, and answer you in Telegram — you can even address each specialist
by name or have them discuss a question together (see [Agents](#agents)). The
whole thing is built to run **24/7 in the cloud** (see [Running 24/7](#running-247)).

## Symbols (6)

| Symbol  | Type              | Yahoo Ticker | Session |
|---------|-------------------|--------------|---------|
| BTC     | Crypto (Bitcoin)  | BTC-USD      | 24/7    |
| ETH     | Crypto (Ethereum) | ETH-USD      | 24/7    |
| XRP     | Crypto (Ripple)   | XRP-USD      | 24/7    |
| EURUSD  | Forex             | EURUSD=X     | 24/5    |
| GBPUSD  | Forex             | GBPUSD=X     | 24/5    |
| USDJPY  | Forex             | USDJPY=X     | 24/5    |

Symbols with a consistently negative edge were retired — most recently
**XAUUSD** (gold), dropped 2026-12-18 on the Optimizer's evidence (net negative
over 300+ backtested trades); earlier XPTUSD, SOL, INTC, GOOGL. See the comment
block in `src/main_signals.py`. The `LiquiditySweep_Wide` strategy is also
restricted to BTC/EUR/GBP (it lost on the others). Live analytics are scoped to
the current symbols, so stats never report on a retired market.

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
`symbol_performance.py`) **down-weight** — never auto-disable — any
under-performers; they're reported together in a single consolidated daily
Telegram notice (not one message each).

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

A team of software agents runs inside the bot (`src/agents/`), built on a shared
pure analytics core (`analytics.py`) and a no-lookahead **backtest engine**
(`src/backtest/engine.py`). All are **read-only** with respect to trading — they
report and recommend, never place or change a trade — and every AI call fails
open to plain data if Gemini is unavailable.

| Agent | Role | Where it shows up |
|-------|------|-------------------|
| **Tracker** | Measures the live edge (scoped to current symbols): expectancy / win-rate / drawdown overall and by symbol, direction, strategy, pair, daily-trend; score **calibration**; edge **drift**; daily snapshot history. | `/api/tracker*` |
| **Optimizer** | Replays history through the real engine and proposes **evidence-backed changes** (drop/add a symbol, restrict a weak pair, direction skew). **Recommend-only.** Weekly, or on demand. | `/report`, `/api/optimizer/*`, the Desk |
| **The Desk** | Convenes the team once a day into **one** short Telegram briefing — Maya (performance), Sam (risk + open trades by #id), Quinn (strategy/weak points), Nova (macro), Alex (lead conclusion). Replaces the old scattered messages. | Telegram, `/api/desk`, `POST /api/desk/run` |
| **Concierge** | Two-way chat: message the bot and a specialist answers, grounded in live data. Address anyone by name — Alex (lead), Maya, Sam, Quinn, Nova (markets, with **live web search** for any ticker). Only the configured chat id is answered. | Telegram (`src/concierge_bot.py`) |
| **Roundtable** | The agents **confer**: each sees the discussion so far and responds, then Alex concludes. | Telegram `/huddle [topic]` |

The **Reporter** (`reporter.py`) still builds the underlying performance summary
used by the Desk. A **decisions log** (`decisions.py`) lets the lead answer "what
did we change / what's planned". The Optimizer runs one expensive replay weekly
and answers every "what-if" analytically on that trade set.

### Talking to the team (Telegram)

```
what's open?                      -> Alex (lead), by default
Maya, how are we doing this week? -> performance
Sam, what's our risk right now?   -> risk
Nova, what about Nvidia?          -> markets & news, with live web search
/huddle are we too exposed?       -> the whole team discusses, Alex concludes
/brief                            -> full daily briefing on demand
```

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
python -m src.supervisor          # RECOMMENDED: runs + babysits everything
```

The **supervisor** is the single entry point: it launches and keeps alive the
engine, the dashboard/agents, and the two-way chat bot, restarting any that
crash or hang and alerting you on Telegram. Don't also start the pieces by hand
alongside it (each takes a single-instance lock). To run them individually:

```bash
python -m src.main_signals        # the signal engine (sends to Telegram)
python -m src.dashboard_server    # dashboard + agents  ->  http://localhost:5050
python -m src.concierge_bot       # the two-way "Ask the team" chat bot
```

The dashboard serves the signals view at `/`, the **agents report** at
`/report`, and a health check at `/api/health` (HTTP 503 if the engine stalls).

## Running 24/7

Built to run around the clock on an always-on host — even with your PC off.

- **Supervisor + heartbeat + `/api/health`:** the engine stamps a heartbeat each
  cycle; the supervisor restarts it if it crashes *or* hangs, and sends Telegram
  alerts on crash/recovery plus a once-a-day "all healthy".
- **Persistence:** all data (the SQLite DB and agent state) lives under
  **`DATA_DIR`** (default: project root; set it to a mounted volume in the
  cloud). On first boot the supervisor seeds `signals.db` from `seed/signals.db`
  so a fresh volume starts with real history instead of an empty-DB deadlock.
  The startup Telegram message reports whether storage is persistent.
- **Deploy:** `Dockerfile`, `Procfile` (`worker: python -m src.supervisor`) and
  `runtime.txt` are included. Full step-by-step for Railway / a VPS / Docker is
  in [`DEPLOY.md`](DEPLOY.md). On Railway: add a Volume at `/data` and set
  `DATA_DIR=/data`; set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`.

## Tests

```bash
python -m pytest tests/ -q --ignore=tests/archive
```

294 tests covering indicators, strategies, risk manager, signal log (incl. the
bar-by-bar outcome resolver), scoring, trade management, the backtest engine,
the agents (tracker/desk/optimizer/concierge/roundtable), persistence/seeding
and the heartbeat. (`tests/archive/` holds legacy async scripts that need extra
plugins — not part of the suite.)

## Architecture

```
src/supervisor.py              — 24/7 entry point: launches + restarts the children, alerts
src/main_signals.py            — signal engine (short cycle, 1h bars)
src/concierge_bot.py           — two-way Telegram listener (the "Ask the team" bot)
src/data/yahoo_data.py         — Yahoo fetcher (1h / 4h / daily, retries)
src/indicators/technical.py    — EMA, RSI, ADX, BB, Donchian, ATR, OBV, MACD, VWAP, swings
src/strategies/                — strategy implementations (+ parameter variants)
src/utils/scoring.py           — conviction score (symbol edge + anti-stacking)
src/utils/pair_performance.py  — per-(symbol,strategy) proven-edge gate
src/utils/*_performance.py     — adaptive down-weighting (strategy / symbol)
src/utils/trade_management.py  — breakeven / trailing / thesis-invalidation (advisory)
src/utils/signal_log.py        — SQLite store + bar-by-bar outcome resolver
src/utils/heartbeat.py         — liveness heartbeat (alive vs hung)
src/utils/paths.py             — DATA_DIR resolver + first-boot DB seeding
src/models/news_analyzer.py    — grounded Gemini news (blackout, veto, morning digest)
src/backtest/engine.py         — no-lookahead replay engine
src/agents/                    — analytics, tracker, reporter, optimizer,
                                 desk, concierge, roundtable, decisions
src/dashboard_server.py        — Flask dashboard + agent endpoints + background loops
seed/signals.db                — history snapshot to seed a fresh cloud volume
```

> Legacy, not used by the signal path: `src/main.py`, `src/web_api.py`,
> `src/data/ibkr_connector.py`, `src/data/database.py` (old IBKR/Supabase build).
