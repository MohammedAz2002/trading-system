# Signal Bot — Multi-Strategy Trading Signals via Telegram

Signals-only bot. Fetches live market data from Yahoo Finance every 5 minutes,
runs 8 strategies across 11 instruments, and sends high-conviction signals to Telegram.
**No orders are placed** — you decide whether to act on each signal.

A signal fires only when **all gates pass**:
confluence (≥2 diverse strategies) → 4H EMA alignment → R:R ≥ 1.5 → session → cooldown.
Crypto signals also include Fear & Greed Index + CryptoPanic news context.

## Symbols

| Symbol  | Type              | Yahoo Ticker | Session  |
|---------|-------------------|--------------|----------|
| XAUUSD  | Gold Futures      | GC=F         | 24/5     |
| XPTUSD  | Platinum Futures  | PL=F         | 24/5     |
| BTC     | Crypto (Bitcoin)  | BTC-USD      | 24/7     |
| ETH     | Crypto (Ethereum) | ETH-USD      | 24/7     |
| SOL     | Crypto (Solana)   | SOL-USD      | 24/7     |
| XRP     | Crypto (Ripple)   | XRP-USD      | 24/7     |
| EURUSD  | Forex             | EURUSD=X     | 24/5     |
| GBPUSD  | Forex             | GBPUSD=X     | 24/5     |
| USDJPY  | Forex             | USDJPY=X     | 24/5     |
| INTC    | Stock (Intel)     | INTC         | NYSE hrs |
| GOOGL   | Stock (Alphabet)  | GOOGL        | NYSE hrs |

## Strategies (8 total)

| Strategy          | Signal logic                                           | Tightened from |
|-------------------|--------------------------------------------------------|----------------|
| TrendFollowing    | EMA 50/200 aligned + ADX ≥ 20                         | ADX was 15     |
| MACDCrossover     | Fresh MACD/signal crossover + ADX ≥ 20 (event-driven) | New            |
| MeanReversion     | Price AT/below lower BB + RSI < 40                    | Was "within 1%"|
| Breakout          | Donchian break + volume ≥ 1.2×                        | —              |
| Momentum          | Fresh EMA 9/21 crossover + ADX ≥ 20                   | Was alignment  |
| VolumeBreakout    | Price ≥ 1×ATR spike + volume ≥ 1.5×                   | Was 0.5×/1.1×  |
| FibonacciPullback | Price in 38.2–61.8% golden zone + RSI < 55            | Was 23.6–78.6% |
| SmartMoneyFlow    | OBV 3-bar trend + volume ≥ 1.5× + RSI in range        | Was 1.1×       |

Volume strategies skip forex (no reliable volume in Yahoo Finance forex data).

## Crypto analysis layers

For BTC, ETH, SOL, XRP each signal also checks:

- **Fear & Greed Index** (alternative.me) — shown in message; extreme readings boost confidence
- **CryptoPanic news** — strongly bearish news suppresses LONG signals, bullish news suppresses SHORT
- **All 8 strategies** run (real volume available, 24/7 market)

## Setup

### 1. Install dependencies
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Configure `.env`
The `.env` file is pre-filled with your Telegram credentials:
```
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

### 3. Run
```bash
python -m src.main_signals
```

The bot sends a startup message to Telegram, then sends a signal message
every time a new entry condition is detected (with a 4-hour cooldown per
strategy+symbol+direction so you don't get spammed).

## Tests

```bash
python -m pytest tests/ -v
```

50 tests covering all indicators, strategies, and risk manager.
IBKR/database test scripts have been moved to `tests/archive/`.

## Architecture

```
src/main_signals.py          — main loop (5-min cycle)
src/data/yahoo_data.py       — Yahoo Finance fetcher (15m + 4H bars)
src/indicators/technical.py  — EMA, RSI, ADX, BB, Donchian, ATR, OBV, Swing
src/strategies/              — 7 strategy implementations
src/utils/telegram_notifier.py — Telegram HTTP sender
src/utils/risk_manager.py    — position sizing helpers (informational)
```
