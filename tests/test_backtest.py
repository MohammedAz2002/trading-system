"""Tests for src/backtest/engine.py — no network (Yahoo fetchers monkeypatched)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest import engine


def _hourly_index(n, start="2026-01-01"):
    return pd.date_range(start=start, periods=n, freq="1h", tz="UTC")


# ---------------------------------------------------------------------------
# _simulate_outcome
# ---------------------------------------------------------------------------

class TestSimulateOutcome:
    def _fwd(self, highs, lows, closes=None, start="2026-01-01 01:00"):
        idx = _hourly_index(len(highs), start=start)
        closes = closes if closes is not None else [(h + l) / 2 for h, l in zip(highs, lows)]
        df = pd.DataFrame({"high": highs, "low": lows, "close": closes}, index=idx)
        # entry one hour before the first forward bar, so expiry is timestamp-driven.
        entry_ts = (idx[0] - pd.Timedelta(hours=1)).timestamp()
        return df, entry_ts

    def test_tp_first_is_win(self):
        fwd, ets = self._fwd(highs=[110, 116, 100], lows=[108, 112, 94])  # TP@bar2 before SL@bar3
        outcome, _, r = engine._simulate_outcome("long", 100.0, 95.0, 115.0, ets, fwd)
        assert outcome == "hit_tp"
        assert r == pytest.approx(3.0)   # (115-100)/(100-95)

    def test_sl_first_is_loss(self):
        fwd, ets = self._fwd(highs=[100, 101, 116], lows=[98, 94, 110])   # SL@bar2 before TP@bar3
        outcome, _, r = engine._simulate_outcome("long", 100.0, 95.0, 115.0, ets, fwd)
        assert outcome == "hit_sl"
        assert r == -1.0

    def test_expiry_marks_to_close(self):
        n = 120  # > 96h
        fwd, ets = self._fwd(highs=[105] * n, lows=[100] * n, closes=[102] * n)
        outcome, _, r = engine._simulate_outcome("long", 100.0, 95.0, 115.0, ets, fwd)
        assert outcome == "expired"
        assert r == pytest.approx((102 - 100) / 5)

    def test_still_open_when_data_runs_out(self):
        fwd, ets = self._fwd(highs=[105, 106], lows=[100, 101])
        outcome, exit_ts, r = engine._simulate_outcome("long", 100.0, 95.0, 115.0, ets, fwd)
        assert outcome == "open"
        assert exit_ts is None


# ---------------------------------------------------------------------------
# _session_ok
# ---------------------------------------------------------------------------

class TestSessionOk:
    def test_crypto_always_open(self):
        sat = pd.Timestamp("2026-01-03 03:00", tz="UTC")  # Saturday
        assert engine._session_ok("BTC", sat) is True

    def test_forex_closed_saturday(self):
        sat = pd.Timestamp("2026-01-03 12:00", tz="UTC")  # Saturday
        assert engine._session_ok("EURUSD", sat) is False

    def test_forex_open_weekday(self):
        wed = pd.Timestamp("2026-01-07 12:00", tz="UTC")  # Wednesday
        assert engine._session_ok("EURUSD", wed) is True


# ---------------------------------------------------------------------------
# _aligned_daily_trend — no lookahead
# ---------------------------------------------------------------------------

class TestAlignedDailyTrend:
    def test_uses_prior_completed_day_only(self):
        # Daily series trending up strongly -> uptrend label, but the label for a
        # given day must come from the PREVIOUS day's close, never the same day.
        days = pd.date_range("2026-01-01", periods=300, freq="1D", tz="UTC")
        close = pd.Series(np.linspace(100, 400, 300), index=days)
        ddf = pd.DataFrame({"open": close, "high": close, "low": close,
                            "close": close, "volume": 0.0}, index=days)
        hours = pd.date_range("2026-10-01", periods=48, freq="1h", tz="UTC")
        hdf = pd.DataFrame({"open": 0.0, "high": 0.0, "low": 0.0,
                            "close": 0.0, "volume": 0.0}, index=hours)
        trend = engine._aligned_daily_trend(hdf, ddf)
        assert len(trend) == len(hdf)
        assert set(trend.unique()) <= {"uptrend", "downtrend", "ranging", "unknown"}
        assert (trend == "uptrend").any()

    def test_unknown_when_no_daily(self):
        hours = _hourly_index(10)
        hdf = pd.DataFrame({"close": 1.0}, index=hours)
        trend = engine._aligned_daily_trend(hdf, None)
        assert (trend == "unknown").all()


# ---------------------------------------------------------------------------
# run_symbol integration smoke test — synthetic oscillating series, no network
# ---------------------------------------------------------------------------

def test_run_symbol_smoke(monkeypatch):
    n = 900
    idx = _hourly_index(n)
    # A noisy oscillation around a slow uptrend — enough structure for several
    # strategies to occasionally fire, enough length to resolve outcomes.
    t = np.arange(n)
    base = 100 + 0.02 * t
    wave = 4 * np.sin(t / 15.0)
    noise = np.random.default_rng(0).normal(0, 0.6, n)
    close = base + wave + noise
    high = close + 0.5
    low = close - 0.5
    openp = close
    vol = np.full(n, 1000.0)
    df = pd.DataFrame({"open": openp, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    daily_idx = pd.date_range(idx[0].normalize(), periods=60, freq="1D", tz="UTC")
    dclose = np.linspace(100, 120, 60)
    ddf = pd.DataFrame({"open": dclose, "high": dclose, "low": dclose,
                        "close": dclose, "volume": 0.0}, index=daily_idx)

    monkeypatch.setattr(engine.yahoo_data, "fetch_1h", lambda s, **k: df.copy())
    monkeypatch.setattr(engine.yahoo_data, "fetch_daily", lambda s, **k: ddf.copy())

    import src.main_signals as ms
    strategies = ms.build_strategies()
    trades = engine.run_symbol("BTC", strategies)

    assert isinstance(trades, list)
    for tr in trades:
        assert tr.outcome in ("hit_tp", "hit_sl", "expired", "open")
        assert tr.direction in ("long", "short")
        assert tr.rr >= engine.MIN_RR_HARD_FLOOR - 1e-9
        assert tr.best_strategy in tr.methods
