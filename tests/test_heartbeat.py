"""Tests for src/utils/heartbeat.py and the supervisor's pure helpers."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import heartbeat


def test_beat_and_read_roundtrip(tmp_path):
    p = tmp_path / "hb.json"
    heartbeat.beat("engine", extra={"cycle_seconds": 3.2}, path=p)
    hb = heartbeat.read(p)
    assert hb["component"] == "engine"
    assert hb["cycle_seconds"] == 3.2
    assert "ts" in hb and "iso" in hb


def test_age_none_when_missing(tmp_path):
    assert heartbeat.age_seconds(tmp_path / "nope.json") is None


def test_age_small_after_beat(tmp_path):
    p = tmp_path / "hb.json"
    heartbeat.beat("engine", path=p)
    age = heartbeat.age_seconds(p)
    assert age is not None and age < 5


def test_status_ok_when_fresh(tmp_path):
    p = tmp_path / "hb.json"
    heartbeat.beat("engine", path=p)
    st = heartbeat.status(max_age_seconds=60, path=p)
    assert st["ok"] is True and st["stale"] is False
    assert st["component"] == "engine"


def test_status_stale_when_old(tmp_path):
    p = tmp_path / "hb.json"
    heartbeat.beat("engine", path=p)
    # Backdate the beat well past the threshold.
    import json
    data = json.loads(p.read_text()); data["ts"] = time.time() - 9999
    p.write_text(json.dumps(data))
    st = heartbeat.status(max_age_seconds=60, path=p)
    assert st["ok"] is False and st["stale"] is True


def test_status_stale_when_never_beat(tmp_path):
    st = heartbeat.status(max_age_seconds=60, path=tmp_path / "none.json")
    assert st["ok"] is False and st["stale"] is True and st["age_seconds"] is None


def test_atomic_write_leaves_no_tmp(tmp_path):
    p = tmp_path / "hb.json"
    heartbeat.beat("engine", path=p)
    assert p.exists()
    assert not p.with_suffix(".tmp").exists()


# ---------------------------------------------------------------------------
# supervisor pure helpers (no process launching)
# ---------------------------------------------------------------------------

def test_supervisor_backoff_grows_with_restarts():
    from src import supervisor
    c = supervisor.Child(name="engine", argv=[])
    base = supervisor._backoff_seconds(c)
    c.restart_times = [time.time()] * 10   # many recent restarts
    assert supervisor._backoff_seconds(c) >= base
    assert supervisor._backoff_seconds(c) == supervisor.RESTART_BACKOFF[-1]


def test_supervisor_child_alive_false_when_no_proc():
    from src import supervisor
    assert supervisor.Child(name="x", argv=[]).alive() is False
