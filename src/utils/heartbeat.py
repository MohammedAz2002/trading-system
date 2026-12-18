"""
Liveness heartbeat — the signal engine stamps a timestamp every cycle, and the
supervisor / health endpoint read it to tell "alive and working" apart from
"process is up but stuck" (a hung Yahoo/Gemini call, a wedged loop).

A plain JSON file is deliberate: it survives a process restart, needs no extra
service, and both the in-process dashboard and a separate supervisor process can
read it without any shared memory or IPC.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("heartbeat")

HEARTBEAT_FILE = data_path("heartbeat.json")


def beat(component: str = "main_signals", extra: Optional[dict] = None,
         path: Path = HEARTBEAT_FILE) -> None:
    """Record 'I am alive and just finished a unit of work' for `component`.
    Writes atomically (temp + replace) so a reader never sees a half-written
    file. Never raises — a heartbeat failure must not take down the engine."""
    data = {
        "component": component,
        "ts": time.time(),
        "iso": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        data.update(extra)
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:
        logger.warning(f"Could not write heartbeat: {exc}")


def read(path: Path = HEARTBEAT_FILE) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read heartbeat: {exc}")
    return {}


def age_seconds(path: Path = HEARTBEAT_FILE) -> Optional[float]:
    """Seconds since the last beat, or None if there has never been one."""
    hb = read(path)
    ts = hb.get("ts")
    return (time.time() - ts) if ts else None


def status(max_age_seconds: float, path: Path = HEARTBEAT_FILE) -> dict:
    """Health verdict: {ok, age_seconds, stale, last_iso, component}. `ok` is
    False when there is no heartbeat yet or the last one is older than
    max_age_seconds (engine stuck or dead)."""
    hb = read(path)
    age = age_seconds(path)
    stale = age is None or age > max_age_seconds
    return {
        "ok": not stale,
        "stale": stale,
        "age_seconds": round(age, 1) if age is not None else None,
        "max_age_seconds": max_age_seconds,
        "last_iso": hb.get("iso"),
        "component": hb.get("component"),
    }
