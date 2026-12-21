"""
Supervisor — the "keep everything running and tell me if it doesn't" worker.

It is the single entry point meant to run 24/7 on an always-on host (see
DEPLOY.md). It launches the signal engine and the dashboard/agents server as
child processes and then babysits them:

  * if a child exits (crash), it restarts it — with exponential backoff so a
    hard-crashing child doesn't spin the CPU — and sends a Telegram alert;
  * if the ENGINE is up but its heartbeat (src/utils/heartbeat.py) goes stale
    (a hung Yahoo/Gemini call, a wedged loop — "running but not working"), it
    kills and restarts it;
  * it sends a Telegram "supervisor online" on start, a periodic "all healthy"
    summary, a loud alert if a child is crash-looping, and a clean "stopping"
    on shutdown.

It does NOT take a single-instance lock itself (it is the parent); each child
still does, so you must run EITHER the supervisor OR the individual processes,
never both at once (the children would refuse to start against a held lock).

Run:
    python -m src.supervisor
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

from src.utils import heartbeat
from src.utils import paths
from src.utils import telegram_notifier as tg
from src.utils.logger import get_logger, setup_logging

logger = get_logger("supervisor")

# Child processes to keep alive: name -> module to run with this interpreter.
_CHILDREN = {
    "engine": [sys.executable, "-u", "-m", "src.main_signals"],
    "dashboard": [sys.executable, "-u", "-m", "src.dashboard_server"],
    "concierge": [sys.executable, "-u", "-m", "src.concierge_bot"],
}

CHECK_INTERVAL = 20            # seconds between health checks
STATUS_EVERY = 24 * 3600       # seconds between "all healthy" Telegram summaries (once/day)
HANG_THRESHOLD = 40 * 60       # engine heartbeat older than this = stuck
HANG_GRACE = 30 * 60           # don't judge a child hung until this long after (re)start
RESTART_BACKOFF = [5, 15, 30, 60, 120, 300]   # seconds, indexed by recent restart count
CRASH_LOOP_WINDOW = 600        # if a child restarts > N times within this window…
CRASH_LOOP_COUNT = 5           # …send a loud "crash-looping" alert


@dataclass
class Child:
    name: str
    argv: list
    proc: subprocess.Popen | None = None
    started_at: float = 0.0
    restarts: int = 0
    restart_times: list = field(default_factory=list)   # recent restart timestamps
    crash_loop_alerted: bool = False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


_shutdown = False


def _start(child: Child) -> None:
    child.proc = subprocess.Popen(child.argv)
    child.started_at = time.time()
    logger.info(f"Started {child.name} (pid {child.proc.pid}): {' '.join(child.argv[-2:])}")


def _stop(child: Child, timeout: float = 15.0) -> None:
    if child.proc is None or child.proc.poll() is not None:
        return
    logger.info(f"Stopping {child.name} (pid {child.proc.pid})…")
    child.proc.terminate()
    try:
        child.proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        logger.warning(f"{child.name} did not stop in {timeout}s — killing")
        child.proc.kill()


def _note_restart(child: Child) -> None:
    now = time.time()
    child.restarts += 1
    child.restart_times.append(now)
    child.restart_times = [t for t in child.restart_times if now - t < CRASH_LOOP_WINDOW]


def _backoff_seconds(child: Child) -> float:
    recent = len(child.restart_times)
    return RESTART_BACKOFF[min(recent, len(RESTART_BACKOFF) - 1)]


def _restart(child: Child, reason: str) -> None:
    _stop(child)
    _note_restart(child)
    recent = len(child.restart_times)
    tg.send(f"🔄 <b>Supervisor</b>: restarting <b>{child.name}</b> — {reason} "
            f"(restart #{child.restarts}).")
    logger.warning(f"Restarting {child.name}: {reason} (recent={recent})")

    if recent >= CRASH_LOOP_COUNT and not child.crash_loop_alerted:
        child.crash_loop_alerted = True
        tg.send(f"🚨 <b>Supervisor</b>: <b>{child.name}</b> is CRASH-LOOPING "
                f"({recent} restarts in {CRASH_LOOP_WINDOW // 60} min). Backing off; "
                f"please check the host — something is wrong.")
    if recent < CRASH_LOOP_COUNT:
        child.crash_loop_alerted = False

    delay = _backoff_seconds(child)
    if delay:
        logger.info(f"Backoff {delay}s before restarting {child.name}")
        time.sleep(delay)
    _start(child)


def _check(child: Child) -> None:
    # 1. Crashed?
    if not child.alive():
        code = child.proc.returncode if child.proc else "?"
        _restart(child, f"process exited (code {code})")
        return
    # 2. Engine up but not working (stale heartbeat)?
    if child.name == "engine" and time.time() - child.started_at > HANG_GRACE:
        age = heartbeat.age_seconds()
        if age is None or age > HANG_THRESHOLD:
            _restart(child, f"heartbeat stale ({'never' if age is None else f'{age/60:.0f} min'}) — engine hung")


def _healthy_summary(children: dict) -> str:
    age = heartbeat.age_seconds()
    hb = f"{age/60:.0f} min ago" if age is not None else "none yet"
    parts = [f"{c.name}: {'up' if c.alive() else 'DOWN'}" for c in children.values()]
    return (f"✅ <b>Supervisor</b>: all healthy.\n"
            f"{' · '.join(parts)}\nEngine heartbeat: {hb} · "
            f"total restarts: {sum(c.restarts for c in children.values())}")


def _install_signal_handlers() -> None:
    def handler(signum, _frame):
        global _shutdown
        _shutdown = True
        logger.info(f"Received signal {signum} — shutting down")
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass   # not in main thread / unsupported platform


def main() -> None:
    setup_logging(level="INFO", log_file="logs/supervisor.log")
    _install_signal_handlers()

    # First boot on a fresh (cloud) data volume: seed the DB from the repo copy
    # so the bot starts with real history instead of a dead empty database.
    if paths.ensure_seeded():
        logger.info(f"Seeded signals.db from repo into {paths.DATA_DIR}")

    children = {name: Child(name=name, argv=argv) for name, argv in _CHILDREN.items()}

    persistent = paths.DATA_DIR != paths._PROJECT_ROOT
    if persistent:
        storage = f"💾 Storage: <code>{paths.DATA_DIR}</code> (persistent ✓)"
    else:
        storage = (f"⚠️ Storage: <code>{paths.DATA_DIR}</code> (EPHEMERAL — add a Railway "
                   f"Volume mounted at /data and set DATA_DIR=/data so memory survives restarts)")
    tg.send(f"🟢 <b>Supervisor online</b> — keeping {', '.join(children)} running 24/7.\n"
            f"{storage}\n"
            f"You'll get an alert if anything crashes, hangs, or recovers.")
    logger.info(f"Supervisor starting children: {list(children)}")
    for child in children.values():
        _start(child)

    last_status = time.time()
    try:
        while not _shutdown:
            time.sleep(CHECK_INTERVAL)
            if _shutdown:
                break
            for child in children.values():
                try:
                    _check(child)
                except Exception as exc:
                    logger.error(f"Check failed for {child.name}: {exc}", exc_info=True)
            if time.time() - last_status >= STATUS_EVERY:
                tg.send(_healthy_summary(children))
                logger.info("Sent periodic health summary")
                last_status = time.time()
    finally:
        # A clean shutdown is almost always a routine redeploy/restart (the host
        # sends SIGTERM, then a new copy starts right back up), so this is NOT
        # Telegram-worthy — it was just noise on every deploy. Real problems
        # (a child crashing or hanging) still alert via _restart(). Log only.
        logger.info("Supervisor shutting down children…")
        for child in children.values():
            _stop(child)
        logger.info("Supervisor stopped — children shut down.")


if __name__ == "__main__":
    main()
