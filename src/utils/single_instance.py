"""
Prevents two copies of the same long-running process (main_signals.py,
dashboard_server.py) from running at once.

Added 2026-07-23: confirmed from real signal_log.db data that overlapping
manual restarts (mine and the user's, in the same terminal-owning parent
shells, within minutes of each other) let two independent bot processes run
concurrently — each with its own in-memory cooldown state, so both
independently fired the same real-world setup and double-logged it as two
separate rows (e.g. SOL/XRP/XAUUSD/GOOGL each appearing twice, 2-3 minutes
apart, with identical methods and near-identical outcomes). That's not a
cooldown-logic bug — signal_log.py has no cross-process lock, so two
processes' cooldown dicts simply don't know about each other. A hard
single-instance guard at startup is the correct fix: refuse to start a
second copy rather than trying to coordinate two running copies after the
fact.

Updated 2026-07-27: the original liveness check only asked "does ANY process
hold this PID," via OpenProcess. Windows recycles low PID numbers quickly —
confirmed live: killing 4 processes and relaunching within a few seconds let
an unrelated freshly-spawned process land on a PID a stale lock file still
referenced, so the check reported "alive" for a process that wasn't actually
dashboard_server/main_signals at all, falsely refusing a legitimate restart.
Fixed by also checking the command line at that PID actually contains this
lock's name (e.g. "src.main_signals") — a bare PID match is no longer enough.
"""

import os
import subprocess
import sys
from pathlib import Path

_LOCK_DIR = Path(__file__).parent.parent.parent / "locks"


def _pid_alive(pid: int, name: str) -> bool:
    """True only if PID is alive AND that process's command line still
    mentions `name` — guards against Windows reusing a just-freed PID for an
    unrelated process before we get around to checking it."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"(Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\" "
             f"-ErrorAction SilentlyContinue).CommandLine"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        # Can't verify — treat as not-alive (same reasoning as before: worst
        # case we allow a fresh start a moment early, never a false lockout).
        return False
    return name in (result.stdout or "")


def acquire_or_exit(name: str) -> None:
    """Call once, at the very top of a long-running entry point's __main__.

    If another live process already holds this name's lock, prints an error
    and exits immediately — refusing to run a second copy. A stale lock (the
    PID in it is no longer alive, or was reused by an unrelated process, e.g.
    after a crash) is silently reclaimed, so a crashed process never
    permanently locks out a real restart.
    """
    _LOCK_DIR.mkdir(exist_ok=True)
    lock_path = _LOCK_DIR / f"{name}.lock"

    if lock_path.exists():
        try:
            existing_pid = int(lock_path.read_text().strip())
        except (ValueError, OSError):
            existing_pid = None
        if existing_pid is not None and existing_pid != os.getpid() and _pid_alive(existing_pid, name):
            print(
                f"Another {name} instance is already running (PID {existing_pid}) — "
                f"refusing to start a second copy. Stop it first if you want to restart.",
                file=sys.stderr,
            )
            sys.exit(1)

    lock_path.write_text(str(os.getpid()))
