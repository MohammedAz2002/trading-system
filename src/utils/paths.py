"""
Single source of truth for where the bot keeps its persistent data.

Everything that must survive a restart — the signals database and the agents'
JSON state — lives under DATA_DIR. Locally that defaults to the project root
(so nothing changes and the existing signals.db keeps working). In the cloud,
set the DATA_DIR env var to a mounted persistent volume (e.g. /data on
Railway) so a redeploy or restart doesn't wipe the database and its learning.
"""

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent.parent


def _resolve_data_dir() -> Path:
    env = (os.getenv("DATA_DIR") or "").strip()
    if not env:
        return _PROJECT_ROOT
    base = Path(env)
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Unwritable/misconfigured path — fall back to the project root rather
        # than crash the whole bot on startup.
        return _PROJECT_ROOT
    return base


DATA_DIR = _resolve_data_dir()


def data_path(name: str) -> Path:
    """Absolute path to a persistent data file, under DATA_DIR."""
    return DATA_DIR / name


_SEED_DB = _PROJECT_ROOT / "seed" / "signals.db"


def ensure_seeded() -> bool:
    """One-time: if the live signals.db under DATA_DIR doesn't exist yet but a
    seed copy ships in the repo, copy the seed in. Lets a fresh cloud volume
    start with the existing trade history (so the proven-edge gate has data and
    the bot sends from day one) instead of a dead empty database.

    Never overwrites an existing database. Returns True if it seeded.
    """
    import shutil

    live = data_path("signals.db")
    if live.exists() or not _SEED_DB.exists():
        return False
    try:
        live.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_SEED_DB, live)
        return True
    except OSError:
        return False
