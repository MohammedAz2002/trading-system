"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import signal_log


@pytest.fixture
def isolated_signal_db(tmp_path, monkeypatch):
    """
    Redirect signal_log's SQLite store to a throwaway temp file so tests never
    touch the real project-root signals.db.

    signal_log.DB_PATH and _schema_ready are module-level globals looked up by
    name inside _connect() at call time, so monkeypatching them here is enough —
    no changes needed in signal_log.py itself.
    """
    test_db = tmp_path / "test_signals.db"
    monkeypatch.setattr(signal_log, "DB_PATH", test_db)
    monkeypatch.setattr(signal_log, "_schema_ready", False)
    yield test_db
