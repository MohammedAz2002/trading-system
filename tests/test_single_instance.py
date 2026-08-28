"""
Unit tests for src/utils/single_instance.py's startup lock.

Added 2026-07-23 alongside the fix for a real bug: overlapping manual
restarts let two copies of main_signals.py run concurrently, each with its
own in-memory cooldown state, double-logging the same real-world signal to
signals.db. acquire_or_exit() refuses to start a second copy while a live
one already holds the lock.
Run:  python -m pytest tests/ -v
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import single_instance as si


@pytest.fixture
def tmp_lock_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "_LOCK_DIR", tmp_path)
    return tmp_path


class TestAcquireOrExit:
    def test_first_instance_acquires_lock_and_writes_own_pid(self, tmp_lock_dir):
        si.acquire_or_exit("test_proc")
        lock_path = tmp_lock_dir / "test_proc.lock"
        assert lock_path.exists()
        assert int(lock_path.read_text().strip()) == os.getpid()

    def test_second_instance_exits_when_first_is_alive(self, tmp_lock_dir, monkeypatch):
        (tmp_lock_dir / "test_proc.lock").write_text("99999")
        monkeypatch.setattr(si, "_pid_alive", lambda pid, name: True)
        with pytest.raises(SystemExit):
            si.acquire_or_exit("test_proc")

    def test_stale_lock_from_dead_process_is_reclaimed(self, tmp_lock_dir, monkeypatch):
        (tmp_lock_dir / "test_proc.lock").write_text("99999")
        monkeypatch.setattr(si, "_pid_alive", lambda pid, name: False)
        si.acquire_or_exit("test_proc")  # should not raise
        lock_path = tmp_lock_dir / "test_proc.lock"
        assert int(lock_path.read_text().strip()) == os.getpid()

    def test_pid_reused_by_unrelated_process_is_not_treated_as_alive(self, tmp_lock_dir):
        """2026-07-27 regression: Windows can recycle a just-freed PID for an
        unrelated process before a stale lock gets cleaned up. A bare PID
        match used to falsely report "alive" and block a legitimate restart —
        the command line at that PID must actually mention this lock's name."""
        # This test's own process is genuinely alive, but its command line
        # has nothing to do with "totally_unrelated_name".
        assert si._pid_alive(os.getpid(), "totally_unrelated_name") is False

    def test_corrupt_lock_file_is_reclaimed(self, tmp_lock_dir):
        (tmp_lock_dir / "test_proc.lock").write_text("not-a-pid")
        si.acquire_or_exit("test_proc")  # should not raise
        lock_path = tmp_lock_dir / "test_proc.lock"
        assert int(lock_path.read_text().strip()) == os.getpid()

    def test_lock_holding_own_pid_does_not_self_block(self, tmp_lock_dir):
        """Re-entering acquire_or_exit within the same process (e.g. a
        reload) must not treat its own existing lock as a competing
        instance."""
        (tmp_lock_dir / "test_proc.lock").write_text(str(os.getpid()))
        si.acquire_or_exit("test_proc")  # should not raise
