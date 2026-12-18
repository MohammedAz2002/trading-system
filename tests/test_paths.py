"""Tests for the DATA_DIR resolver (src/utils/paths.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths


def test_default_is_project_root(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert paths._resolve_data_dir() == paths._PROJECT_ROOT


def test_env_override_is_used_and_created(monkeypatch, tmp_path):
    d = tmp_path / "persisted"
    monkeypatch.setenv("DATA_DIR", str(d))
    resolved = paths._resolve_data_dir()
    assert resolved == d
    assert d.is_dir()   # created if missing


def test_blank_env_falls_back_to_root(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "   ")
    assert paths._resolve_data_dir() == paths._PROJECT_ROOT


def test_data_path_joins_under_data_dir():
    assert paths.data_path("signals.db") == paths.DATA_DIR / "signals.db"


def test_ensure_seeded_copies_into_empty_dir(monkeypatch, tmp_path):
    # Point DATA_DIR at an empty dir and a fake seed file at another.
    data_dir = tmp_path / "vol"
    data_dir.mkdir()
    seed = tmp_path / "seed" / "signals.db"
    seed.parent.mkdir()
    seed.write_bytes(b"SEEDDB")
    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "_SEED_DB", seed)
    assert paths.ensure_seeded() is True
    assert (data_dir / "signals.db").read_bytes() == b"SEEDDB"


def test_ensure_seeded_never_overwrites(monkeypatch, tmp_path):
    data_dir = tmp_path / "vol"
    data_dir.mkdir()
    (data_dir / "signals.db").write_bytes(b"LIVE")
    seed = tmp_path / "seed" / "signals.db"
    seed.parent.mkdir()
    seed.write_bytes(b"SEEDDB")
    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "_SEED_DB", seed)
    assert paths.ensure_seeded() is False
    assert (data_dir / "signals.db").read_bytes() == b"LIVE"   # untouched


def test_ensure_seeded_noop_without_seed(monkeypatch, tmp_path):
    data_dir = tmp_path / "vol"; data_dir.mkdir()
    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "_SEED_DB", tmp_path / "nope.db")
    assert paths.ensure_seeded() is False
