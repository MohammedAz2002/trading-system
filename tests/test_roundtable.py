"""Tests for the Roundtable (agents talking to each other) — no network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import analytics, desk, roundtable


def _snap(trades):
    s = analytics.full_snapshot(trades, min_pair_n=1)
    s["generated_at"] = "x"; s["source"] = "live"
    return s


class _FakeResp:
    def __init__(self, text): self.text = text


class _FakeModels:
    def __init__(self): self.calls = 0
    def generate_content(self, model, contents):
        self.calls += 1
        return _FakeResp(f"point number {self.calls}")


class _FakeClient:
    def __init__(self): self.models = _FakeModels()


class _FakeNA:
    _model_name = "fake"
    def __init__(self): self._client = _FakeClient()
    def _init_model(self): pass


def _data():
    return desk.gather(rows=[], snap=_snap([]), recs={}, digest={})


def test_discuss_builds_transcript_and_conclusion():
    result = roundtable.discuss("test topic", data=_data(), news_analyzer=_FakeNA())
    # 4 specialists speak, lead concludes
    assert len(result["transcript"]) == 4
    assert result["conclusion"] and result["conclusion"] != "(no conclusion)"
    names = [t["name"] for t in result["transcript"]]
    assert names == ["Maya", "Sam", "Quinn", "Nova"]


def test_discuss_respects_custom_order():
    result = roundtable.discuss("t", data=_data(), order=["risk", "lead"], news_analyzer=_FakeNA())
    assert [t["name"] for t in result["transcript"]] == ["Sam"]
    assert result["conclusion"]


def test_render_has_names_and_conclusion():
    result = {"topic": "End of day", "transcript": [
        {"name": "Maya", "text": "we were flat"},
        {"name": "Sam", "text": "no open risk"}],
        "conclusion": "hold steady"}
    msg = roundtable.render_telegram(result)
    assert "Desk Huddle" in msg and "Maya" in msg and "Sam" in msg
    assert "hold steady" in msg and "conclusion" in msg.lower()


def test_fallback_result_is_grounded():
    fb = roundtable._fallback_result("t", _data())
    assert "all-time" in fb["conclusion"].lower()
    assert fb["transcript"]


def test_discuss_fails_open_when_model_raises():
    class _Boom(_FakeNA):
        def _init_model(self): raise RuntimeError("no brain")
    result = roundtable.discuss("t", data=_data(), news_analyzer=_Boom())
    # every turn fails -> no lines -> fallback result
    assert result["conclusion"]
