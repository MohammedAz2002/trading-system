"""
Unit tests for src/models/news_analyzer.py's _select_top_items().

Added 2026-07-28: the morning digest was routinely coming back with ~20 items
despite the prompt already saying "prefer 3 verified items over 8" — that's
guidance, not a guarantee, and Gemini doesn't reliably self-limit. The user
wants a short, genuinely-important-only briefing (3-5 items), enforced in
code rather than just requested in the prompt.
Run:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.news_analyzer import DigestItem, MAX_DIGEST_ITEMS, MIN_DIGEST_CONFIDENCE, _select_top_items


def _item(confidence: int, headline: str = "x") -> DigestItem:
    return DigestItem(category="market", headline=headline, when="today",
                       summary="", confidence=confidence)


class TestSelectTopItems:
    def test_caps_at_max_items(self):
        items = [_item(10) for _ in range(20)]
        result = _select_top_items(items)
        assert len(result) == MAX_DIGEST_ITEMS

    def test_keeps_highest_confidence_first(self):
        items = [_item(3), _item(9), _item(6), _item(10), _item(7)]
        result = _select_top_items(items)
        assert [it.confidence for it in result] == sorted(
            (it.confidence for it in items if it.confidence >= MIN_DIGEST_CONFIDENCE),
            reverse=True,
        )

    def test_drops_low_confidence_items_entirely_not_padding(self):
        items = [_item(9), _item(2), _item(1)]
        result = _select_top_items(items)
        assert len(result) == 1
        assert result[0].confidence == 9

    def test_empty_input_stays_empty(self):
        assert _select_top_items([]) == []

    def test_quiet_day_with_few_items_returns_all_of_them(self):
        items = [_item(8), _item(7)]
        result = _select_top_items(items)
        assert len(result) == 2
