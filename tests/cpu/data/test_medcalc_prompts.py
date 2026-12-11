#!/usr/bin/env python
"""A test note is told from a training note by its first 200 characters with whitespace collapsed, and a test row
becomes an eval item carrying the shared prompts and its answer limits."""

import pytest

from scripts.before_training.medcalc import medcalc_prompts
from scripts.before_training.medcalc.medcalc_prompts import SYSTEM, USER, note_key

ROW = {
    "Row Number": "7",
    "Category": "risk",
    "Calculator Name": "Big Score",
    "Output Type": "integer",
    "Patient Note": "A  61-year-old\nwoman presents.",
    "Question": "What is the score?",
    "Ground Truth Answer": "3",
    "Lower Limit": "3",
    "Upper Limit": "3",
}


def test_note_key_ignores_whitespace_and_stops_at_200_characters():
    assert note_key(ROW) == "A 61-year-old woman presents."
    long_note = {**ROW, "Patient Note": "word " * 100}
    assert len(note_key(long_note)) == 200


def test_two_notes_that_differ_only_after_200_characters_share_a_key():
    base = "x" * 200
    assert note_key({**ROW, "Patient Note": base + " one"}) == note_key({**ROW, "Patient Note": base + " two"})


def test_an_eval_item_carries_the_shared_prompts_and_the_answer_limits():
    item = medcalc_prompts.test_item(ROW)
    assert item["id"] == "medcalc-7"
    assert item["system"] == SYSTEM
    assert item["user"] == USER.format(note=ROW["Patient Note"], question=ROW["Question"])
    assert item["gold"] == {"type": "integer", "answer": "3", "lower": "3", "upper": "3"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
