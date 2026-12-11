#!/usr/bin/env python
"""A training note is contaminated when a tenth of its 13-word sequences occur in a test note, whatever its opening
words, punctuation or spacing; the row builder drops such a note and the report names it, with the notes the 200-character
prefix alone would have kept."""

import csv
import json

import pytest

from scripts.before_training.medcalc.build_answer_rows import build_rows
from scripts.before_training.medcalc.check_note_overlap import main, summarize
from scripts.before_training.medcalc.check_note_overlap import overlaps as overlap_records
from scripts.before_training.medcalc.note_overlap import (
    GRAM_WORDS,
    THRESHOLD,
    grams,
    index_test_notes,
    overlap_share,
)

CASE = " ".join(f"word{i}" for i in range(60))


def _row(number, note, category="risk"):
    return {
        "Row Number": str(number),
        "Calculator Name": "SIRS",
        "Category": category,
        "Patient Note": note,
        "Question": "What is the score?",
        "Ground Truth Explanation": "Sum.",
        "Ground Truth Answer": "2",
        "Output Type": "integer",
        "Lower Limit": "2",
        "Upper Limit": "2",
    }


def _words(messages, tools):
    return sum(
        len(str(message.get(key, "")).split()) for message in messages for key in ("content", "reasoning_content")
    )


def test_sequences_ignore_case_punctuation_and_spacing_and_a_short_note_has_none():
    spaced = "A, B! c.\n" + " ".join(f"w{i}" for i in range(GRAM_WORDS))
    assert grams(spaced) == grams(spaced.upper().replace(" ", "  "))
    assert grams("only a few words") == set()


def test_a_copy_with_a_changed_opening_still_shares_almost_every_sequence():
    index = index_test_notes([_row(1, CASE)])
    edited = CASE.replace("word0", "changed", 1)
    assert overlap_share(_row(2, CASE), index) == 1.0
    assert THRESHOLD <= overlap_share(_row(3, edited), index) < 1.0
    assert overlap_share(_row(4, " ".join(f"other{i}" for i in range(60))), index) == 0.0


def test_the_builder_drops_a_note_the_prefix_key_misses_and_counts_it_apart():
    edited = CASE.replace("word0", "changed", 1)
    rows, dropped = build_rows([_row(10, edited), _row(11, "short note")], [_row(1, CASE)], _words, max_length=1000)
    assert [row["id"] for row in rows] == ["medcalc-train-11"]
    assert dropped == {"note shares 13-word sequences with a test note": 1}


def test_the_report_names_what_the_prefix_missed(tmp_path):
    edited = CASE.replace("word0", "changed", 1)
    records = overlap_records(
        [_row(10, edited), _row(11, CASE), _row(12, "short note"), _row(13, CASE, "lab")], [_row(1, CASE)]
    )
    summary = summarize(records)
    assert [r["row"] for r in records] == ["10", "11", "12"]
    assert summary["flagged"] == 2
    assert summary["flagged_not_by_prefix"] == ["10"]
    assert summary["flagged_by_prefix_too"] == 1
    assert summary["flagged_rows"][0]["test_rows"] == ["1"]


def test_the_report_cli_writes_the_summary(tmp_path):
    columns = list(_row(1, CASE))
    for name, rows in (("train.csv", [_row(10, CASE)]), ("test.csv", [_row(1, CASE)])):
        with (tmp_path / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    out = tmp_path / "report.json"
    assert main(["--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv"), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["flagged"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
