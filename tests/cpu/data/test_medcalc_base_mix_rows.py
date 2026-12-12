#!/usr/bin/env python
"""Base-mix rows: a note of a chosen calculator becomes a row from its lowest-numbered reply that has no thinking,
ended its turn, is right against the gold limits and fits the row length; other calculators add nothing, and a
calculator never gets more rows than the explanation rows hold for it."""

import json

import pytest

from scripts.before_training.medcalc.build_base_mix_rows import ID_SUFFIX, build_base_rows, resolve_verdict

GOLD = {"type": "integer", "answer": "4", "lower": "4", "upper": "4"}


def _row(number: int, calculator: str = "HEART") -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "category": "risk",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "content": 'explanation\n{"answer": "4"}'},
        ],
    }


def _sample(number: int, sample: int = 1, answer: str = "4", **overrides) -> dict:
    record = {
        "id": f"medcalc-train-{number}",
        "sample": str(sample),
        "thinking": "",
        "text": json.dumps({"answer": answer}),
        "tokens": 50,
        "finished": True,
    }
    return {**record, **overrides}


def _words(messages, tools) -> int:
    return sum(len(str(message.get("content", "")).split()) for message in messages)


@pytest.mark.parametrize(
    ("overrides", "verdict"),
    [
        ({}, "kept"),
        ({"finished": False}, "unfinished"),
        ({"thinking": "score 4"}, "has thinking"),
        ({"text": json.dumps({"answer": "5"})}, "wrong"),
        ({"text": "about four"}, "no_answer"),
    ],
)
def test_only_a_finished_right_reply_without_thinking_is_kept(overrides, verdict):
    assert resolve_verdict(_sample(1, **overrides), GOLD) == verdict


def test_a_note_keeps_its_lowest_numbered_kept_reply_as_the_assistant_content():
    rows = [_row(1), _row(2)]
    gold = {row["id"]: GOLD for row in rows}
    samples = [
        _sample(1, sample=3),
        _sample(1, sample=2, text='short {"answer": "4"}'),
        _sample(1, sample=1, answer="5"),
        _sample(2, sample=1, finished=False),
    ]
    built, manifest = build_base_rows(rows, gold, samples, ["HEART"], _words, max_length=100)
    assert [row["id"] for row in built] == [f"medcalc-train-1{ID_SUFFIX}"]
    assert built[0]["messages"][:2] == rows[0]["messages"][:2]
    assert built[0]["messages"][2] == {"role": "assistant", "content": 'short {"answer": "4"}'}
    assert manifest["verdicts"] == {"kept": 2, "unfinished": 1, "wrong": 1}
    assert manifest["notes_without_a_kept_reply"] == 1
    assert manifest["rows_by_calculator"] == {"HEART": 1}


def test_other_calculators_add_no_rows_and_no_verdicts():
    rows = [_row(1, "HEART"), _row(2, "SIRS")]
    gold = {row["id"]: GOLD for row in rows}
    built, manifest = build_base_rows(rows, gold, [_sample(1), _sample(2)], ["SIRS"], _words, max_length=100)
    assert [row["id"] for row in built] == [f"medcalc-train-2{ID_SUFFIX}"]
    assert manifest["replies_graded"] == 1
    assert manifest["explanation_rows"] == {"SIRS": 1}


def test_a_row_over_the_length_is_dropped_and_the_next_reply_is_tried():
    rows = [_row(1)]
    samples = [_sample(1, sample=1, text="word " * 60 + '{"answer": "4"}'), _sample(1, sample=2)]
    built, manifest = build_base_rows(rows, {"medcalc-train-1": GOLD}, samples, ["HEART"], _words, max_length=40)
    assert built[0]["messages"][2]["content"] == '{"answer": "4"}'
    assert manifest["verdicts"] == {"kept": 1, "row over 40 tokens": 1}


def test_a_calculator_gets_no_more_rows_than_it_has_explanation_rows():
    rows = [_row(1)]
    gold = {"medcalc-train-1": GOLD}
    built, _ = build_base_rows(rows, gold, [_sample(1, sample=1), _sample(1, sample=2)], ["HEART"], _words, 100)
    assert len(built) == 1


def test_samples_of_notes_outside_the_explanation_rows_are_ignored():
    rows = [_row(1)]
    built, manifest = build_base_rows(rows, {"medcalc-train-1": GOLD}, [_sample(9)], ["HEART"], _words, 100)
    assert built == [] and manifest["replies_graded"] == 0 and manifest["notes_without_a_reply"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
