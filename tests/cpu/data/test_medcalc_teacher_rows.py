#!/usr/bin/env python
"""Teacher rows: a note becomes up to ``per_note`` rows from the teacher's replies that ended their turn, have no
thinking, are right, do not correct themselves and fit the row length, shortest first; a note with no such reply, a skipped
calculator and every replay row pass through unchanged, and the manifest counts the rows and the words training follows."""

import pytest

from scripts.before_training.medcalc.build_teacher_rows import build_teacher_rows, resolve_teacher_verdict

GOLD = {"type": "integer", "answer": "4", "lower": "4", "upper": "4"}
RIGHT = 'Score is 4.\n{"answer": "4"}'


def _row(number: int, calculator: str = "HEART") -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "content": 'dataset explanation words here\n{"answer": "4"}'},
        ],
    }


def _replay_row(row_id: str) -> dict:
    """A replay row as the submitted set holds it: no ``calculator`` key."""
    return {
        "id": row_id,
        "source": "hermes_tools",
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "tools": [],
    }


def _sample(number: int, sample: int, text: str = RIGHT, tokens: int = 50, **overrides) -> dict:
    record = {
        "id": f"medcalc-train-{number}",
        "sample": sample,
        "thinking": "",
        "text": text,
        "tokens": tokens,
        "finished": True,
    }
    return {**record, **overrides}


def _words(messages, tools) -> int:
    return sum(len(str(message.get("content", "")).split()) for message in messages)


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        (RIGHT, "kept"),
        ('Actually, correction: it is 4.\n{"answer": "4"}', "self-correcting"),
        ('Wait, let me recompute. 4.\n{"answer": "4"}', "self-correcting"),
        ('Total 5.\n{"answer": "5"}', "wrong"),
    ],
)
def test_a_reply_that_corrects_itself_is_not_a_training_row(text, verdict):
    assert resolve_teacher_verdict(_sample(1, 1, text=text), GOLD) == verdict


@pytest.mark.parametrize(
    "text",
    [
        "Since the answer is provided, the score is 4.",
        "Using the given answer of 4.",
        "According to the reference, the total is 4.",
        "The reference explanation lists 4 points.",
        "Reference: 4 points in total.",
        "I was given the answer and checked it.",
    ],
)
def test_a_reply_that_mentions_the_reference_it_was_given_is_not_a_training_row(text):
    reply = _sample(1, 1, text=f'{text}\n{{"answer": "4"}}')
    assert resolve_teacher_verdict(reply, GOLD) == "mentions the reference"


@pytest.mark.parametrize(
    "text",
    [
        "Troponin is within the normal reference range.",
        "The upper reference limit is 0.04 ng/mL.",
        "Some references use a cut-off of 3.\nReference values differ by assay.",
        "The patient was given aspirin and the score is 4.",
    ],
)
def test_the_clinical_senses_of_reference_and_a_drug_given_stay_rows(text):
    assert resolve_teacher_verdict(_sample(1, 1, text=f'{text}\n{{"answer": "4"}}'), GOLD) == "kept"


def test_a_note_becomes_up_to_per_note_rows_shortest_first_and_the_rest_pass_through():
    rows = [_row(1), _row(2, "SIRS"), _row(3), _replay_row("replay-9")]
    gold = {row["id"]: GOLD for row in rows}
    samples = [
        _sample(1, 1, tokens=90),
        _sample(1, 2, text='Short.\n{"answer": "4"}', tokens=20),
        _sample(2, 1, tokens=10),
        _sample(3, 1, text='Actually 4.\n{"answer": "4"}'),
        _sample(3, 2, finished=False),
    ]
    built, manifest = build_teacher_rows(rows, gold, samples, {"SIRS"}, _words, 100, per_note=2)
    assert [row["id"] for row in built] == [
        "medcalc-train-1-teacher2",
        "medcalc-train-1-teacher1",
        "medcalc-train-2",
        "medcalc-train-3",
        "replay-9",
    ]
    assert built[0]["messages"][2] == {"role": "assistant", "content": 'Short.\n{"answer": "4"}'}
    assert built[0]["messages"][:2] == rows[0]["messages"][:2]
    assert built[2:] == rows[1:]
    assert manifest["teacher_rows"] == 2
    assert manifest["teacher_rows_by_calculator"] == {"HEART": 2, "SIRS": 0}
    assert manifest["notes_with_two_teacher_rows"] == 1
    assert manifest["kept_by_calculator"] == {"HEART": 1, "SIRS": 1}
    assert manifest["verdicts"] == {"kept": 2, "self-correcting": 1, "unfinished": 1}
    assert manifest["rows"] == 5
    assert manifest["rows_by_calculator"] == {"HEART": 3, "SIRS": 1}
    assert manifest["replay_rows"] == 1


def test_per_note_one_keeps_only_the_shortest_reply():
    built, manifest = build_teacher_rows(
        [_row(1)],
        {"medcalc-train-1": GOLD},
        [_sample(1, 1, tokens=90), _sample(1, 2, tokens=20)],
        set(),
        _words,
        100,
        per_note=1,
    )
    assert [row["id"] for row in built] == ["medcalc-train-1-teacher2"]
    assert manifest["notes_with_two_teacher_rows"] == 0


def test_a_row_over_the_length_falls_back_to_the_next_reply_or_the_dataset_explanation():
    long_reply = "word " * 80 + '{"answer": "4"}'
    built, manifest = build_teacher_rows(
        [_row(1), _row(2)],
        {"medcalc-train-1": GOLD, "medcalc-train-2": GOLD},
        [_sample(1, 1, text=long_reply), _sample(1, 2), _sample(2, 1, text=long_reply)],
        set(),
        _words,
        40,
        per_note=2,
    )
    assert [row["id"] for row in built] == ["medcalc-train-1-teacher2", "medcalc-train-2"]
    assert manifest["verdicts"] == {"kept": 1, "row over 40 tokens": 2}
    assert (manifest["medcalc_words_before"], manifest["medcalc_words_after"]) == (18, 17)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
