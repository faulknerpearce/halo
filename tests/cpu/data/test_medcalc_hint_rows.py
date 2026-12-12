#!/usr/bin/env python
"""Hint rows: a note that kept its dataset explanation becomes up to ``per_note`` rows from replies written with the gold
answer in the prompt, when they pass the teacher gate, open in the teacher's style and fit their calculator's word range;
a calculator whose replies mostly fail the gate keeps its dataset rows."""

import pytest

from scripts.before_training.medcalc.build_teacher_rows import (
    FLASH_OPENING,
    HintRule,
    add_hint_rows,
    add_restored_hint_rows,
    count_words,
    grade_hint_replies,
    hint_length_ranges,
    load_hint_rules,
    main,
    resolve_hint_verdict,
    restore_dataset_rows,
)
from scripts.before_training.medcalc.reply_style import classify_opening
from scripts.before_training.medcalc.sample_teacher_api import GOLD_HINT

GOLD = {"type": "integer", "answer": "4", "lower": "4", "upper": "4"}
OPENING = "Let's go through the criteria step by step."


def _reply(words: int, opening: str = OPENING, answer: str = "4") -> str:
    return f'{opening} {"word " * words}\n{{"answer": "{answer}"}}'


def _teacher_row(number: int, calculator: str, words: int) -> dict:
    return {
        "id": f"medcalc-train-{number}-teacher1",
        "calculator": calculator,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "content": "word " * words},
        ],
    }


def _dataset_row(number: int, calculator: str) -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "content": 'dataset explanation\n{"answer": "4"}'},
        ],
    }


def _replay_row() -> dict:
    """A replay row as the submitted set holds it: no ``calculator`` key."""
    return {
        "id": "replay-1",
        "source": "hermes_tools",
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "tools": [],
    }


def _hint(number: int, sample: int, text: str, tokens: int = 50, **overrides) -> dict:
    record = {
        "id": f"medcalc-train-{number}",
        "sample": sample,
        "thinking": "",
        "text": text,
        "tokens": tokens,
        "finished": True,
        "gold_hint": True,
    }
    return {**record, **overrides}


def _count(messages, tools) -> int:
    return sum(len(str(message.get("content", "")).split()) for message in messages)


def _base_rows() -> list[dict]:
    """HEART teacher rows of 10 to 100 words (range 15 to 100 at the quantiles), one SIRS teacher row, a replay row."""
    heart = [_teacher_row(100 + i, "HEART", 10 * (i + 1)) for i in range(10)]
    return [*heart, _teacher_row(200, "SIRS", 40), _replay_row()]


def test_the_range_is_per_calculator_and_a_calculator_without_teacher_rows_has_the_global_range():
    ranges, default = hint_length_ranges(_base_rows())
    assert set(ranges) == {"HEART", "SIRS"}
    assert ranges["SIRS"] == (40, 40)
    assert ranges["HEART"] == (10, 100)
    assert default == (10, 100)


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        (_reply(30), "kept"),
        (_reply(30, opening="The patient has"), "opening"),
        (_reply(30, opening="To calculate the score,"), "opening"),
        (_reply(5), "length"),
        (_reply(500), "length"),
        (_reply(30, answer="5"), "wrong"),
        (_reply(30, opening="Let's go, wait, let me recompute."), "self-correcting"),
        (_reply(30, opening="Let's go. Using the given answer of 4,"), "mentions the reference"),
    ],
)
def test_the_hint_gate_names_the_rule_a_reply_fails(text, verdict):
    assert resolve_hint_verdict(_hint(1, 1, text), GOLD, 20, 200) == verdict


def test_the_gate_opening_is_the_one_the_hint_text_asks_for():
    assert FLASH_OPENING.match("Let’s go through it")
    assert FLASH_OPENING.match("We need the score")
    assert not FLASH_OPENING.match("The patient")
    asked = GOLD_HINT.split('Open with the line "')[1].split('"')[0].format(calculator="HEART")
    assert FLASH_OPENING.match(asked)
    assert classify_opening(asked) == "flash"


@pytest.mark.parametrize(
    ("text", "style"),
    [
        ("The criteria for the HEART score are listed below:\n1.", "dataset"),
        ("The patient's SOFA score is built from", "dataset"),
        ("To calculate the score, we", "base"),
        ("Let's go through the criteria", "flash"),
        ("We need to assess", "flash"),
    ],
)
def test_the_opening_style_of_a_reply(text, style):
    assert classify_opening(text) == style


def test_a_note_becomes_up_to_per_note_hint_rows_shortest_first_and_other_rows_pass_through():
    rows = [*_base_rows(), _dataset_row(1, "HEART"), _dataset_row(2, "HEART"), _dataset_row(3, "SIRS")]
    gold = {f"medcalc-train-{n}": GOLD for n in (1, 2, 3)}
    samples = [
        _hint(1, 1, _reply(40), tokens=90),
        _hint(1, 2, _reply(20), tokens=30),
        _hint(1, 3, _reply(25), tokens=40),
        _hint(2, 1, _reply(500)),
        _hint(3, 1, _reply(30, answer="5")),
    ]
    built, manifest = add_hint_rows(rows, gold, samples, _count, 10_000, per_note=2)
    assert [row["id"] for row in built[len(_base_rows()) :]] == [
        "medcalc-train-1-hint2",
        "medcalc-train-1-hint3",
        "medcalc-train-2",
        "medcalc-train-3",
    ]
    assert built[: len(_base_rows())] == _base_rows()
    first = built[len(_base_rows())]
    assert first["messages"][:2] == rows[-3]["messages"][:2]
    assert first["messages"][2]["content"] == _reply(20)
    assert manifest["hint_rows"] == 2
    assert manifest["notes_with_hint_rows"] == 1
    assert manifest["notes_kept_as_dataset_explanation"] == 2
    assert manifest["replies_graded"] == 5
    assert manifest["verdicts"] == {"kept": 3, "length": 1, "wrong": 1}


def test_a_replay_row_without_a_calculator_passes_through():
    built, _ = add_hint_rows(_base_rows(), {}, [], _count, 10_000, per_note=2)
    assert built == _base_rows()


def test_a_calculator_below_the_pass_rate_keeps_its_dataset_rows():
    rows = [*_base_rows(), *(_dataset_row(n, "HEART") for n in (1, 2, 3, 4)), _dataset_row(5, "SIRS")]
    gold = {f"medcalc-train-{n}": GOLD for n in (1, 2, 3, 4, 5)}
    samples = [
        _hint(1, 1, _reply(30)),
        _hint(2, 1, _reply(30, answer="5")),
        _hint(3, 1, _reply(30, answer="5")),
        _hint(4, 1, _reply(30, answer="5")),
        _hint(5, 1, _reply(30)),
    ]
    built, manifest = add_hint_rows(rows, gold, samples, _count, 10_000, per_note=2)
    ids = [row["id"] for row in built]
    assert "medcalc-train-1" in ids and "medcalc-train-1-hint1" not in ids
    assert "medcalc-train-5-hint1" in ids
    assert manifest["calculators_withheld_for_pass_rate"] == ["HEART"]
    assert manifest["pass_rate_by_calculator"] == {"HEART": 0.25, "SIRS": 1.0}
    assert manifest["notes_with_a_passing_reply_by_calculator"]["HEART"] == "1 of 4"


def test_a_row_over_the_token_limit_is_not_kept_and_the_token_check_can_be_left_out():
    rows = [*_base_rows(), _dataset_row(1, "HEART")]
    samples = [_hint(1, 1, _reply(40))]
    _, graded = grade_hint_replies(rows, {"medcalc-train-1": GOLD}, samples, _count, 20)
    assert [verdict for _, verdict in graded["medcalc-train-1"]] == ["row over 20 tokens"]
    _, graded = grade_hint_replies(rows, {"medcalc-train-1": GOLD}, samples, None, 0)
    assert [verdict for _, verdict in graded["medcalc-train-1"]] == ["kept"]


def test_a_reply_that_is_not_a_hint_reply_or_belongs_to_no_dataset_row_is_ignored():
    rows = [*_base_rows(), _dataset_row(1, "HEART")]
    samples = [_hint(1, 1, _reply(40), gold_hint=False), _hint(9, 1, _reply(40))]
    _, graded = grade_hint_replies(rows, {"medcalc-train-1": GOLD}, samples, None, 0)
    assert graded == {}


def test_restored_notes_return_to_their_dataset_row_in_place_and_other_rows_are_untouched():
    source = [_dataset_row(1, "APACHE"), _dataset_row(2, "APACHE"), _dataset_row(3, "HEART"), _replay_row()]
    built = [
        _teacher_row(1, "APACHE", 30),
        {**_teacher_row(1, "APACHE", 40), "id": "medcalc-train-1-hint2"},
        _replay_row(),
        {**_teacher_row(2, "APACHE", 20), "id": "medcalc-train-2-hint1"},
        source[2],
    ]
    rows, manifest = restore_dataset_rows(built, source, {"APACHE"})
    assert [row["id"] for row in rows] == ["medcalc-train-1", "replay-1", "medcalc-train-2", "medcalc-train-3"]
    assert rows[0] is source[0] and rows[2] is source[1] and rows[3] is source[2]
    assert manifest["notes_restored"] == 2
    assert manifest["notes_restored_by_calculator"] == {"APACHE": 2}
    assert manifest["rows_dropped"] == 1
    assert manifest["rows"] == 4
    assert manifest["rows_by_calculator"] == {"APACHE": 2, "HEART": 1}
    assert manifest["medcalc_words_after"] == count_words(rows)


def test_restoring_no_calculator_changes_nothing():
    source = [_dataset_row(1, "APACHE")]
    built = [_teacher_row(1, "APACHE", 30), _replay_row()]
    rows, manifest = restore_dataset_rows(built, source, set())
    assert rows == built
    assert manifest["notes_restored"] == 0


def test_a_length_range_given_for_a_calculator_replaces_the_range_of_its_teacher_rows():
    rows = [*_base_rows(), _dataset_row(3, "SIRS")]
    gold = {"medcalc-train-3": GOLD}
    samples = [_hint(3, 1, _reply(500))]
    kept, _ = add_hint_rows(rows, gold, samples, _count, 10_000, per_note=2)
    assert kept[-1]["id"] == "medcalc-train-3"
    built, manifest = add_hint_rows(
        rows, gold, samples, _count, 10_000, per_note=2, length_ranges={"SIRS": (400, 600)}
    )
    assert built[-1]["id"] == "medcalc-train-3-hint1"
    assert manifest["length_ranges"]["SIRS"] == [400, 600]
    short, _ = add_hint_rows(rows, gold, [_hint(3, 1, _reply(30))], _count, 10_000, 2, {"SIRS": (400, 600)})
    assert short[-1]["id"] == "medcalc-train-3"


def test_restored_notes_take_hint_rows_held_to_their_own_range_and_other_hint_rows_stay():
    source = [_dataset_row(1, "APACHE"), _dataset_row(2, "APACHE"), _dataset_row(3, "HEART"), _replay_row()]
    built = [
        {**_teacher_row(1, "APACHE", 30), "id": "medcalc-train-1-hint0"},
        _teacher_row(2, "APACHE", 30),
        {**_teacher_row(3, "HEART", 30), "id": "medcalc-train-3-hint0"},
        _teacher_row(4, "HEART", 30),
        _replay_row(),
    ]
    restored, _ = restore_dataset_rows(built, source, {"APACHE"})
    gold = {f"medcalc-train-{n}": GOLD for n in (1, 2)}
    samples = [_hint(1, 0, _reply(700)), _hint(1, 1, _reply(650)), _hint(1, 2, _reply(900)), _hint(2, 0, _reply(30))]
    rules = {"APACHE": HintRule((600, 800), 1)}
    rows, manifest = add_restored_hint_rows(restored, gold, samples, _count, 10_000, 2, rules)
    assert [row["id"] for row in rows] == [
        "medcalc-train-1-hint0",
        "medcalc-train-1-hint1",
        "medcalc-train-2",
        "medcalc-train-3-hint0",
        "medcalc-train-4-teacher1",
        "replay-1",
    ]
    assert manifest["notes_with_hint_rows"] == 1
    assert manifest["notes_with_hint_rows_by_calculator"] == {"APACHE": 1}
    assert manifest["hint_rows_by_calculator"] == {"APACHE": 2, "HEART": 1}
    assert manifest["verdicts"] == {"kept": 2, "length": 2}
    assert manifest["rules"] == {"APACHE": {"words": [600, 800], "min_notes": 1}}


def test_too_few_notes_with_a_passing_reply_end_the_build():
    restored = [_dataset_row(1, "APACHE"), _dataset_row(2, "APACHE"), _teacher_row(9, "HEART", 30), _replay_row()]
    gold = {f"medcalc-train-{n}": GOLD for n in (1, 2)}
    samples = [_hint(1, 0, _reply(700)), _hint(2, 0, _reply(30))]
    _, manifest = add_restored_hint_rows(
        restored, gold, samples, _count, 10_000, 2, {"APACHE": HintRule((600, 800), 1)}
    )
    assert manifest["notes_with_hint_rows"] == 1
    with pytest.raises(ValueError, match="APACHE: 1 notes have a passing hint reply, fewer than 2"):
        add_restored_hint_rows(restored, gold, samples, _count, 10_000, 2, {"APACHE": HintRule((600, 800), 2)})


def test_each_restored_calculator_is_held_to_its_own_range_and_its_own_count_of_notes():
    restored = [
        _dataset_row(1, "APACHE"),
        _dataset_row(2, "GBS"),
        _dataset_row(3, "GBS"),
        _teacher_row(9, "HEART", 30),
        _replay_row(),
    ]
    gold = {f"medcalc-train-{n}": GOLD for n in (1, 2, 3)}
    samples = [_hint(1, 0, _reply(700)), _hint(2, 0, _reply(450)), _hint(3, 0, _reply(30)), _hint(3, 1, _reply(700))]
    rules = {"APACHE": HintRule((600, 800), 1), "GBS": HintRule((350, 500), 1)}
    rows, manifest = add_restored_hint_rows(restored, gold, samples, _count, 10_000, 2, rules)
    assert [row["id"] for row in rows] == [
        "medcalc-train-1-hint0",
        "medcalc-train-2-hint0",
        "medcalc-train-3",
        "medcalc-train-9-teacher1",
        "replay-1",
    ]
    assert manifest["notes_with_hint_rows_by_calculator"] == {"APACHE": 1, "GBS": 1}
    assert manifest["length_ranges"]["APACHE"] == [600, 800] and manifest["length_ranges"]["GBS"] == [350, 500]
    with pytest.raises(ValueError, match="GBS: 1 notes have a passing hint reply, fewer than 2"):
        add_restored_hint_rows(restored, gold, samples, _count, 10_000, 2, {**rules, "GBS": HintRule((350, 500), 2)})


def test_a_rules_file_names_a_word_range_and_a_count_for_each_calculator(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(
        '{"APACHE": {"words": [600, 1287], "min_notes": 22}, "GBS": {"words": [350, 1000], "min_notes": 24}}'
    )
    assert load_hint_rules(path) == {"APACHE": HintRule((600, 1287), 22), "GBS": HintRule((350, 1000), 24)}
    for bad in (
        '{"GBS": {"words": [500, 350], "min_notes": 1}}',
        '{"GBS": {"words": [350], "min_notes": 1}}',
        '{"GBS": {"words": [350, 500], "min_notes": -1}}',
        '{"GBS": {"words": [350, 500]}}',
    ):
        path.write_text(bad)
        with pytest.raises((ValueError, KeyError)):
            load_hint_rules(path)


def test_the_restored_hint_options_go_together_and_need_a_restore_list(tmp_path):
    arguments = [
        "--rows",
        "r",
        "--train",
        "t",
        "--samples",
        "s",
        "--skip",
        "k",
        "--recipe",
        "c",
        "--out",
        str(tmp_path),
    ]
    for extra in (["--restored_hint_samples", "h"], ["--restored_hint_rules", "r"]):
        with pytest.raises(SystemExit) as refused:
            main([*arguments, *extra])
        assert refused.value.code == 2
    with pytest.raises(SystemExit) as refused:
        main([*arguments, "--restored_hint_samples", "h", "--restored_hint_rules", "r"])
    assert refused.value.code == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
