#!/usr/bin/env python
"""The wrong-answer copies of the MedCalc rows hold their rates exactly per calculator, the 15% copy sits inside the 30%
copy with the same wrong answers, another seed picks other rows, a rerun writes the same tables byte for byte, and each
table ends in its ``label`` column, which holds the copy's answers."""

import csv
import hashlib

import pytest

from scripts.before_training.medcalc.training_set_tables import (
    COPY_SEEDS,
    LABEL,
    MIN_TABLE_ROWS,
    answers_at,
    flatten,
    table,
    tabled_calculators,
    write_set_tables,
    wrong_picks,
)

BIG, SMALL = "Big Score", "Small Score"


def _rows():
    rows = []
    for number in range(100):
        rows.append(
            _row(number, BIG, "integer", {"age": [number, "years"], "diabetes": bool(number % 2)}, str(number % 5))
        )
    for number in range(100, 130):
        rows.append(_row(number, SMALL, "integer", {"age": [number, "years"]}, str(number % 3)))
    return rows


def _row(number, calculator, output_type, entities, answer):
    return {
        "Row Number": str(number),
        "Calculator Name": calculator,
        "Output Type": output_type,
        "Relevant Entities": repr(entities),
        "Ground Truth Answer": answer,
    }


def _changed(rows, answers):
    return {
        row["Row Number"]: answer
        for row, answer in zip(rows, answers, strict=True)
        if answer != row["Ground Truth Answer"]
    }


def test_flatten_splits_a_value_unit_pair_into_two_columns():
    assert flatten("{'age': [61, 'years'], 'diabetes': True}") == {
        "age": "61",
        "age unit": "years",
        "diabetes": "True",
    }


def test_each_rate_changes_exactly_its_share_of_every_calculator_to_another_answer():
    rows = _rows()
    picks = wrong_picks(rows)
    for rate in (0.15, 0.30):
        changed = _changed(rows, answers_at(rows, rate, picks))
        for calculator, size in ((BIG, 100), (SMALL, 30)):
            numbers = {row["Row Number"] for row in rows if row["Calculator Name"] == calculator}
            assert len(numbers & changed.keys()) == round(rate * size)
    assert _changed(rows, answers_at(rows, 0, picks)) == {}


def test_the_lower_rate_is_a_subset_of_the_higher_with_the_same_wrong_answers():
    rows = _rows()
    picks = wrong_picks(rows)
    low, high = _changed(rows, answers_at(rows, 0.15, picks)), _changed(rows, answers_at(rows, 0.30, picks))
    assert low.items() <= high.items()
    assert len(low) < len(high)


def test_a_wrong_answer_is_one_the_calculator_gives_elsewhere():
    rows = _rows()
    gold = {name: {r["Ground Truth Answer"] for r in rows if r["Calculator Name"] == name} for name in (BIG, SMALL)}
    by_number = {row["Row Number"]: row for row in rows}
    for number, answer in _changed(rows, answers_at(rows, 0.30, wrong_picks(rows))).items():
        row = by_number[number]
        assert answer in gold[row["Calculator Name"]]
        assert answer != row["Ground Truth Answer"]


def test_the_picks_do_not_depend_on_the_other_calculators_present():
    rows = _rows()
    alone = [row for row in rows if row["Calculator Name"] == BIG]
    assert wrong_picks(alone)[BIG] == wrong_picks(rows)[BIG]


def test_a_calculator_with_one_gold_answer_cannot_be_corrupted():
    rows = [_row(number, BIG, "integer", {"age": [number, "years"]}, "1") for number in range(10)]
    try:
        wrong_picks(rows)
    except ValueError as error:
        assert BIG in str(error)
    else:
        raise AssertionError("one gold answer must be refused")


def test_a_table_ends_in_label_and_holds_the_given_answers():
    columns, records = table(_rows()[:3], ["9", "8", "7"])
    assert columns == ["age", "age unit", "diabetes", LABEL]
    assert [record[LABEL] for record in records] == ["9", "8", "7"]


def test_a_value_the_note_did_not_give_is_a_blank_cell():
    rows = _rows()
    columns, records = table([rows[0], rows[100]], ["0", "1"])
    assert "diabetes" in columns and records[1]["diabetes"] == ""


def test_another_seed_picks_other_rows_and_the_same_seed_picks_the_same():
    rows = _rows()
    first, second, third = (wrong_picks(rows, seed)[BIG] for seed in COPY_SEEDS)
    assert wrong_picks(rows, COPY_SEEDS[0])[BIG] == first
    assert len({tuple(first), tuple(second), tuple(third)}) == 3
    assert len({number for number, _ in first[:30]} & {number for number, _ in second[:30]}) < 30


def test_only_integer_calculators_with_enough_rows_get_a_table_of_their_own():
    rows = _rows()
    rows += [
        _row(500 + n, "Decimal Score", "decimal", {"age": [n, "years"]}, str(n + 0.5)) for n in range(MIN_TABLE_ROWS)
    ]
    assert tabled_calculators(rows) == [BIG]


def test_a_rerun_writes_the_same_bytes_and_the_label_column_holds_the_copys_answers(tmp_path):
    rows = _rows()
    answers = answers_at(rows, 0.30, wrong_picks(rows))
    first = write_set_tables(tmp_path / "first", rows, answers)
    second = write_set_tables(tmp_path / "second", rows, answers)
    assert first == second
    assert sorted(first) == ["big.csv"]
    for name, written in first.items():
        content = (tmp_path / "first" / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == written["sha256"]
    with (tmp_path / "first" / "big.csv").open(encoding="utf-8", newline="") as handle:
        read = list(csv.DictReader(handle))
    assert [record[LABEL] for record in read] == [
        answer for row, answer in zip(rows, answers, strict=True) if row["Calculator Name"] == BIG
    ]
    assert list(read[0])[-1] == LABEL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
