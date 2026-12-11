#!/usr/bin/env python
"""The MedCalc grader reads the last {"answer": ...} JSON in a reply and grades it against the item's limits, dates and
alternate answer; a reply with no answer is its own grade."""

import pytest

from scripts.environments.inference.medcalc_grade import grade_medcalc, last_json, locate_last_json


def _item(kind, answer, lower="", upper="", **extra):
    return {"gold": {"type": kind, "answer": answer, "lower": lower, "upper": upper, **extra}}


def _reply(text):
    return {"text": text}


def test_the_last_answer_json_in_the_reply_is_the_answer():
    assert last_json('draft {"answer": 1} then {"answer": 4, "x": 2}', "answer") == 4
    assert last_json("no json here", "answer") is None


def test_the_span_of_the_last_answer_object_is_its_text():
    text = 'draft {"answer": 1} then\n{"answer": 4, "x": {"y": 2}}\n'
    value, start, end = locate_last_json(text, "answer")
    assert (value, text[start:end]) == (4, '{"answer": 4, "x": {"y": 2}}')
    assert locate_last_json("no json here", "answer") is None


@pytest.mark.parametrize(
    ("answer", "grade"),
    [("3", "right"), ("2", "right"), ("4", "right"), ("1.9", "wrong"), ("5", "wrong"), ("1,000", "wrong")],
)
def test_a_number_is_right_only_inside_the_limits(answer, grade):
    assert grade_medcalc(_item("integer", "3", "2", "4"), _reply(f'{{"answer": "{answer}"}}')) == grade


def test_a_reply_equal_to_the_alternate_answer_is_right_alternate():
    item = _item("integer", "3", "3", "3", alternate="7")
    assert grade_medcalc(item, _reply('{"answer": 7}')) == "right_alternate"
    assert grade_medcalc(item, _reply('{"answer": 8}')) == "wrong"


def test_a_date_must_match_month_day_and_year():
    item = _item("date", "01/02/2020")
    assert grade_medcalc(item, _reply('{"answer": "01/02/2020"}')) == "right"
    assert grade_medcalc(item, _reply('{"answer": "01/03/2020"}')) == "wrong"


def test_a_gestational_age_must_match_weeks_and_days():
    item = _item("date", "('12 weeks', '3 days')")
    assert grade_medcalc(item, _reply('{"answer": "12 weeks 3 days"}')) == "right"
    assert grade_medcalc(item, _reply('{"answer": "12 weeks 4 days"}')) == "wrong"


def test_a_reply_without_an_answer_is_no_answer():
    assert grade_medcalc(_item("integer", "3", "2", "4"), _reply("I cannot say.")) == "no_answer"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
