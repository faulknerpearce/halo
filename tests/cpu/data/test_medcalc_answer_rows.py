#!/usr/bin/env python
"""The MedCalc answer rows put the worked explanation in the reply's reasoning and only the answer JSON in its text,
keep only risk and diagnosis calculators, drop a note that opens like a test note and any reply past the eval's cap,
and the held-out items take a fixed number per calculator from the same seed."""

import json

import pytest

from scripts.before_training.medcalc.build_answer_rows import (
    MAX_NEW_TOKENS,
    build_answer_chat,
    build_rows,
    resolve_reply_tokens,
)
from scripts.before_training.medcalc.draw_items import CATEGORIES, select_items
from scripts.before_training.medcalc.medcalc_prompts import SYSTEM, USER


def _row(
    number: int, category: str = "risk", calculator: str = "HEART", note: str = "", explanation: str = "Sum."
) -> dict:
    return {
        "Row Number": str(number),
        "Calculator Name": calculator,
        "Category": category,
        "Patient Note": note or f"Patient {number} presents with chest pain.",
        "Question": "What is the HEART score?",
        "Ground Truth Explanation": f"  {explanation}  ",
        "Ground Truth Answer": "4",
        "Output Type": "integer",
        "Lower Limit": "4",
        "Upper Limit": "4",
    }


def _words(messages, tools) -> int:
    return sum(
        len(str(message.get(key, "")).split()) for message in messages for key in ("content", "reasoning_content")
    )


def test_the_reply_carries_the_explanation_as_reasoning_and_only_the_answer_as_text():
    chat = build_answer_chat(_row(7, explanation="Age 2, history 1, total 4."), "5")
    system, user, reply = chat["messages"]
    assert system == {"role": "system", "content": SYSTEM}
    assert user["content"] == USER.format(
        note="Patient 7 presents with chest pain.", question="What is the HEART score?"
    )
    assert reply["reasoning_content"] == "Age 2, history 1, total 4."
    assert json.loads(reply["content"]) == {"answer": "5"}
    assert (chat["id"], chat["reasoning_effort"], chat["category"]) == ("medcalc-train-7", "low", "risk")


def test_rows_keep_risk_and_diagnosis_and_drop_test_notes_and_long_replies():
    leaked = "A 54-year-old man with a test note. " * 8
    train = [
        _row(1),
        _row(2, category="diagnosis", calculator="SIRS"),
        _row(3, category="lab", calculator="Creatinine"),
        _row(4, note=leaked + " Extra words at the end."),
        _row(5, explanation="step " * (MAX_NEW_TOKENS + 1)),
        _row(6, note="word " * 600),
    ]
    rows, dropped = build_rows(train, [_row(99, note=leaked)], _words, max_length=500)
    assert [row["id"] for row in rows] == ["medcalc-train-1", "medcalc-train-2"]
    assert {row["category"] for row in rows} <= set(CATEGORIES)
    assert dropped == {
        "note opens like a test note": 1,
        f"reply over {MAX_NEW_TOKENS} tokens": 1,
        "row over 500 tokens": 1,
    }
    assert resolve_reply_tokens(rows[0], _words) == _words(rows[0]["messages"][-1:], [])


def test_items_take_a_fixed_number_per_calculator_from_the_seed():
    test = [_row(n, calculator=f"calc-{n % 3}") for n in range(30)] + [_row(100, category="lab", calculator="lab")]
    items = select_items(test, 4, seed=1)
    assert len(items) == 12 and {item["calculator"] for item in items} == {"calc-0", "calc-1", "calc-2"}
    assert items == select_items(test, 4, seed=1) and items != select_items(test, 4, seed=2)
    assert items[0]["gold"]["answer"] == "4" and items[0]["system"] == SYSTEM


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
