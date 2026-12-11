#!/usr/bin/env python
"""The explained-reply set builder changes a damaged row's answer in the JSON and in the one standalone number of the
explanation's last sentence, and nowhere else; identifiers with digits, earlier running totals and decimals are left
alone, and a last sentence that does not state the answer exactly once is refused."""

import csv
import json

import pytest

from scripts.before_training.medcalc.build_explained_sets import (
    build_explained_chats,
    find_answer_in_last_sentence,
    main,
    replace_explained_answer,
)
from scripts.environments.inference.medcalc_grade import last_json

COLUMNS = [
    "Row Number",
    "Calculator Name",
    "Category",
    "Output Type",
    "Patient Note",
    "Question",
    "Relevant Entities",
    "Ground Truth Answer",
    "Ground Truth Explanation",
]


def _explain(answer, tail="The patient's CHA2DS2-VASc Score is {a}."):
    steps = f"The current total is 2 + 1 = 3.\nBecause no point is added, keeping the score at {answer}.\n"
    return steps + tail.format(a=answer)


def test_the_last_sentence_and_the_json_change_and_earlier_totals_do_not():
    text = _explain(3) + "\n" + json.dumps({"answer": "3"})
    out = replace_explained_answer(text, "3", "1")
    assert out.splitlines()[-2] == "The patient's CHA2DS2-VASc Score is 1."
    assert out.splitlines()[-1] == '{"answer": "1"}'
    assert (
        out.splitlines()[:2]
        == text.splitlines()[:2]
        == [
            "The current total is 2 + 1 = 3.",
            "Because no point is added, keeping the score at 3.",
        ]
    )


@pytest.mark.parametrize(
    ("sentence", "answer", "expected"),
    [
        ("The patient's CHA2DS2-VASc Score is 2.", "2", "The patient's CHA2DS2-VASc Score is 9."),
        ("The CURB-65 score is 65 points.", "65", "The CURB-65 score is 9 points."),
        ("The Well's score is 1.5.", "1.5", "The Well's score is 9."),
        ("The score is 1.50.", "1.5", "The score is 9."),
        (
            "Keeping the total at 11. The final caprini score is 11.",
            "11",
            "Keeping the total at 11. The final caprini score is 9.",
        ),
    ],
)
def test_only_the_standalone_number_equal_to_the_answer_is_replaced(sentence, answer, expected):
    text = f"Earlier step: total {answer}.\n{sentence}\n" + json.dumps({"answer": answer})
    out = replace_explained_answer(text, answer, "9")
    assert out.splitlines()[1] == expected
    assert out.splitlines()[0] == f"Earlier step: total {answer}."
    assert last_json(out, "answer") == "9"


def test_a_sentence_that_does_not_state_the_answer_exactly_once_is_refused():
    for sentence in ("The score is three.", "The score is 2, then 2 again.", "The score is 5."):
        text = f"{sentence}\n" + json.dumps({"answer": "2"})
        assert find_answer_in_last_sentence(sentence, "2") is None
        with pytest.raises(ValueError, match="does not state 2 once"):
            replace_explained_answer(text, "2", "1")
    with pytest.raises(ValueError, match="no answer object"):
        replace_explained_answer("The score is 2.", "2", "1")


def test_the_json_keeps_the_form_the_row_wrote():
    text = "The score is 2.\n" + json.dumps({"answer": 2})
    assert replace_explained_answer(text, "2", "4").endswith('{"answer": 4}')


def test_untouched_rows_are_returned_as_they_are():
    chats = [
        {"id": "a", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": _explain(1)}]},
        {"id": "b", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": _explain(2)}]},
    ]
    chats[0]["messages"][-1]["content"] += '\n{"answer": "1"}'
    chats[1]["messages"][-1]["content"] += '\n{"answer": "2"}'
    out = build_explained_chats(chats, ["1", "0"], ["1", "2"])
    assert out[0] is chats[0]
    assert out[1]["messages"][0] == chats[1]["messages"][0]
    assert out[1]["messages"][-1]["content"].splitlines()[-2:] == [
        "The patient's CHA2DS2-VASc Score is 0.",
        '{"answer": "0"}',
    ]


def _train_rows():
    return [
        {
            "Row Number": str(number),
            "Calculator Name": "Big Score",
            "Category": "risk",
            "Output Type": "integer",
            "Patient Note": f"Note {number}.",
            "Question": "What is the score?",
            "Relevant Entities": repr({"age": [number, "years"]}),
            "Ground Truth Answer": str(number % 4),
            "Ground Truth Explanation": _explain(number % 4),
        }
        for number in range(80)
    ]


@pytest.fixture
def inputs(tmp_path):
    train = _train_rows()
    train_csv = tmp_path / "train_data.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(train)
    chats = [
        {
            "id": f"medcalc-train-{row['Row Number']}",
            "calculator": row["Calculator Name"],
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {
                    "role": "assistant",
                    "content": row["Ground Truth Explanation"]
                    + "\n"
                    + json.dumps({"answer": row["Ground Truth Answer"]}),
                },
            ],
        }
        for row in train[:70]
    ]
    rows_file = tmp_path / "clean.jsonl"
    rows_file.write_text("".join(json.dumps(chat) + "\n" for chat in chats), encoding="utf-8")
    return (
        ["--train", str(train_csv), "--rows", str(rows_file), "--out", str(tmp_path / "out")],
        tmp_path / "out",
        rows_file,
    )


def _chats(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_clean_is_the_rows_file_and_each_damaged_row_says_one_wrong_answer_twice(inputs):
    args, out, rows_file = inputs
    assert main(args) == 0
    assert (out / "clean.jsonl").read_bytes() == rows_file.read_bytes()
    clean = _chats(out / "clean.jsonl")
    changed = {}
    for name, count in (("wrong15", round(0.15 * 70)), ("wrong30", round(0.30 * 70))):
        copy = _chats(out / f"{name}.jsonl")
        changed[name] = set()
        for before, after in zip(clean, copy, strict=True):
            old, new = before["messages"][-1]["content"], after["messages"][-1]["content"]
            if old == new:
                continue
            changed[name].add(before["id"])
            lines = new.splitlines()
            wrong = last_json(new, "answer")
            assert wrong != last_json(old, "answer")
            assert lines[-2] == f"The patient's CHA2DS2-VASc Score is {wrong}."
            assert lines[:-2] == old.splitlines()[:-2]
        assert len(changed[name]) == count
    assert changed["wrong15"] <= changed["wrong30"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {k: (v["rows"], v["wrong_answers"]) for k, v in manifest["sets"].items()} == {
        "clean": (70, 0),
        "wrong15": (70, 10),
        "wrong30": (70, 21),
    }


def test_a_rows_file_whose_answer_is_not_the_datasets_is_refused(inputs):
    args, _, rows_file = inputs
    chats = _chats(rows_file)
    chats[0]["messages"][-1]["content"] = chats[0]["messages"][-1]["content"].replace(
        '{"answer": "0"}', '{"answer": "3"}'
    )
    rows_file.write_text("".join(json.dumps(chat) + "\n" for chat in chats), encoding="utf-8")
    with pytest.raises(ValueError, match="does not end with its gold answer"):
        main(args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
