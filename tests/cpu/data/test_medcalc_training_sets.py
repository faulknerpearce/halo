#!/usr/bin/env python
"""The MedCalc set builder writes ``clean`` as exactly the rows file it was given, ``wrong15`` and ``wrong30`` as the same
chats with that share of answers replaced and every explanation untouched, tables for the three seeds beside them,
and refuses a rows file the answer-row builder would not write."""

import csv
import json

import pytest

from scripts.before_training.medcalc.build_answer_rows import build_answer_chat
from scripts.before_training.medcalc.build_training_sets import main, set_name
from scripts.before_training.medcalc.training_set_tables import COPY_SEEDS

CALCULATOR = "Big Score"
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


def _train_rows():
    return [
        {
            "Row Number": str(number),
            "Calculator Name": CALCULATOR,
            "Category": "risk",
            "Output Type": "integer",
            "Patient Note": f"Note {number}.",
            "Question": "What is the score?",
            "Relevant Entities": repr({"age": [number, "years"], "smoker": bool(number % 2)}),
            "Ground Truth Answer": str(number % 4),
            "Ground Truth Explanation": f"Reasoning {number}.",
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
    kept = [build_answer_chat(row, row["Ground Truth Answer"]) for row in train[:70]]
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text("".join(json.dumps(chat, ensure_ascii=False) + "\n" for chat in kept), encoding="utf-8")
    return train_csv, rows_file, tmp_path / "out"


def _chats(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_clean_is_the_rows_file_byte_for_byte(inputs):
    train_csv, rows_file, out = inputs
    assert main(["--train", str(train_csv), "--rows", str(rows_file), "--out", str(out)]) == 0
    assert (out / "clean.jsonl").read_bytes() == rows_file.read_bytes()


def test_each_wrong_copy_changes_its_share_of_answers_and_leaves_the_explanations(inputs):
    train_csv, rows_file, out = inputs
    main(["--train", str(train_csv), "--rows", str(rows_file), "--out", str(out)])
    clean = _chats(out / "clean.jsonl")
    for name, wrong in (("wrong15", round(0.15 * 70)), ("wrong30", round(0.30 * 70))):
        copy = _chats(out / f"{name}.jsonl")
        assert [chat["id"] for chat in copy] == [chat["id"] for chat in clean]
        changed = [
            c for c, w in zip(clean, copy, strict=True) if c["messages"][-1]["content"] != w["messages"][-1]["content"]
        ]
        assert len(changed) == wrong
        assert [c["messages"][:-1] for c in clean] == [w["messages"][:-1] for w in copy]
        assert [c["messages"][-1]["reasoning_content"] for c in clean] == [
            w["messages"][-1]["reasoning_content"] for w in copy
        ]


def test_the_manifest_names_every_set_and_the_extra_seeds_write_tables_only(inputs):
    train_csv, rows_file, out = inputs
    main(["--train", str(train_csv), "--rows", str(rows_file), "--out", str(out)])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 70
    assert manifest["seeds"] == list(COPY_SEEDS)
    assert sorted(manifest["sets"]) == ["clean", "wrong15", "wrong30"]
    assert sorted(manifest["extra_seed_tables"]) == [
        "wrong15-seed2",
        "wrong15-seed3",
        "wrong30-seed2",
        "wrong30-seed3",
    ]
    assert not (out / "wrong15-seed2.jsonl").exists()
    for name in (*manifest["sets"], *manifest["extra_seed_tables"]):
        assert (out / "tables" / name / "big.csv").is_file()


def test_set_names_follow_the_rate_and_the_seed():
    assert set_name(0) == "clean"
    assert set_name(0.15) == "wrong15"
    assert set_name(0.30, COPY_SEEDS[1]) == "wrong30-seed2"
    assert set_name(0.15, COPY_SEEDS[2]) == "wrong15-seed3"


def test_a_rows_file_that_differs_from_the_answer_row_builder_is_refused(inputs):
    train_csv, rows_file, out = inputs
    first, *rest = _chats(rows_file)
    first["messages"][-1]["content"] = json.dumps({"answer": "9"})
    rows_file.write_text("".join(json.dumps(chat) + "\n" for chat in [first, *rest]), encoding="utf-8")
    with pytest.raises(ValueError, match="drifted apart"):
        main(["--train", str(train_csv), "--rows", str(rows_file), "--out", str(out)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
