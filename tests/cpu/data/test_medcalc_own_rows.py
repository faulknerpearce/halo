#!/usr/bin/env python
"""Own-reply rows: a note becomes an SFT row only from a reply that ended its turn, thought first and is right against
the note's gold limits, the shortest of its right replies as written; the builder writes the rows and a manifest of
every verdict."""

import csv
import json

import pytest
import yaml

from scripts.before_training.medcalc import build_own_rows as module
from scripts.before_training.medcalc.build_own_rows import build_own_rows, main, resolve_verdict

GOLD = {"type": "integer", "answer": "4", "lower": "4", "upper": "4"}


def _row(number: int, calculator: str = "HEART") -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "category": "risk",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "reasoning_content": "explanation", "content": '{"answer": "4"}'},
        ],
    }


def _sample(number: int, sample: int = 1, answer: str = "4", tokens: int = 50, **overrides) -> dict:
    record = {
        "id": f"medcalc-train-{number}",
        "sample": sample,
        "thinking": f"score {answer}",
        "text": json.dumps({"answer": answer}),
        "tokens": tokens,
        "finished": True,
    }
    return {**record, **overrides}


def _words(messages, tools) -> int:
    return sum(len(str(m.get(key, "")).split()) for m in messages for key in ("content", "reasoning_content"))


@pytest.mark.parametrize(
    ("overrides", "verdict"),
    [
        ({}, "kept"),
        ({"finished": False}, "unfinished"),
        ({"thinking": "  "}, "no thinking"),
        ({"answer": "5"}, "wrong"),
        ({"text": "about four"}, "no_answer"),
    ],
)
def test_only_a_finished_right_reply_that_thought_first_is_kept(overrides, verdict):
    answer = overrides.pop("answer", "4")
    assert resolve_verdict(_sample(1, answer=answer, **overrides), GOLD) == verdict


def test_each_note_keeps_its_shortest_right_reply_as_written():
    rows = [_row(1), _row(2), _row(3)]
    gold = {row["id"]: GOLD for row in rows}
    samples = [
        _sample(1, sample=1, tokens=90),
        _sample(1, sample=2, tokens=40),
        _sample(1, sample=3, tokens=20, answer="5"),
        _sample(2, sample=1, finished=False),
        _sample(3, sample=1, thinking="word " * 50),
    ]
    chosen, verdicts = build_own_rows(rows, gold, samples, _words, max_length=40)
    assert [row["id"] for row in chosen] == ["medcalc-train-1"]
    reply = chosen[0]["messages"][-1]
    assert chosen[0]["sample"] == 2
    assert (reply["reasoning_content"], json.loads(reply["content"])) == ("score 4", {"answer": "4"})
    assert chosen[0]["messages"][:2] == rows[0]["messages"][:2]
    assert verdicts == {"kept": 2, "wrong": 1, "unfinished": 1, "row over 40 tokens": 1}


def test_a_tie_in_tokens_keeps_the_earlier_sample():
    rows = [_row(1)]
    samples = [_sample(1, sample=2, tokens=40), _sample(1, sample=1, tokens=40)]
    chosen, _ = build_own_rows(rows, {"medcalc-train-1": GOLD}, samples, _words, max_length=100)
    assert chosen[0]["sample"] == 1


def test_the_builder_writes_the_rows_and_a_manifest_of_every_verdict(tmp_path, monkeypatch):
    train = tmp_path / "train.csv"
    fields = [
        "Row Number",
        "Calculator Name",
        "Category",
        "Patient Note",
        "Question",
        "Ground Truth Explanation",
        "Ground Truth Answer",
        "Output Type",
        "Lower Limit",
        "Upper Limit",
    ]
    with train.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for number in (1, 2):
            writer.writerow(
                {
                    "Row Number": str(number),
                    "Calculator Name": "HEART",
                    "Category": "risk",
                    "Patient Note": f"note {number}",
                    "Question": "q",
                    "Ground Truth Explanation": "e",
                    "Ground Truth Answer": "4",
                    "Output Type": "integer",
                    "Lower Limit": "4",
                    "Upper Limit": "4",
                }
            )
    rows, samples = tmp_path / "rows.jsonl", tmp_path / "samples.jsonl"
    rows.write_text("".join(json.dumps(_row(n)) + "\n" for n in (1, 2)))
    samples.write_text("".join(json.dumps(s) + "\n" for s in (_sample(1), _sample(2, answer="9"))))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"model_name_or_path": "Qwen/Qwen3.5-9B", "max_length": 100}))
    monkeypatch.setattr(module, "build_token_counter", lambda model: _words)
    out = tmp_path / "out"
    argv = ["--rows", str(rows), "--train", str(train), "--samples", str(samples), "--recipe", str(recipe)]
    assert main([*argv, "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert (manifest["rows"], manifest["notes_answered"], manifest["replies"]) == (1, 2, 2)
    assert manifest["verdicts"] == {"kept": 1, "wrong": 1}
    assert manifest["rows_by_calculator"] == {"HEART": 1}
    written = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert [row["id"] for row in written] == ["medcalc-train-1"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
