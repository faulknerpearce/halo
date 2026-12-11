#!/usr/bin/env python
"""A note becomes a row when one reply ended its turn and the grader marks its answer right, the shortest such reply
winning; notes with none leave every set. ``clean`` keeps each reply as written, and ``wrong15`` and ``wrong30`` replace
exactly that share of each calculator's final answers, nested, touching only the answer value of the reply's last JSON."""

import csv
import json

import pytest

from scripts.before_training.medcalc import build_label_noise_sets
from scripts.before_training.medcalc.build_answer_rows import build_answer_chat
from scripts.before_training.medcalc.build_label_noise_sets import (
    find_best_replies,
    main,
    replace_final_answer,
    resolve_label_value,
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
    "Lower Limit",
    "Upper Limit",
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
            "Ground Truth Explanation": f"Reasoning {number}.",
            "Lower Limit": str(number % 4),
            "Upper Limit": str(number % 4),
        }
        for number in range(80)
    ]


def _sample(number, index, answer, tokens, finished=True, thinking=""):
    text = f"Working for note {number}, try {index}.\n{json.dumps({'answer': answer})}\nDone."
    return {
        "id": f"medcalc-train-{number}",
        "sample": index,
        "thinking": thinking,
        "text": text,
        "answer": answer,
        "tokens": tokens,
        "finished": finished,
    }


def _samples():
    samples = []
    for number in range(70):
        gold = number % 4
        if number < 60:
            samples.append(_sample(number, 0, gold, 50))
            samples.append(_sample(number, 1, gold, 30 if number < 10 else 90))
            samples.append(_sample(number, 2, (gold + 1) % 4, 10))
        elif number < 65:
            samples.append(_sample(number, 0, (gold + 1) % 4, 40))
        else:
            samples.append(_sample(number, 0, gold, 40, finished=False))
    return samples


def _words(messages, tools):
    return sum(len(str(message.get("content", "")).split()) for message in messages)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    train = _train_rows()
    train_csv = tmp_path / "train_data.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(train)
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(
        "".join(json.dumps(build_answer_chat(row, row["Ground Truth Answer"])) + "\n" for row in train[:70]),
        encoding="utf-8",
    )
    samples_file = tmp_path / "samples.jsonl"
    samples_file.write_text("".join(json.dumps(sample) + "\n" for sample in _samples()), encoding="utf-8")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("model_name_or_path: some/model\nmax_length: 1000\n", encoding="utf-8")
    monkeypatch.setattr(build_label_noise_sets, "build_token_counter", lambda name: _words)
    args = [
        "--train", str(train_csv), "--rows", str(rows_file), "--samples", str(samples_file),
        "--recipe", str(recipe), "--out", str(tmp_path / "out"),
    ]  # fmt: skip
    return args, tmp_path / "out"


def _chats(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_final_answer_is_replaced_in_place_and_nothing_else_changes():
    text = 'Add up: 1 + 2.\n{"answer": 3, "unit": "points"}\nSee {"note": 1}.'
    assert replace_final_answer(text, "1") == 'Add up: 1 + 2.\n{"answer": 1, "unit": "points"}\nSee {"note": 1}.'
    assert replace_final_answer('{"answer": "4"}', "2") == '{"answer": "2"}'
    assert last_json(replace_final_answer('x {"answer": 2.5}', "7"), "answer") == 7
    with pytest.raises(ValueError, match="no answer object"):
        replace_final_answer("no json here", "1")


def test_a_label_takes_the_form_the_reply_wrote():
    assert resolve_label_value("3", 5) == 3
    assert resolve_label_value("3.5", 5) == 3.5
    assert resolve_label_value("3", "5") == "3"
    assert resolve_label_value("(1, 2)", 5) == "(1, 2)"


def test_a_note_keeps_its_shortest_right_finished_reply_that_fits():
    train = _train_rows()
    chats = [build_answer_chat(row, row["Ground Truth Answer"]) for row in train[:2]]
    gold = {f"medcalc-train-{n}": {"type": "integer", "answer": "1", "lower": "1", "upper": "1"} for n in range(2)}
    long_reply = {**_sample(1, 0, 1, 5), "text": "word " * 60 + '{"answer": 1}'}
    samples = [
        _sample(99, 0, 1, 5),
        _sample(0, 0, 1, 80),
        _sample(0, 1, 1, 40),
        _sample(0, 2, 1, 40),
        _sample(0, 3, 2, 5),
        _sample(0, 4, 1, 3, finished=False),
        long_reply,
    ]
    max_length = _words(chats[0]["messages"][:2], []) + 20
    best, verdicts = find_best_replies(chats, gold, samples, _words, max_length)
    assert best["medcalc-train-0"]["sample"] == 1
    assert "medcalc-train-1" not in best
    assert verdicts == {
        "kept": 3,
        "wrong": 1,
        "unfinished": 1,
        f"row over {max_length} tokens": 1,
        "note not in the rows file": 1,
    }


def test_notes_without_a_right_finished_reply_leave_every_set(inputs):
    args, out = inputs
    main(args)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (manifest["notes"], manifest["notes_kept"], manifest["notes_dropped"]) == (70, 60, 10)
    for name in ("clean", "wrong15", "wrong30"):
        assert {chat["id"] for chat in _chats(out / f"{name}.jsonl")} == {f"medcalc-train-{n}" for n in range(60)}


def test_clean_rows_hold_the_shortest_right_reply_as_written(inputs):
    args, out = inputs
    main(args)
    clean = {chat["id"]: chat for chat in _chats(out / "clean.jsonl")}
    assert clean["medcalc-train-3"]["sample"] == 1
    assert clean["medcalc-train-30"]["sample"] == 0
    for number in (3, 30):
        reply = clean[f"medcalc-train-{number}"]["messages"][-1]
        assert reply["role"] == "assistant" and "reasoning_content" not in reply
        assert last_json(reply["content"], "answer") == number % 4


def test_the_wrong_sets_flip_a_nested_share_of_final_answers_and_touch_only_the_answer(inputs):
    args, out = inputs
    main(args)
    clean = {chat["id"]: chat for chat in _chats(out / "clean.jsonl")}
    flipped = {}
    for name, count in (("wrong15", round(0.15 * 60)), ("wrong30", round(0.30 * 60))):
        copy = {chat["id"]: chat for chat in _chats(out / f"{name}.jsonl")}
        flipped[name] = {}
        for note, chat in copy.items():
            before, after = clean[note]["messages"][-1]["content"], chat["messages"][-1]["content"]
            if before != after:
                flipped[name][note] = last_json(after, "answer")
                assert last_json(before, "answer") != flipped[name][note]
                assert before.replace(json.dumps({"answer": last_json(before, "answer")}), "") == after.replace(
                    json.dumps({"answer": flipped[name][note]}), ""
                )
        assert len(flipped[name]) == count
    assert flipped["wrong15"].items() <= flipped["wrong30"].items()


def test_the_manifest_counts_each_set_and_the_replies(inputs):
    args, out = inputs
    main(args)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {name: (s["rows"], s["wrong_answers"]) for name, s in manifest["sets"].items()} == {
        "clean": (60, 0),
        "wrong15": (60, 9),
        "wrong30": (60, 18),
    }
    assert manifest["verdicts"] == {"kept": 120, "wrong": 65, "unfinished": 5}
    assert set(manifest["extra_seed_tables"]) == {"wrong15-seed2", "wrong15-seed3", "wrong30-seed2", "wrong30-seed3"}


def test_a_row_holds_the_reply_text_and_no_reasoning_even_when_the_sample_has_thinking():
    chat = build_answer_chat(_train_rows()[0], "0")
    sample = _sample(0, 0, 0, 10, thinking="first, think")
    row = build_label_noise_sets.build_reply_chat(chat, sample, sample["text"])
    assert row["messages"][-1] == {"role": "assistant", "content": sample["text"]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
