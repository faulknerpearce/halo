#!/usr/bin/env python
"""Builds the clean and wrong-answer MedCalc training sets from a model's own replies, a controlled label-noise test.

A note is kept when one of its replies ended its turn and the grader marks its answer right against the note's gold
limits; the note's shortest such reply is its row. Every other note is dropped from all three sets. ``clean`` is those
rows as written. ``wrong15`` and ``wrong30`` are the same rows with that share of each calculator's final answers
replaced by another gold answer of the calculator (``training_set_tables.wrong_picks``, over the kept notes), the reply's
text otherwise untouched, so the sets differ only in how many final answers are wrong. Each set also gets its tables for
the label check, and two more corruption seeds give tables only.

    python -m scripts.before_training.medcalc.build_label_noise_sets --train <train_data.csv> --rows <rows.jsonl> \
        --samples <samples.jsonl> --recipe <recipe.yaml> --out <dir>
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from scripts.before_training.medcalc.build_training_sets import source_rows, write_manifest, write_sets
from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.medcalc_prompts import test_item
from scripts.before_training.medcalc.token_counts import CountTokens, build_token_counter
from scripts.environments.inference.medcalc_grade import grade_medcalc, locate_last_json


def build_reply_chat(chat: dict[str, Any], sample: dict[str, Any], text: str) -> dict[str, Any]:
    """``chat`` with its reply replaced by ``text``, as the assistant's content: the model replied with thinking off, so
    the chat template writes the empty think block and the row has no reasoning."""
    return {
        **chat,
        "sample": sample["sample"],
        "messages": [*chat["messages"][:2], {"role": "assistant", "content": text}],
    }


def resolve_label_value(label: str, written: object) -> object:
    """``label`` in the form the reply wrote its answer: text stays text, and a number a reply wrote as a number is
    written as a number."""
    if isinstance(written, str):
        return label
    try:
        number = float(label)
    except ValueError:
        return label
    return int(number) if number == int(number) else number


def replace_final_answer(text: str, label: str) -> str:
    """``text`` with the answer of its last JSON answer object set to ``label``; nothing else changes."""
    found = locate_last_json(text, "answer")
    if found is None:
        raise ValueError("the reply holds no answer object to replace")
    written, start, end = found
    answer = json.loads(text[start:end])
    answer["answer"] = resolve_label_value(label, written)
    return text[:start] + json.dumps(answer, ensure_ascii=False) + text[end:]


def resolve_verdict(sample: dict[str, Any], gold: dict[str, str]) -> str:
    """``kept``, or why the reply is not a training row."""
    if not sample["finished"]:
        return "unfinished"
    grade = grade_medcalc({"gold": gold}, sample)
    return "kept" if grade == "right" else grade


def find_best_replies(
    chats: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    count: CountTokens,
    max_length: int,
) -> tuple[dict[str, dict[str, Any]], Counter]:
    """Per note id, its shortest kept reply (the earlier sample on a tie), and the count of every verdict over all
    replies. A kept reply whose row passes ``max_length`` tokens is not a row. A reply to a note outside ``chats`` is
    counted and set aside."""
    by_id = {chat["id"]: chat for chat in chats}
    verdicts: Counter = Counter()
    best: dict[str, dict[str, Any]] = {}
    for sample in samples:
        if sample["id"] not in by_id:
            verdicts["note not in the rows file"] += 1
            continue
        verdict = resolve_verdict(sample, gold[sample["id"]])
        if verdict == "kept":
            chat = build_reply_chat(by_id[sample["id"]], sample, sample["text"].strip())
            if count(chat["messages"], []) > max_length:
                verdict = f"row over {max_length} tokens"
        verdicts[verdict] += 1
        current = best.get(sample["id"])
        if verdict == "kept" and (current is None or (sample["tokens"], sample["sample"]) < current["key"]):
            best[sample["id"]] = {"key": (sample["tokens"], sample["sample"]), "sample": sample}
    return {note: found["sample"] for note, found in best.items()}, verdicts


def build_set_chats(
    chats: list[dict[str, Any]], replies: dict[str, dict[str, Any]], answers: list[str], labels: list[str]
) -> list[dict[str, Any]]:
    """The set's rows: each chat with its note's reply, the final answer replaced where ``answers`` differs from
    ``labels``."""
    rows = []
    for chat, answer, label in zip(chats, answers, labels, strict=True):
        sample = replies[chat["id"]]
        text = sample["text"].strip()
        rows.append(build_reply_chat(chat, sample, text if answer == label else replace_final_answer(text, answer)))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl written by build_answer_rows.py")
    parser.add_argument("--samples", type=Path, required=True, help="samples.jsonl written by sample_own_vllm.py")
    parser.add_argument("--recipe", type=Path, required=True, help="SFT recipe: its model counts tokens, max_length")
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    chats = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    sources = source_rows(load_csv(args.train), chats)
    gold = {chat["id"]: test_item(source)["gold"] for chat, source in zip(chats, sources, strict=True)}
    replies, verdicts = find_best_replies(
        chats, gold, samples, build_token_counter(recipe["model_name_or_path"]), recipe["max_length"]
    )
    kept = [(chat, source) for chat, source in zip(chats, sources, strict=True) if chat["id"] in replies]
    kept_chats = [chat for chat, _ in kept]
    rows = [source for _, source in kept]
    labels = [row["Ground Truth Answer"] for row in rows]
    counts = {
        "notes": len(chats),
        "notes_answered": len({sample["id"] for sample in samples} & {chat["id"] for chat in chats}),
        "replies": len(samples),
        "verdicts": dict(verdicts),
        "notes_kept": len(kept),
        "notes_dropped": len(chats) - len(kept),
        "kept_by_calculator": dict(sorted(Counter(row["Calculator Name"] for row in rows).items())),
    }
    sets = write_sets(args.out, rows, lambda answers: build_set_chats(kept_chats, replies, answers, labels))
    write_manifest(args.out, {**counts, **sets})
    return 0


if __name__ == "__main__":
    sys.exit(main())
