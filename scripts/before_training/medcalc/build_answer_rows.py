#!/usr/bin/env python
"""Builds the MedCalc training rows and held-out eval items for the risk and diagnosis calculators. A row is the
screening's prompt over a patient note, then one reply: the worked explanation as its reasoning and only the answer
JSON the grader reads as its text, the form the release writes at effort low. A row whose reply runs past the eval's
token cap is dropped, never cut, and no row comes from a note that opens like a test note or shares a tenth of its
13-word sequences with one."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from scripts.before_training.medcalc.draw_items import CATEGORIES, ITEMS_PER_CALCULATOR, SEED, load_csv, select_items
from scripts.before_training.medcalc.medcalc_prompts import SYSTEM, USER, note_key
from scripts.before_training.medcalc.note_overlap import THRESHOLD, index_test_notes, overlap_share
from scripts.before_training.medcalc.token_counts import CountTokens, build_token_counter

# The screening's cap, at which base Mini ran out of tokens on none of its replies.
MAX_NEW_TOKENS = 3072


def build_answer_chat(row: dict[str, str], answer: str) -> dict[str, Any]:
    """One training row from a MedCalc-Bench CSV row: the screening's system and user prompt over its note, then a reply
    whose ``reasoning_content`` is the row's worked explanation and whose ``content`` is ``{"answer": answer}``, at
    reasoning effort low. ``answer`` is the row's gold answer, or another one for a corrupted set."""
    reply = {
        "role": "assistant",
        "reasoning_content": row["Ground Truth Explanation"].strip(),
        "content": json.dumps({"answer": answer}),
    }
    return {
        "id": f"medcalc-train-{row['Row Number']}",
        "calculator": row["Calculator Name"],
        "category": row["Category"],
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(note=row["Patient Note"], question=row["Question"])},
            reply,
        ],
    }


def resolve_reply_tokens(row: dict[str, Any], count: CountTokens) -> int:
    """Tokens the reply adds to the rendered chat: what the model writes for it at generation."""
    return count(row["messages"], []) - count(row["messages"][:-1], [])


def build_rows(
    train: list[dict[str, str]], test: list[dict[str, str]], count: CountTokens, max_length: int
) -> tuple[list[dict[str, Any]], Counter]:
    """Rows of the risk and diagnosis calculators, and why each other one was dropped."""
    test_notes = {note_key(row) for row in test}
    test_sequences = index_test_notes(test)
    rows, dropped = [], Counter()
    for source in train:
        if source["Category"] not in CATEGORIES:
            continue
        if note_key(source) in test_notes:
            dropped["note opens like a test note"] += 1
            continue
        if overlap_share(source, test_sequences) >= THRESHOLD:
            dropped["note shares 13-word sequences with a test note"] += 1
            continue
        row = build_answer_chat(source, source["Ground Truth Answer"])
        if resolve_reply_tokens(row, count) > MAX_NEW_TOKENS:
            dropped[f"reply over {MAX_NEW_TOKENS} tokens"] += 1
        elif count(row["messages"], []) > max_length:
            dropped[f"row over {max_length} tokens"] += 1
        else:
            rows.append(row)
    return rows, dropped


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--test", type=Path, required=True, help="MedCalc-Bench Verified test_data.csv")
    parser.add_argument("--recipe", type=Path, required=True, help="SFT recipe: its model counts tokens, max_length")
    parser.add_argument(
        "--items_per_calculator", type=int, default=ITEMS_PER_CALCULATOR, help="Held-out items drawn per calculator"
    )
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    test = load_csv(args.test)
    rows, dropped = build_rows(
        load_csv(args.train), test, build_token_counter(recipe["model_name_or_path"]), recipe["max_length"]
    )
    items = select_items(test, args.items_per_calculator, SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "categories": list(CATEGORIES),
        "max_new_tokens": MAX_NEW_TOKENS,
        "rows": len(rows),
        "rows_by_calculator": dict(sorted(Counter(row["calculator"] for row in rows).items())),
        "dropped": dict(dropped),
        "rows_sha256": _write_jsonl(args.out / "rows.jsonl", rows),
        "items": len(items),
        "items_seed": SEED,
        "items_sha256": _write_jsonl(args.out / "test.jsonl", items),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
