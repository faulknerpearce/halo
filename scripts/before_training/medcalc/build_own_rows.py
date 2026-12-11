#!/usr/bin/env python
"""Builds SFT rows from a model's own MedCalc replies, each reply as written: its thinking as the reasoning and its text
as the content. A reply is kept only when it ended its turn inside the token cap, thought before it answered and the
grader marks its answer right against the note's gold limits; of a note's kept replies the shortest becomes the row."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.medcalc_prompts import test_item
from scripts.before_training.medcalc.token_counts import CountTokens, build_token_counter
from scripts.environments.inference.medcalc_grade import grade_medcalc


def resolve_verdict(sample: dict[str, Any], gold: dict[str, str]) -> str:
    """``kept``, or why the reply is not a training row."""
    if not sample["finished"]:
        return "unfinished"
    if not sample["thinking"].strip():
        return "no thinking"
    grade = grade_medcalc({"gold": gold}, sample)
    return "kept" if grade == "right" else grade


def build_own_chat(row: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    reply = {"role": "assistant", "reasoning_content": sample["thinking"].strip(), "content": sample["text"].strip()}
    return {**row, "sample": sample["sample"], "messages": [*row["messages"][:2], reply]}


def build_own_rows(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    count: CountTokens,
    max_length: int,
) -> tuple[list[dict[str, Any]], Counter]:
    """One row per note with a kept reply, the shortest by tokens (the earlier sample on a tie), and the count of every
    verdict over all replies."""
    verdicts: Counter = Counter()
    best: dict[str, dict[str, Any]] = {}
    by_id = {row["id"]: row for row in rows}
    for sample in samples:
        verdict = resolve_verdict(sample, gold[sample["id"]])
        if verdict == "kept" and count(build_own_chat(by_id[sample["id"]], sample)["messages"], []) > max_length:
            verdict = f"row over {max_length} tokens"
        verdicts[verdict] += 1
        current = best.get(sample["id"])
        if verdict == "kept" and (current is None or (sample["tokens"], sample["sample"]) < current["key"]):
            best[sample["id"]] = {"key": (sample["tokens"], sample["sample"]), "sample": sample}
    chosen = [build_own_chat(row, best[row["id"]]["sample"]) for row in rows if row["id"] in best]
    return chosen, verdicts


def _gold_by_row_id(train: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {f"medcalc-train-{row['Row Number']}": test_item(row)["gold"] for row in train}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl written by build_answer_rows.py")
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--samples", type=Path, required=True, help="samples.jsonl written by sample_own_vllm.py")
    parser.add_argument("--recipe", type=Path, required=True, help="SFT recipe: its model counts tokens, max_length")
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen, verdicts = build_own_rows(
        rows,
        _gold_by_row_id(load_csv(args.train)),
        samples,
        build_token_counter(recipe["model_name_or_path"]),
        recipe["max_length"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen)
    (args.out / "rows.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "notes_answered": len({sample["id"] for sample in samples}),
        "replies": len(samples),
        "verdicts": dict(verdicts),
        "rows": len(chosen),
        "rows_by_calculator": dict(sorted(Counter(row["calculator"] for row in chosen).items())),
        "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
