#!/usr/bin/env python
"""Builds SFT rows from the base model's own thinking-off replies to MedCalc training notes, for the calculators
``--calculators`` names. A note becomes a row from its lowest-numbered reply that has no thinking, ended its turn, is
right against the note's gold limits and fits the recipe's ``max_length`` as a row; a calculator gets at most as many
rows as the explanation rows hold for it. Each row repeats its note's system and user messages with the reply as the
assistant content, under the id ``<note id>-base``.

    python -m scripts.before_training.medcalc.build_base_mix_rows --rows explanation_rows.jsonl --train train_data.csv \
        --samples samples.jsonl --calculators calculators.json --recipe recipe.yaml --out folder
"""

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

ID_SUFFIX = "-base"


def resolve_verdict(sample: dict[str, Any], gold: dict[str, str]) -> str:
    """``kept``, or why the reply is not a training row."""
    if not sample["finished"]:
        return "unfinished"
    if sample["thinking"].strip():
        return "has thinking"
    grade = grade_medcalc({"gold": gold}, sample)
    return "kept" if grade == "right" else grade


def build_base_chat(row: dict[str, Any], sample: dict[str, Any], suffix: str = ID_SUFFIX) -> dict[str, Any]:
    """``row`` with its reply replaced by the sample's text as written, under the id ``<row id><suffix>``."""
    reply = {"role": "assistant", "content": sample["text"].strip()}
    return {**row, "id": row["id"] + suffix, "messages": [*row["messages"][:2], reply]}


def build_base_rows(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    calculators: list[str],
    count: CountTokens,
    max_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The base-reply rows in the order of ``rows``, and the counts that explain them: the explanation rows and the
    cap per calculator, the verdict of every reply to a chosen note, the notes with no kept reply and the rows kept."""
    chosen_calculators = set(calculators)
    cap = Counter(row["calculator"] for row in rows)
    by_id = {row["id"]: row for row in rows if row["calculator"] in chosen_calculators}
    replies: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        if sample["id"] in by_id:
            replies.setdefault(sample["id"], []).append(sample)
    verdicts: Counter = Counter()
    kept: dict[str, dict[str, Any]] = {}
    for note_id, note_replies in replies.items():
        for sample in sorted(note_replies, key=lambda reply: int(reply["sample"])):
            verdict = resolve_verdict(sample, gold[note_id])
            if verdict == "kept" and count(build_base_chat(by_id[note_id], sample)["messages"], []) > max_length:
                verdict = f"row over {max_length} tokens"
            verdicts[verdict] += 1
            if verdict == "kept" and note_id not in kept:
                kept[note_id] = sample
    built: list[dict[str, Any]] = []
    taken: Counter = Counter()
    for row in rows:
        name = row["calculator"]
        if row["id"] in kept and taken[name] < cap[name]:
            built.append(build_base_chat(row, kept[row["id"]]))
            taken[name] += 1
    manifest = {
        "calculators": sorted(chosen_calculators),
        "explanation_rows": {name: cap[name] for name in sorted(chosen_calculators)},
        "notes_without_a_reply": sum(1 for note_id in by_id if note_id not in replies),
        "replies_graded": sum(verdicts.values()),
        "verdicts": dict(sorted(verdicts.items())),
        "notes_without_a_kept_reply": sum(1 for note_id in by_id if note_id not in kept),
        "rows": len(built),
        "rows_by_calculator": {name: taken[name] for name in sorted(chosen_calculators)},
    }
    return built, manifest


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="The explanation rows the model trains on (jsonl)")
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--samples", type=Path, required=True, help="samples.jsonl written by sample_own_vllm.py")
    parser.add_argument("--calculators", type=Path, required=True, help="JSON list of calculator names")
    parser.add_argument("--recipe", type=Path, required=True, help="SFT recipe: its model counts tokens, max_length")
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    rows = [row for row in _read_lines(args.rows) if row["id"].startswith("medcalc-train-")]
    gold = {f"medcalc-train-{row['Row Number']}": test_item(row)["gold"] for row in load_csv(args.train)}
    built, manifest = build_base_rows(
        rows,
        gold,
        _read_lines(args.samples),
        json.loads(args.calculators.read_text(encoding="utf-8")),
        build_token_counter(recipe["model_name_or_path"]),
        recipe["max_length"],
    )
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in built)
    manifest["rows_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    manifest["samples_sha256"] = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text(text, encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
