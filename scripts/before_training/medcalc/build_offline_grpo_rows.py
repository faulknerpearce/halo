#!/usr/bin/env python
"""Builds offline GRPO groups from a model's own MedCalc replies: one row per note, its sampled replies as the group.

A reply scores 1.0 when it ended its turn and the grader marks its answer right against the note's gold limits, and 0.0
otherwise (wrong, no answer or cut at the token cap), the verdict the label-noise sets keep a reply by. A note is a row
only when its replies hold both scores, since a group of one score carries no policy gradient. Each completion is the
reply as the assistant's content, so the chat template writes the empty think block of a thinking-off reply.

    python -m scripts.before_training.medcalc.build_offline_grpo_rows --train <train_data.csv> --rows <rows.jsonl> \
        --samples <samples.jsonl> --out <groups.jsonl>
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.before_training.medcalc.build_label_noise_sets import resolve_verdict
from scripts.before_training.medcalc.build_training_sets import source_rows, write_chats
from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.medcalc_prompts import test_item


def build_groups(
    chats: list[dict[str, Any]], gold: dict[str, dict[str, str]], samples: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], Counter]:
    """The rows of the notes whose replies hold both scores, in the chats' order with each group in sample order, and
    the count of notes by how many of their replies scored 1.0. A reply to a note outside ``chats`` is set aside."""
    by_note: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_note[sample["id"]].append(sample)
    rows = []
    right_counts: Counter = Counter()
    for chat in chats:
        replies = sorted(by_note.get(chat["id"], []), key=lambda sample: sample["sample"])
        if not replies:
            continue
        rewards = [1.0 if resolve_verdict(sample, gold[chat["id"]]) == "kept" else 0.0 for sample in replies]
        right_counts[int(sum(rewards))] += 1
        if 0 < sum(rewards) < len(rewards):
            rows.append(
                {
                    "id": chat["id"],
                    "calculator": chat["calculator"],
                    "category": chat["category"],
                    "prompt": chat["messages"][:2],
                    "completions": [[{"role": "assistant", "content": sample["text"].strip()}] for sample in replies],
                    "rewards": rewards,
                }
            )
    return rows, right_counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl written by build_answer_rows.py")
    parser.add_argument("--samples", type=Path, required=True, help="samples.jsonl written by sample_own_vllm.py")
    parser.add_argument("--out", type=Path, required=True, help="The groups file, outside the repository")
    args = parser.parse_args(argv)
    chats = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {
        chat["id"]: test_item(source)["gold"]
        for chat, source in zip(chats, source_rows(load_csv(args.train), chats), strict=True)
    }
    rows, right_counts = build_groups(chats, gold, samples)
    digest = write_chats(args.out, rows)
    summary = {
        "notes_by_right_replies": {str(right): right_counts[right] for right in sorted(right_counts)},
        "groups": len(rows),
        "completions": sum(len(row["completions"]) for row in rows),
        "groups_by_calculator": dict(sorted(Counter(row["calculator"] for row in rows).items())),
        "sha256": digest,
    }
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
