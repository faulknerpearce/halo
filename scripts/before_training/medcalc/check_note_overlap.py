#!/usr/bin/env python
"""Reports, for every risk and diagnosis training note, how many of its 13-word sequences a test note shares, and which
training rows reach the contamination threshold (``note_overlap.THRESHOLD``). The row builder drops those rows; this report
shows what it dropped and what the 200-character prefix alone would have missed.

    python -m scripts.before_training.medcalc.check_note_overlap --train <train_data.csv> --test <test_data.csv> --out <report.json>
"""

import argparse
import json
import sys
from pathlib import Path

from scripts.before_training.medcalc.draw_items import CATEGORIES, load_csv
from scripts.before_training.medcalc.medcalc_prompts import note_key
from scripts.before_training.medcalc.note_overlap import GRAM_WORDS, THRESHOLD, index_test_notes, shared_sequences


def overlaps(train: list[dict[str, str]], test: list[dict[str, str]]) -> list[dict]:
    """One record per risk or diagnosis training row: how many of its sequences a test note shares, and with which test
    rows."""
    seen = index_test_notes(test)
    test_keys = {note_key(row) for row in test}
    records = []
    for row in train:
        if row["Category"] not in CATEGORIES:
            continue
        total, shared = shared_sequences(row, seen)
        records.append(
            {
                "row": row["Row Number"],
                "calculator": row["Calculator Name"],
                "sequences": total,
                "shared": len(shared),
                "share": len(shared) / total if total else 0.0,
                "test_rows": sorted({number for gram in shared for number in seen[gram]}),
                "prefix_match": note_key(row) in test_keys,
            }
        )
    return records


def summarize(records: list[dict]) -> dict:
    """Counts at the threshold and below it, and how many flagged rows the 200-character prefix also catches."""
    flagged = [r for r in records if r["share"] >= THRESHOLD]
    return {
        "gram_words": GRAM_WORDS,
        "threshold": THRESHOLD,
        "train_rows": len(records),
        "flagged": len(flagged),
        "flagged_by_prefix_too": sum(r["prefix_match"] for r in flagged),
        "flagged_not_by_prefix": [r["row"] for r in flagged if not r["prefix_match"]],
        "prefix_matches_below_threshold": [r["row"] for r in records if r["prefix_match"] and r["share"] < THRESHOLD],
        "sharing_something_below_threshold": sum(0 < r["share"] < THRESHOLD for r in records),
        "largest_share_below_threshold": max((r["share"] for r in records if r["share"] < THRESHOLD), default=0.0),
        "flagged_rows": flagged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--test", type=Path, required=True, help="MedCalc-Bench Verified test_data.csv")
    parser.add_argument("--out", type=Path, required=True, help="Report JSON to write")
    args = parser.parse_args(argv)
    summary = summarize(overlaps(load_csv(args.train), load_csv(args.test)))
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "flagged_rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
