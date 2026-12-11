#!/usr/bin/env python
"""Builds the MedCalc training sets for the data-quality test, with the tables a data-quality check reads.

``clean`` is the rows ``build_answer_rows.py`` kept; ``wrong15`` and ``wrong30`` are the same rows with that share of
each calculator's answers replaced (``training_set_tables.py``). Each set is a chat file in the format of
``build_answer_rows.build_answer_chat``, with its tables under ``tables/<set>/``. Two more seeds give
``wrong15-seed2``, ``wrong15-seed3`` and the same at 30%: tables only, for the spread of that check.

    python -m scripts.before_training.medcalc.build_training_sets --train <train_data.csv> --rows <rows.jsonl> --out <dir>
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.before_training.medcalc.build_answer_rows import build_answer_chat
from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.training_set_tables import (
    COPY_SEEDS,
    SEED,
    WRONG_RATES,
    answers_at,
    write_set_tables,
    wrong_picks,
)

ROW_ID_PREFIX = "medcalc-train-"
CLEAN = "clean"


def set_name(rate: float, seed: int = SEED) -> str:
    """The set a share of wrong answers makes: ``clean`` at 0, else ``wrong<percent>``, with ``-seed<n>`` for the
    n-th copy seed after the first."""
    if rate == 0:
        return CLEAN
    name = f"wrong{round(rate * 100)}"
    return name if seed == SEED else f"{name}-seed{COPY_SEEDS.index(seed) + 1}"


def source_rows(train: list[dict[str, str]], kept: list[dict]) -> list[dict[str, str]]:
    """The CSV row behind each kept chat, in the chats' order."""
    by_number = {row["Row Number"]: row for row in train}
    return [by_number[chat["id"].removeprefix(ROW_ID_PREFIX)] for chat in kept]


def write_chats(path: Path, chats: list[dict]) -> str:
    """Writes one chat per line and returns the file's SHA-256."""
    text = "".join(json.dumps(chat, ensure_ascii=False) + "\n" for chat in chats)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def write_sets(
    out: Path, rows: list[dict[str, str]], build_chats: Callable[[list[str]], list[dict]]
) -> dict[str, Any]:
    """Writes ``clean``, ``wrong15`` and ``wrong30`` into ``out`` with each set's tables, and the tables of the extra
    seeds; returns the manifest. ``build_chats`` makes a set's chats from its rows' answers, in the rows' order."""
    out.mkdir(parents=True, exist_ok=True)
    labels = [row["Ground Truth Answer"] for row in rows]
    manifest: dict[str, Any] = {"seeds": list(COPY_SEEDS), "rows": len(rows), "sets": {}, "extra_seed_tables": {}}
    picks = wrong_picks(rows, SEED)
    for rate in (0, *WRONG_RATES):
        answers = answers_at(rows, rate, picks)
        chats = build_chats(answers)
        name = set_name(rate)
        manifest["sets"][name] = {
            "rate": rate,
            "wrong_answers": sum(answer != label for answer, label in zip(answers, labels, strict=True)),
            "rows": len(chats),
            "file": f"{name}.jsonl",
            "sha256": write_chats(out / f"{name}.jsonl", chats),
            "tables": write_set_tables(out / "tables" / name, rows, answers),
        }
    for seed in COPY_SEEDS[1:]:
        extra = wrong_picks(rows, seed)
        for rate in WRONG_RATES:
            name = set_name(rate, seed)
            manifest["extra_seed_tables"][name] = write_set_tables(
                out / "tables" / name, rows, answers_at(rows, rate, extra)
            )
    return manifest


def write_manifest(out: Path, manifest: dict[str, Any]) -> None:
    """Writes ``manifest.json`` into ``out`` and prints it."""
    text = json.dumps(manifest, indent=1) + "\n"
    (out / "manifest.json").write_text(text, encoding="utf-8")
    sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl written by build_answer_rows.py")
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    kept = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()]
    rows = source_rows(load_csv(args.train), kept)

    def build_chats(answers: list[str]) -> list[dict]:
        chats = [build_answer_chat(row, answer) for row, answer in zip(rows, answers, strict=True)]
        if answers == [row["Ground Truth Answer"] for row in rows] and chats != kept:
            raise ValueError("the clean chats differ from the rows file: the two builders have drifted apart")
        return chats

    write_manifest(args.out, write_sets(args.out, rows, build_chats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
