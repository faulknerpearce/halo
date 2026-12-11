#!/usr/bin/env python
"""Wrong-answer copies of the MedCalc training rows, and the tables a data-quality check reads before training.

The rows are the MedCalc-Bench Verified risk and diagnosis rows that ``build_answer_rows.build_rows`` keeps. A copy
replaces a share of each calculator's answers with another answer of the same calculator, picked uniformly, and leaves
the row's explanation as written, so a wrong row's reasoning and its answer disagree. The 15% copy is the first half of
the 30% copy's picks with the same wrong answers, so the two copies differ only by rate.

Beside each set, one table per calculator with enough integer-answer rows: the note's entity values as flat columns (a
blank cell is a value the note did not give), then the answer as ``label``, always the last column, so a data-quality check reads it as the target. The first seed makes the sets the model trains
on; the others make extra copies for the spread of that check.
"""

import ast
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261205
COPY_SEEDS = (SEED, SEED + 1, SEED + 2)
WRONG_RATES = (0.15, 0.30)
MIN_TABLE_ROWS = 60
LABEL = "label"


def flatten(entities: str) -> dict[str, str]:
    """A row's entity values as flat cells: a [value, unit] pair becomes ``<name>`` and ``<name> unit``."""
    flat = {}
    for name, value in ast.literal_eval(entities).items():
        if isinstance(value, list) and len(value) == 2:
            flat[name], flat[f"{name} unit"] = str(value[0]), str(value[1])
        else:
            flat[name] = str(value)
    return flat


def wrong_picks(rows: list[dict[str, str]], seed: int = SEED) -> dict[str, list[tuple[str, str]]]:
    """Per calculator, the rows given a wrong answer at the highest rate, in pick order, with that answer.

    ``round(rate * n)`` rows of each calculator's ``n`` rows are drawn from a generator seeded by ``seed`` and
    the calculator's name, and each gets another gold answer of the calculator, uniformly. A lower rate takes a
    prefix of the same list.
    """
    by_calculator = defaultdict(list)
    for row in rows:
        by_calculator[row["Calculator Name"]].append(row)
    picks = {}
    for calculator, members in sorted(by_calculator.items()):
        rng = random.Random(f"{seed}-{calculator}")
        answers = sorted({row["Ground Truth Answer"] for row in members})
        chosen = rng.sample(members, round(max(WRONG_RATES) * len(members)))
        picks[calculator] = []
        for row in chosen:
            others = [answer for answer in answers if answer != row["Ground Truth Answer"]]
            if not others:
                raise ValueError(f"{calculator} has one gold answer, so no row of it can be given another")
            picks[calculator].append((row["Row Number"], rng.choice(others)))
    return picks


def answers_at(rows: list[dict[str, str]], rate: float, picks: dict[str, list[tuple[str, str]]]) -> list[str]:
    """Each row's answer in the copy with ``rate`` of its calculator's answers wrong (0 gives the gold answers)."""
    counts = {calculator: sum(row["Calculator Name"] == calculator for row in rows) for calculator in picks}
    wrong = {}
    for calculator, ordered in picks.items():
        wrong.update(ordered[: round(rate * counts[calculator])])
    return [wrong.get(row["Row Number"], row["Ground Truth Answer"]) for row in rows]


def table(rows: list[dict[str, str]], answers: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    """A table's columns and records: the entity columns sorted, then ``label``."""
    flat = [flatten(row["Relevant Entities"]) for row in rows]
    entity_columns = sorted({column for record in flat for column in record})
    records = [
        {**{column: record.get(column, "") for column in entity_columns}, LABEL: answer}
        for record, answer in zip(flat, answers, strict=True)
    ]
    return [*entity_columns, LABEL], records


def calculator_slug(calculator: str) -> str:
    """A file-name stem for a calculator: the alphanumerics of its name's first word, lowercase."""
    return "".join(c for c in calculator.split()[0].lower() if c.isalnum())


def tabled_calculators(rows: list[dict[str, str]]) -> list[str]:
    """The calculators with at least ``MIN_TABLE_ROWS`` rows, all integer answers: the label check's tables."""
    by_calculator = defaultdict(list)
    for row in rows:
        by_calculator[row["Calculator Name"]].append(row)
    names = sorted(
        name
        for name, members in by_calculator.items()
        if len(members) >= MIN_TABLE_ROWS and all(row["Output Type"] == "integer" for row in members)
    )
    slugs = [calculator_slug(name) for name in names]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"two calculators share a file-name stem: {slugs}")
    return names


def write_csv(path: Path, columns: list[str], records: list[dict[str, str]]) -> str:
    """Writes one table and returns its SHA-256."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_set_tables(
    directory: Path, rows: list[dict[str, str]], answers: list[str]
) -> dict[str, dict[str, int | str]]:
    """Writes a set's per-calculator tables into ``directory``; returns each file's rows and hash."""
    directory.mkdir(parents=True, exist_ok=True)
    written = {}
    for calculator in tabled_calculators(rows):
        picked = [i for i, row in enumerate(rows) if row["Calculator Name"] == calculator]
        columns, records = table([rows[i] for i in picked], [answers[i] for i in picked])
        name = f"{calculator_slug(calculator)}.csv"
        written[name] = {"rows": len(records), "sha256": write_csv(directory / name, columns, records)}
    return written
