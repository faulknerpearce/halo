"""The held-out MedCalc items of the risk and diagnosis calculators: the MedCalc-Bench Verified file read and a seeded
draw of each calculator's notes as eval items. It imports nothing beyond the shared prompt text, so the eval runs
in an image without the training environments' dependencies."""

import csv
import hashlib
from pathlib import Path
from typing import Any

from scripts.before_training.medcalc.medcalc_prompts import test_item

CATEGORIES = ("risk", "diagnosis")
ITEMS_PER_CALCULATOR = 10
SEED = 20261210


def load_csv(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(1 << 30)
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_items(test: list[dict[str, str]], per_calculator: int, seed: int) -> list[dict[str, Any]]:
    """Up to ``per_calculator`` test rows of each risk and diagnosis calculator, chosen by a seeded hash, as eval
    items in the screening's format."""
    chosen = []
    for calculator in sorted({row["Calculator Name"] for row in test if row["Category"] in CATEGORIES}):
        members = [row for row in test if row["Calculator Name"] == calculator]
        members.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['Row Number']}".encode()).digest())
        chosen.extend(members[:per_calculator])
    return [test_item(row) for row in chosen]
