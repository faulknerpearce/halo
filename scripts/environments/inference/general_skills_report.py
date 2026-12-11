#!/usr/bin/env python
"""Compare a fine-tune with the base model on the general-skills benchmarks (Gate F): each benchmark's score per seed for
both, the drop in points, the drop allowed, and whether the fine-tune is inside it.

    python scripts/environments/inference/general_skills_report.py --base runs/base/report.json \\
        --tuned runs/tuned/report.json --output gate_f.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

ALLOWED_DROP_FLOOR = 3.0
SPREAD_MULTIPLE = 2.0
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def seed_spread(scores: list[float]) -> float:
    """Highest minus lowest score across seeds, in points; 0 when there is one seed or none."""
    return max(scores) - min(scores) if len(scores) > 1 else 0.0


def allowed_drop(base_scores: list[float]) -> float:
    """The larger of ``ALLOWED_DROP_FLOOR`` points and ``SPREAD_MULTIPLE`` times the base model's seed spread."""
    return max(ALLOWED_DROP_FLOOR, SPREAD_MULTIPLE * seed_spread(base_scores))


def paired_drop_interval(base: dict[str, float], tuned: dict[str, float]) -> tuple[float, float] | None:
    """The 95% bootstrap interval of the base-minus-tuned score drop, in points, over the items both scored; ``None``
    when they share no item. ``base`` and ``tuned`` map an item id to its mean score over seeds (0 to 1)."""
    shared = sorted(base.keys() & tuned.keys())
    if not shared:
        return None
    differences = [base[item] - tuned[item] for item in shared]
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(
        100 * statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(BOOTSTRAP_SAMPLES)
    )
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def compare(base: dict[str, Any], tuned: dict[str, Any]) -> dict[str, Any]:
    """One row per benchmark both reports hold, and ``passed`` when no row drops past its allowance.

    A report is ``{"benchmarks": {name: {"seed_scores": [points per seed], "item_scores": {id: mean over seeds}}}}``.
    A benchmark in only one report is an error, since a missing row would pass a drop it never measured."""
    if base["benchmarks"].keys() != tuned["benchmarks"].keys():
        only = sorted(base["benchmarks"].keys() ^ tuned["benchmarks"].keys())
        raise ValueError(f"the reports differ in benchmarks {only}; run both on the same benchmarks.")
    rows = {}
    for name, base_run in base["benchmarks"].items():
        tuned_run = tuned["benchmarks"][name]
        base_mean = statistics.fmean(base_run["seed_scores"])
        tuned_mean = statistics.fmean(tuned_run["seed_scores"])
        allowed = allowed_drop(base_run["seed_scores"])
        drop = base_mean - tuned_mean
        rows[name] = {
            "base": round(base_mean, 2),
            "tuned": round(tuned_mean, 2),
            "drop": round(drop, 2),
            "allowed_drop": round(allowed, 2),
            "base_seeds": len(base_run["seed_scores"]),
            "tuned_seeds": len(tuned_run["seed_scores"]),
            "drop_interval": paired_drop_interval(base_run["item_scores"], tuned_run["item_scores"]),
            "within_allowed": drop <= allowed,
        }
    return {"benchmarks": rows, "passed": all(row["within_allowed"] for row in rows.values())}


def format_table(result: dict[str, Any]) -> str:
    lines = [
        f"{'benchmark':14s} {'base':>7s} {'tuned':>7s} {'drop':>7s} {'allowed':>8s}  {'95% interval':>16s}  status"
    ]
    for name, row in result["benchmarks"].items():
        low, high = row["drop_interval"] or (float("nan"), float("nan"))
        status = "ok" if row["within_allowed"] else "DROP"
        lines.append(
            f"{name:14s} {row['base']:7.2f} {row['tuned']:7.2f} {row['drop']:7.2f} {row['allowed_drop']:8.2f}  "
            f"[{low:6.2f}, {high:6.2f}]  {status}"
        )
    lines.append(
        "Gate F: " + ("no drop past its allowance" if result["passed"] else "a benchmark dropped past its allowance")
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="report.json of the base model")
    parser.add_argument("--tuned", type=Path, required=True, help="report.json of the fine-tune")
    parser.add_argument("--output", type=Path, help="Where to write the comparison as JSON")
    args = parser.parse_args(argv)
    result = compare(json.loads(args.base.read_text("utf-8")), json.loads(args.tuned.read_text("utf-8")))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(format_table(result))
    return result


if __name__ == "__main__":
    main()
