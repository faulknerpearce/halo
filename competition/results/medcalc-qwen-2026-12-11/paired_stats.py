#!/usr/bin/env python
"""Paired statistics for the Qwen3.5-9B MedCalc runs from their saved replies: the same 150 items and 3 sampling seeds
for every run. A reply counts as right at a cap when the grader marks it right and it used at most that many tokens.

Per comparison, cap and item group: the accuracy of each run, a McNemar test on the pooled item-by-seed pairs (exact
binomial on the pairs where exactly one run is right), a sign test on the items' mean differences, and a bootstrap 95%
interval of the accuracy difference that resamples items, each with its three replies, not replies.

    PYTHONPATH=../../.. python paired_stats.py --runs <dir of run folders> --out numbers.json
"""

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path

from scripts.environments.inference.medcalc_grade import grade_medcalc

RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261211
CAPS = (2048, 4096)
GROUPS = ("all", "risk", "diagnosis")
COMPARISONS = (("runC-epoch2", "base"), ("run1-epoch2", "base"), ("runC-epoch2", "run1-epoch2"))
# The predicted order of the damaged sets, each step the higher-ranked set first.
STEPS = (("runC-epoch2", "wrong15-epoch2"), ("wrong15-epoch2", "wrong30-epoch2"), ("runC-epoch2", "wrong30-epoch2"))
EXTRA_RUNS = ("runC-seed43-epoch2", "fresh-base", "fresh-runC-epoch2", "fresh-runC-seed43-epoch2")
REPLAY_RUN = "runC-replay-epoch2"
FRESH_REPLAY_RUN = "fresh-runC-replay-epoch2"
RANKED_CALCULATORS = ("CHA2DS2-VASc", "HEART", "SIRS", "Wells' Criteria for Pulmonary Embolism")


def load_run(folder: Path) -> dict[str, dict]:
    """The folder's items and, per sampling seed, each item's reply."""
    inner = next(path for path in folder.iterdir() if path.is_dir())
    items = [json.loads(line) for line in (inner / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    replies = {}
    for path in sorted((inner / "replies").glob("seed*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        replies[path.stem] = {r["id"]: r for r in map(json.loads, lines)}
    return {"items": items, "replies": replies}


def build_outcomes(run: dict, cap: int) -> dict[str, list[int]]:
    """Per item id, 1 or 0 for each seed: right within ``cap`` tokens."""
    by_id = {item["id"]: item for item in run["items"]}
    return {
        item_id: [
            int(
                grade_medcalc(by_id[item_id], seed_replies[item_id]) == "right"
                and seed_replies[item_id]["tokens"] <= cap
            )
            for seed_replies in run["replies"].values()
        ]
        for item_id in by_id
    }


def resolve_exact_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial p of ``wins`` against ``losses`` under equal chances."""
    total = wins + losses
    if total == 0:
        return 1.0
    tail = sum(comb(total, k) for k in range(min(wins, losses) + 1)) / 2**total
    return min(1.0, 2 * tail)


def build_bootstrap(differences: list[float], rng: random.Random) -> tuple[float, float, float]:
    """The 2.5th and 97.5th percentiles of the mean of ``differences`` over item resamples, and the share of
    resamples whose mean is above zero."""
    count = len(differences)
    means = sorted(sum(differences[rng.randrange(count)] for _ in range(count)) / count for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1], sum(m > 0 for m in means) / RESAMPLES


def compare(new: dict[str, list[int]], old: dict[str, list[int]], ids: list[str], rng: random.Random) -> dict:
    """The comparison of ``new`` against ``old`` over the items ``ids``. The pair test needs the two runs to hold the
    same number of replies per item and is left out otherwise."""
    differences = [sum(new[i]) / len(new[i]) - sum(old[i]) / len(old[i]) for i in ids]
    item_wins = sum(d > 0 for d in differences)
    item_losses = sum(d < 0 for d in differences)
    low, high, above = build_bootstrap(differences, rng)
    result = {
        "items": len(ids),
        "accuracy_new": round(sum(sum(new[i]) / len(new[i]) for i in ids) / len(ids), 4),
        "accuracy_old": round(sum(sum(old[i]) / len(old[i]) for i in ids) / len(ids), 4),
        "difference": round(sum(differences) / len(differences), 4) + 0.0,
        "bootstrap_95": [round(low, 4) + 0.0, round(high, 4) + 0.0],
        "bootstrap_share_above_zero": round(above, 4),
        "items_new_better": item_wins,
        "items_old_better": item_losses,
        "item_sign_test_p": round(resolve_exact_p(item_wins, item_losses), 4),
    }
    if all(len(new[i]) == len(old[i]) for i in ids):
        pairs = [(a, b) for i in ids for a, b in zip(new[i], old[i], strict=True)]
        wins = sum(a and not b for a, b in pairs)
        losses = sum(b and not a for a, b in pairs)
        result.update(
            {
                "pairs": len(pairs),
                "pairs_only_new_right": wins,
                "pairs_only_old_right": losses,
                "mcnemar_exact_p": round(resolve_exact_p(wins, losses), 4),
            }
        )
    return result


def build_cap_split(new: dict, old: dict, cap: int) -> dict:
    """Over the item-by-seed pairs, how each run does where ``old`` ended its reply and where it ran to the limit."""
    by_id = {item["id"]: item for item in old["items"]}
    split = {"old_finished": [0, 0, 0], "old_capped": [0, 0, 0]}
    for seed, old_replies in old["replies"].items():
        for item_id, item in by_id.items():
            reply = old_replies[item_id]
            right_new = grade_medcalc(item, new["replies"][seed][item_id]) == "right"
            used_new = new["replies"][seed][item_id]["tokens"]
            row = split["old_finished" if reply["finished"] else "old_capped"]
            row[0] += 1
            row[1] += grade_medcalc(item, reply) == "right" and reply["tokens"] <= cap
            row[2] += right_new and used_new <= cap
    return {
        name: {"pairs": n, "old_right": old_right, "new_right": new_right}
        for name, (n, old_right, new_right) in split.items()
    }


def pool_replies(first: dict[str, list[int]], second: dict[str, list[int]]) -> dict[str, list[int]]:
    """Each item's outcomes from two training runs, side by side."""
    return {i: first[i] + second[i] for i in first}


def seed_accuracies(outcomes: dict[str, list[int]]) -> list[float]:
    """The accuracy of each sampling seed over the items."""
    return [round(sum(row[k] for row in outcomes.values()) / len(outcomes), 4) for k in range(3)]


def select_group(ids: list[str], group: str, group_of: dict[str, str]) -> list[str]:
    """The ids in ``group``, or all of them for ``all``."""
    return [i for i in ids if group == "all" or group_of[i] == group]


def build_extension(runs: dict[str, dict], rng: random.Random) -> dict:
    """Run C's second training seed, the fresh notes, and the pinned and fresh notes together."""
    pinned = [item["id"] for item in runs["base"]["items"]]
    fresh = [item["id"] for item in runs["fresh-base"]["items"]]
    group_of = {item["id"]: item["group"] for run in ("base", "fresh-base") for item in runs[run]["items"]}
    out: dict = {"comparisons": {}, "training_seeds": {}}
    for cap in CAPS:
        base = build_outcomes(runs["base"], cap)
        first = build_outcomes(runs["runC-epoch2"], cap)
        second = build_outcomes(runs["runC-seed43-epoch2"], cap)
        pooled = pool_replies(first, second)
        wrong15 = build_outcomes(runs["wrong15-epoch2"], cap)
        fresh_base = build_outcomes(runs["fresh-base"], cap)
        fresh_run = build_outcomes(runs["fresh-runC-epoch2"], cap)
        both = pinned + fresh
        out["training_seeds"][f"cap {cap}"] = {
            "seed42_accuracy_by_sampling_seed": seed_accuracies(first),
            "seed43_accuracy_by_sampling_seed": seed_accuracies(second),
            "seed42_accuracy": round(sum(map(sum, first.values())) / (3 * len(first)), 4),
            "seed43_accuracy": round(sum(map(sum, second.values())) / (3 * len(second)), 4),
        }
        for group in GROUPS:
            labelled = (
                (
                    "pooled training seeds 42 and 43 vs base | pinned",
                    pooled,
                    base,
                    select_group(pinned, group, group_of),
                ),
                ("training seed 43 vs base | pinned", second, base, select_group(pinned, group, group_of)),
                ("training seed 42 vs base | fresh", fresh_run, fresh_base, select_group(fresh, group, group_of)),
                (
                    "training seed 42 vs base | pinned and fresh",
                    {**first, **fresh_run},
                    {**base, **fresh_base},
                    select_group(both, group, group_of),
                ),
            )
            for label, new, old, ids in labelled:
                out["comparisons"][f"{label} | cap {cap} | {group}"] = compare(new, old, ids, rng)
        for label, new in (
            ("clean training seed 43 over wrong15", second),
            ("clean pooled over wrong15", pooled),
        ):
            out["comparisons"][f"{label} | cap {cap} | all"] = compare(new, wrong15, pinned, rng)
    return out


def build_fresh_pool(runs: dict[str, dict], rng: random.Random) -> dict:
    """Run C's second training seed on the fresh notes, and both training seeds pooled on the fresh notes and on the
    pinned and fresh notes together."""
    pinned = [item["id"] for item in runs["base"]["items"]]
    fresh = [item["id"] for item in runs["fresh-base"]["items"]]
    group_of = {item["id"]: item["group"] for run in ("base", "fresh-base") for item in runs[run]["items"]}
    out: dict = {"comparisons": {}, "training_seeds": {}}
    for cap in CAPS:
        base = build_outcomes(runs["base"], cap)
        pooled_pinned = pool_replies(
            build_outcomes(runs["runC-epoch2"], cap), build_outcomes(runs["runC-seed43-epoch2"], cap)
        )
        fresh_base = build_outcomes(runs["fresh-base"], cap)
        fresh_first = build_outcomes(runs["fresh-runC-epoch2"], cap)
        fresh_second = build_outcomes(runs["fresh-runC-seed43-epoch2"], cap)
        pooled_fresh = pool_replies(fresh_first, fresh_second)
        out["training_seeds"][f"fresh cap {cap}"] = {
            "seed42_accuracy": round(sum(map(sum, fresh_first.values())) / (3 * len(fresh_first)), 4),
            "seed43_accuracy": round(sum(map(sum, fresh_second.values())) / (3 * len(fresh_second)), 4),
            "seed43_accuracy_by_sampling_seed": seed_accuracies(fresh_second),
        }
        for group in GROUPS:
            labelled = (
                ("pooled training seeds 42 and 43 vs base | fresh", pooled_fresh, fresh_base, fresh),
                ("training seed 43 vs base | fresh", fresh_second, fresh_base, fresh),
                (
                    "pooled training seeds 42 and 43 vs base | pinned and fresh",
                    {**pooled_pinned, **pooled_fresh},
                    {**base, **fresh_base},
                    pinned + fresh,
                ),
                (
                    "training seed 43 vs base | pinned and fresh",
                    {**build_outcomes(runs["runC-seed43-epoch2"], cap), **fresh_second},
                    {**base, **fresh_base},
                    pinned + fresh,
                ),
            )
            for label, new, old, ids in labelled:
                out["comparisons"][f"{label} | cap {cap} | {group}"] = compare(
                    new, old, select_group(ids, group, group_of), rng
                )
    for cap in CAPS:
        first = build_outcomes(runs["fresh-runC-epoch2"], cap)
        second = build_outcomes(runs["fresh-runC-seed43-epoch2"], cap)
        out["comparisons"][f"training seed 43 vs training seed 42 | fresh | cap {cap} | all"] = compare(
            second, first, fresh, rng
        )
    return out


def build_replay_comparisons(runs: dict[str, dict], rng: random.Random) -> dict:
    """The run trained with replay rows against the base model and against run C, training seed 42, on the pinned
    notes, and against the base model on the fresh notes and on the pinned and fresh notes together."""
    pinned = [item["id"] for item in runs["base"]["items"]]
    fresh = [item["id"] for item in runs["fresh-base"]["items"]]
    group_of = {item["id"]: item["group"] for run in ("base", "fresh-base") for item in runs[run]["items"]}
    out = {}
    for old_name in ("base", "runC-epoch2"):
        for cap in CAPS:
            new = build_outcomes(runs[REPLAY_RUN], cap)
            old = build_outcomes(runs[old_name], cap)
            for group in GROUPS:
                out[f"{REPLAY_RUN} vs {old_name} | cap {cap} | {group}"] = compare(
                    new, old, select_group(pinned, group, group_of), rng
                )
    for cap in CAPS:
        pinned_new = build_outcomes(runs[REPLAY_RUN], cap)
        fresh_new = build_outcomes(runs[FRESH_REPLAY_RUN], cap)
        pinned_old = build_outcomes(runs["base"], cap)
        fresh_old = build_outcomes(runs["fresh-base"], cap)
        for group in GROUPS:
            out[f"{REPLAY_RUN} vs base | fresh | cap {cap} | {group}"] = compare(
                fresh_new, fresh_old, select_group(fresh, group, group_of), rng
            )
            out[f"{REPLAY_RUN} vs base | pinned and fresh | cap {cap} | {group}"] = compare(
                {**pinned_new, **fresh_new},
                {**pinned_old, **fresh_old},
                select_group(pinned + fresh, group, group_of),
                rng,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=Path, required=True, help="Folder with one folder per run: base, run1-epoch2, ..."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    names = sorted(
        {name for pair in (*COMPARISONS, *STEPS) for name in pair} | set(EXTRA_RUNS) | {REPLAY_RUN, FRESH_REPLAY_RUN}
    )
    runs = {name: load_run(args.runs / name) for name in names}
    reference = [item["id"] for item in runs["base"]["items"]]
    fresh = [item["id"] for item in runs["fresh-base"]["items"]]
    for name, run in runs.items():
        expected = fresh if name.startswith("fresh-") else reference
        if [item["id"] for item in run["items"]] != expected:
            raise ValueError(f"{name} answered different items from its group's first run")
    if set(fresh) & set(reference):
        raise ValueError("the fresh notes overlap the pinned notes")
    group_of = {item["id"]: item["group"] for item in runs["base"]["items"]}
    calculator_of = {item["id"]: item["calculator"] for item in runs["base"]["items"]}
    rng = random.Random(BOOTSTRAP_SEED)
    result: dict = {"resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED, "comparisons": {}}
    for new_name, old_name in COMPARISONS:
        for cap in CAPS:
            new = build_outcomes(runs[new_name], cap)
            old = build_outcomes(runs[old_name], cap)
            for group in GROUPS:
                ids = [i for i in reference if group == "all" or group_of[i] == group]
                result["comparisons"][f"{new_name} vs {old_name} | cap {cap} | {group}"] = compare(new, old, ids, rng)
    result["seed_accuracy"] = {}
    for new_name, old_name in STEPS:
        for cap in CAPS:
            new = build_outcomes(runs[new_name], cap)
            old = build_outcomes(runs[old_name], cap)
            for name, outcomes in ((new_name, new), (old_name, old)):
                per_seed = [sum(row[k] for row in outcomes.values()) / len(outcomes) for k in range(3)]
                result["seed_accuracy"][f"{name} | cap {cap}"] = {
                    "accuracy_by_seed": [round(a, 4) for a in per_seed],
                    "spread": round(max(per_seed) - min(per_seed), 4),
                }
            groups = [("all", reference)] + [
                (calculator, [i for i in reference if calculator_of[i].startswith(calculator)])
                for calculator in RANKED_CALCULATORS
            ]
            for group, ids in groups:
                result["comparisons"][f"{new_name} vs {old_name} | cap {cap} | {group}"] = compare(new, old, ids, rng)
    extension = build_extension(runs, rng)
    result["comparisons"].update(extension["comparisons"])
    result["training_seeds"] = extension["training_seeds"]
    fresh_pool = build_fresh_pool(runs, rng)
    result["comparisons"].update(fresh_pool["comparisons"])
    result["training_seeds"].update(fresh_pool["training_seeds"])
    result["comparisons"].update(build_replay_comparisons(runs, rng))
    result["cap_split_runC_epoch2_vs_base_cap_4096"] = build_cap_split(runs["runC-epoch2"], runs["base"], 4096)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
