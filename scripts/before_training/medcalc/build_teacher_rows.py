#!/usr/bin/env python
"""Replaces the MedCalc explanation rows of a training set with a teacher's replies. A note's row becomes up to
``--per_note`` rows, one per teacher reply that ended its turn, has no thinking, is right against the note's gold
limits, does not correct itself mid-answer and fits the recipe's ``max_length`` as a row, shortest first; where no reply
qualifies, and for every calculator named in ``--skip``, the row keeps its dataset explanation. Rows that are not MedCalc
notes (replay rows) pass through. A teacher row keeps the note row's fields and takes the id ``<note id>-teacher<sample>``.
With ``--hint_samples`` the notes that still hold their dataset explanation take up to ``--per_note`` rows from replies
written with the gold answer in the prompt, under the same checks and a style gate (an opening, a length range read from
the teacher rows); such a row takes the id ``<note id>-hint<sample>`` and keeps the plain prompt. With ``--restore`` every
note of the calculators it names goes back to its dataset explanation after the other steps, and ``--restored_hint_samples``
gives those notes hint rows again from replies held to the word range of ``--restored_hint_rules``, one rule per calculator.

    python -m scripts.before_training.medcalc.build_teacher_rows --rows rows.jsonl --train train_data.csv \
        --samples teacher_samples.jsonl --skip skip.json --recipe recipe.yaml --out folder [--hint_samples hint.jsonl] [--restore restore.json]
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from scripts.before_training.medcalc.build_base_mix_rows import build_base_chat, resolve_verdict
from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.medcalc_prompts import test_item
from scripts.before_training.medcalc.token_counts import CountTokens, build_token_counter

ID_SUFFIX = "-teacher"  # followed by the sample number
HINT_SUFFIX = "-hint"
NOTE_PREFIX = "medcalc-train-"
NOTE_ID = re.compile(rf"{NOTE_PREFIX}\d+")
# A reply that revises itself mid-answer teaches a messy style.
SELF_CORRECTION = re.compile(
    r"\b(actually|correction|wait[,.!]|let me (re|double|recheck|recompute|redo)|oops|i made (a|an) (error|mistake)"
    r"|hmm|on second thought|rechecking|recalculat)",
    re.IGNORECASE,
)
# A reply written with the gold answer and explanation in its prompt must not say so. The clinical senses of the word
# (a reference range, limit or value) stay allowed.
REFERENCE_SENSES = (
    r"(?!\s+(range|ranges|value|values|interval|intervals|limit|limits|standard|standards|point|points)\b)"
)
MENTIONS_REFERENCE = re.compile(
    "|".join(
        [
            r"\b(reference|gold|given|provided)\s+(answer|explanation|solution)\b",
            r"\banswer\s+(is|was|has been|being)\s+(given|provided)\b",
            r"\b(provided|given)\s+(reference|explanation)\b",
            r"\b(was|were|been)\s+(given|provided)\s+(with\s+)?(the|an?|this)\s+(answer|reference|explanation|solution)\b",
            r"\b(the|this|that|a|my|your)\s+reference\b" + REFERENCE_SENSES,
            r"^\W*reference\b" + REFERENCE_SENSES,
        ]
    ),
    re.IGNORECASE | re.MULTILINE,
)


# The opening of Flash's unprompted replies: 91.4% of the registered teacher rows open with one of these.
FLASH_OPENING = re.compile(r"\s*(Let['’]s|We need)")
# A hint reply's words must lie between these quantiles of the teacher rows' words, for the reply's calculator.
HINT_LENGTH_QUANTILES = (0.05, 0.95)
# A calculator whose hint replies pass the gate less often than this keeps its dataset rows.
MIN_PASS_RATE = 0.30


def resolve_teacher_verdict(sample: dict[str, Any], gold: dict[str, str]) -> str:
    """``kept``, or why the teacher's reply is not a training row."""
    verdict = resolve_verdict(sample, gold)
    if verdict == "kept" and SELF_CORRECTION.search(sample["text"]):
        return "self-correcting"
    if verdict == "kept" and MENTIONS_REFERENCE.search(sample["text"]):
        return "mentions the reference"
    return verdict


def resolve_hint_verdict(sample: dict[str, Any], gold: dict[str, str], low: int, high: int) -> str:
    """``kept``, or why a reply written with the gold answer in its prompt is not a training row: the teacher's verdicts,
    then the opening and the length (``low`` to ``high`` words) of the style gate."""
    verdict = resolve_teacher_verdict(sample, gold)
    if verdict != "kept":
        return verdict
    if not FLASH_OPENING.match(sample["text"]):
        return "opening"
    return "kept" if low <= len(sample["text"].split()) <= high else "length"


def count_words(rows: list[dict[str, Any]]) -> int:
    """The words of the MedCalc note rows' messages: the size that training time follows."""
    return sum(
        len(message["content"].split())
        for row in rows
        if row["id"].startswith(NOTE_PREFIX)
        for message in row["messages"]
    )


def _word_range(words: list[int]) -> tuple[int, int]:
    ordered = sorted(words)
    low, high = HINT_LENGTH_QUANTILES
    return ordered[int(low * len(ordered))], ordered[int(high * len(ordered))]


def hint_length_ranges(rows: list[dict[str, Any]]) -> tuple[dict[str, tuple[int, int]], tuple[int, int]]:
    """The word range of the teacher rows (ids with ``-teacher``) of each calculator that has any, and the range of all of them."""
    by_calculator: dict[str, list[int]] = {}
    for row in rows:
        if ID_SUFFIX in row["id"]:
            by_calculator.setdefault(row["calculator"], []).append(len(row["messages"][2]["content"].split()))
    everything = [words for counts in by_calculator.values() for words in counts]
    return {name: _word_range(counts) for name, counts in by_calculator.items()}, _word_range(everything)


def build_teacher_rows(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    skip: set[str],
    count: CountTokens,
    max_length: int,
    per_note: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``rows`` with the teacher's replies in place of the dataset explanations where they qualify, and the counts that
    explain the swap: the verdict of every reply, and per calculator the rows replaced and kept."""
    candidates = {row["id"] for row in rows if row["id"].startswith(NOTE_PREFIX) and row["calculator"] not in skip}
    by_id = {row["id"]: row for row in rows}
    replies: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        if sample["id"] in candidates:
            replies.setdefault(sample["id"], []).append(sample)
    verdicts: Counter = Counter()
    chosen: dict[str, list[dict[str, Any]]] = {}
    for note_id, note_replies in replies.items():
        qualifying = []
        for sample in sorted(note_replies, key=lambda reply: int(reply["sample"])):
            verdict = resolve_teacher_verdict(sample, gold[note_id])
            if verdict == "kept" and count(build_base_chat(by_id[note_id], sample)["messages"], []) > max_length:
                verdict = f"row over {max_length} tokens"
            verdicts[verdict] += 1
            if verdict == "kept":
                qualifying.append(sample)
        if qualifying:
            chosen[note_id] = sorted(qualifying, key=lambda reply: (reply["tokens"], int(reply["sample"])))[:per_note]
    built: list[dict[str, Any]] = []
    for row in rows:
        if row["id"] in chosen:
            built.extend(
                build_base_chat(row, sample, f"{ID_SUFFIX}{sample['sample']}") for sample in chosen[row["id"]]
            )
        else:
            built.append(row)
    replaced, kept, teacher_rows = Counter(), Counter(), Counter()
    for row in rows:
        if row["id"].startswith(NOTE_PREFIX):
            (replaced if row["id"] in chosen else kept)[row["calculator"]] += 1
            teacher_rows[row["calculator"]] += len(chosen.get(row["id"], []))
    teacher_words = [len(sample["text"].split()) for samples_of in chosen.values() for sample in samples_of]
    dataset_words = [len(by_id[note_id]["messages"][2]["content"].split()) for note_id in chosen]
    manifest = {
        "skipped_calculators": sorted(skip),
        "per_note": per_note,
        "rows": len(built),
        "rows_by_calculator": dict(
            sorted(Counter(row["calculator"] for row in built if row["id"].startswith(NOTE_PREFIX)).items())
        ),
        "replay_rows": sum(not row["id"].startswith(NOTE_PREFIX) for row in built),
        "teacher_rows": sum(teacher_rows.values()),
        "teacher_rows_by_calculator": dict(sorted(teacher_rows.items())),
        "notes_with_two_teacher_rows": sum(1 for samples_of in chosen.values() if len(samples_of) == 2),
        "medcalc_words_before": count_words(rows),
        "medcalc_words_after": count_words(built),
        "notes_replaced": sum(replaced.values()),
        "notes_kept_as_dataset_explanation": sum(kept.values()),
        "replaced_by_calculator": dict(sorted(replaced.items())),
        "kept_by_calculator": dict(sorted(kept.items())),
        "replies_graded": sum(verdicts.values()),
        "verdicts": dict(sorted(verdicts.items())),
        "median_words_teacher": statistics.median(teacher_words) if teacher_words else None,
        "median_words_dataset_explanation_of_the_same_notes": statistics.median(dataset_words)
        if dataset_words
        else None,
    }
    return built, manifest


def grade_hint_replies(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    hint_samples: list[dict[str, Any]],
    count: CountTokens | None,
    max_length: int,
    length_ranges: dict[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[dict[str, Any], str]]]]:
    """The MedCalc rows of ``rows`` that still hold their dataset explanation, by id, and for each the verdict of every
    hint reply to it, in sample order; ``count`` None leaves out the check of the row's token length. ``length_ranges``
    sets the word range of the calculators it names in place of the range of their teacher rows."""
    ranges, default_range = hint_length_ranges(rows)
    ranges = {**ranges, **(length_ranges or {})}
    dataset_rows = {row["id"]: row for row in rows if row["id"].startswith(NOTE_PREFIX) and ID_SUFFIX not in row["id"]}
    graded: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for sample in sorted(hint_samples, key=lambda reply: (reply["id"], int(reply["sample"]))):
        if not sample.get("gold_hint") or sample["id"] not in dataset_rows:
            continue
        row = dataset_rows[sample["id"]]
        low, high = ranges.get(row["calculator"], default_range)
        verdict = resolve_hint_verdict(sample, gold[row["id"]], low, high)
        if (
            verdict == "kept"
            and count is not None
            and count(build_base_chat(row, sample)["messages"], []) > max_length
        ):
            verdict = f"row over {max_length} tokens"
        graded.setdefault(row["id"], []).append((sample, verdict))
    return dataset_rows, graded


def add_hint_rows(
    rows: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    hint_samples: list[dict[str, Any]],
    count: CountTokens,
    max_length: int,
    per_note: int,
    length_ranges: dict[str, tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``rows`` with up to ``per_note`` hint rows in place of each MedCalc row that still holds its dataset explanation,
    and the gate's counts: the verdict of every reply, per rule and per calculator. A calculator whose replies pass the
    gate less than ``MIN_PASS_RATE`` of the time keeps its dataset rows. A hint row keeps the plain prompt. A calculator
    in ``length_ranges`` is held to that word range in place of its teacher rows' range."""
    ranges, default_range = hint_length_ranges(rows)
    ranges = {**ranges, **(length_ranges or {})}
    dataset_rows, graded = grade_hint_replies(rows, gold, hint_samples, count, max_length, length_ranges)
    verdicts_by_calculator: dict[str, Counter] = {}
    for note_id, note_verdicts in graded.items():
        verdicts_by_calculator.setdefault(dataset_rows[note_id]["calculator"], Counter()).update(
            verdict for _, verdict in note_verdicts
        )
    pass_rate = {name: counts["kept"] / sum(counts.values()) for name, counts in verdicts_by_calculator.items()}
    withheld = sorted(name for name, rate in pass_rate.items() if rate < MIN_PASS_RATE)
    chosen: dict[str, list[dict[str, Any]]] = {}
    for note_id, note_verdicts in graded.items():
        qualifying = [sample for sample, verdict in note_verdicts if verdict == "kept"]
        if qualifying and dataset_rows[note_id]["calculator"] not in withheld:
            chosen[note_id] = sorted(qualifying, key=lambda reply: (reply["tokens"], int(reply["sample"])))[:per_note]
    built: list[dict[str, Any]] = []
    for row in rows:
        if row["id"] in chosen:
            built.extend(
                build_base_chat(row, sample, f"{HINT_SUFFIX}{sample['sample']}") for sample in chosen[row["id"]]
            )
        else:
            built.append(row)
    verdicts = sum(verdicts_by_calculator.values(), Counter())
    offered, covered = Counter(), Counter()
    for note_id, row in dataset_rows.items():
        offered[row["calculator"]] += 1
        covered[row["calculator"]] += any(verdict == "kept" for _, verdict in graded.get(note_id, []))
    hint_rows = Counter(row["calculator"] for row in built if HINT_SUFFIX in row["id"])
    manifest = {
        "length_ranges": {name: list(bounds) for name, bounds in sorted(ranges.items())},
        "length_range_without_own": list(default_range),
        "min_pass_rate": MIN_PASS_RATE,
        "calculators_withheld_for_pass_rate": withheld,
        "notes_offered": len(dataset_rows),
        "notes_with_hint_replies": len(graded),
        "notes_with_a_passing_reply": sum(covered.values()),
        "notes_with_a_passing_reply_by_calculator": {
            name: f"{covered[name]} of {offered[name]}" for name in sorted(offered)
        },
        "replies_graded": sum(verdicts.values()),
        "verdicts": dict(sorted(verdicts.items())),
        "verdicts_by_calculator": {
            name: dict(sorted(counts.items())) for name, counts in sorted(verdicts_by_calculator.items())
        },
        "pass_rate_by_calculator": {name: round(rate, 3) for name, rate in sorted(pass_rate.items())},
        "hint_rows": sum(hint_rows.values()),
        "hint_rows_by_calculator": dict(sorted(hint_rows.items())),
        "notes_with_hint_rows": len(chosen),
        "notes_kept_as_dataset_explanation": len(dataset_rows) - len(chosen),
        "rows": len(built),
        "rows_by_calculator": dict(
            sorted(Counter(row["calculator"] for row in built if row["id"].startswith(NOTE_PREFIX)).items())
        ),
        "medcalc_words_after": count_words(built),
    }
    return built, manifest


def restore_dataset_rows(
    built: list[dict[str, Any]], source: list[dict[str, Any]], calculators: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``built`` with every note of ``calculators`` back on its row of ``source``, the dataset explanation: the note's
    teacher and hint rows are dropped and its source row takes the place of the first of them."""
    original = {row["id"]: row for row in source}
    restored: set[str] = set()
    rows: list[dict[str, Any]] = []
    for row in built:
        note = NOTE_ID.match(row["id"])
        if note is None or row.get("calculator") not in calculators:
            rows.append(row)
        elif note[0] not in restored:
            restored.add(note[0])
            rows.append(original[note[0]])
    by_calculator = Counter(original[note]["calculator"] for note in restored)
    manifest = {
        "calculators": sorted(calculators),
        "notes_restored": len(restored),
        "notes_restored_by_calculator": dict(sorted(by_calculator.items())),
        "rows_dropped": len(built) - len(rows),
        "rows": len(rows),
        "rows_by_calculator": dict(
            sorted(Counter(row["calculator"] for row in rows if row["id"].startswith(NOTE_PREFIX)).items())
        ),
        "medcalc_words_after": count_words(rows),
    }
    return rows, manifest


class HintRule(NamedTuple):
    """The word range a hint reply to a restored calculator is held to, and the fewest of its notes that must take a
    hint row."""

    words: tuple[int, int]
    min_notes: int


def load_hint_rules(path: Path) -> dict[str, HintRule]:
    """The rules of a JSON object ``{calculator: {"words": [low, high], "min_notes": n}}``; raises ``ValueError`` on a
    rule that is not a word range with ``low <= high`` and a count of notes that is not negative."""
    rules: dict[str, HintRule] = {}
    for name, rule in json.loads(path.read_text(encoding="utf-8")).items():
        low, high = rule["words"]
        min_notes = rule["min_notes"]
        if not (isinstance(low, int) and isinstance(high, int) and 0 <= low <= high):
            raise ValueError(f"{name}: words must be two integers with 0 <= low <= high, got {rule['words']}")
        if not isinstance(min_notes, int) or min_notes < 0:
            raise ValueError(f"{name}: min_notes must be a non-negative integer, got {min_notes}")
        rules[name] = HintRule((low, high), min_notes)
    return rules


def add_restored_hint_rows(
    built: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    hint_samples: list[dict[str, Any]],
    count: CountTokens,
    max_length: int,
    per_note: int,
    rules: dict[str, HintRule],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``add_hint_rows`` for notes of the calculators in ``rules`` that were restored to their dataset explanation,
    each calculator's hint replies held to its own word range; raises when a calculator has fewer notes with a hint row
    than its ``min_notes``."""
    rows, manifest = add_hint_rows(
        built, gold, hint_samples, count, max_length, per_note, {name: rule.words for name, rule in rules.items()}
    )
    notes: dict[str, set[str]] = {name: set() for name in rules}
    for row in rows:
        note = NOTE_ID.match(row["id"])
        if note is not None and HINT_SUFFIX in row["id"] and row["calculator"] in notes:
            notes[row["calculator"]].add(note[0])
    manifest["notes_with_hint_rows_by_calculator"] = {name: len(found) for name, found in sorted(notes.items())}
    manifest["rules"] = {
        name: {"words": list(rule.words), "min_notes": rule.min_notes} for name, rule in sorted(rules.items())
    }
    for name, rule in rules.items():
        if len(notes[name]) < rule.min_notes:
            raise ValueError(
                f"{name}: {len(notes[name])} notes have a passing hint reply, fewer than {rule.min_notes}"
            )
    return rows, manifest


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _dump(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rows", type=Path, required=True, help="The training rows: MedCalc explanation rows and replay rows"
    )
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--samples", type=Path, required=True, help="The teacher's samples.jsonl")
    parser.add_argument(
        "--skip", type=Path, required=True, help="JSON list of calculators that keep their explanations"
    )
    parser.add_argument("--recipe", type=Path, required=True, help="SFT recipe: its model counts tokens, max_length")
    parser.add_argument("--per_note", type=int, default=2, help="Most teacher rows one note becomes")
    parser.add_argument(
        "--hint_samples",
        type=Path,
        help="Replies written with the gold answer in the prompt, for the notes that keep a dataset row",
    )
    parser.add_argument(
        "--restore",
        type=Path,
        help="JSON list of calculators whose notes go back to their dataset explanation after every other step",
    )
    parser.add_argument(
        "--restored_hint_samples",
        type=Path,
        help="Hint replies for the calculators of --restore, graded after the restore and held to --restored_hint_rules",
    )
    parser.add_argument(
        "--restored_hint_rules",
        type=Path,
        help="JSON object {calculator: {words: [low, high], min_notes: n}}: the word range a hint reply to the "
        "calculator is held to, and the fewest of its notes that must take a hint row (fewer ends the build with an error)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    if (args.restored_hint_samples is None) != (args.restored_hint_rules is None) or (
        args.restored_hint_samples is not None and args.restore is None
    ):
        parser.error("--restored_hint_samples and --restored_hint_rules go together, and need --restore")
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    gold = {f"{NOTE_PREFIX}{row['Row Number']}": test_item(row)["gold"] for row in load_csv(args.train)}
    count = build_token_counter(recipe["model_name_or_path"])
    built, manifest = build_teacher_rows(
        _read_lines(args.rows),
        gold,
        _read_lines(args.samples),
        set(json.loads(args.skip.read_text(encoding="utf-8"))),
        count,
        recipe["max_length"],
        args.per_note,
    )
    if args.hint_samples is not None:
        manifest["teacher_rows_sha256"] = hashlib.sha256(_dump(built).encode()).hexdigest()
        built, manifest["hint"] = add_hint_rows(
            built, gold, _read_lines(args.hint_samples), count, recipe["max_length"], args.per_note
        )
        manifest["hint_samples_sha256"] = hashlib.sha256(args.hint_samples.read_bytes()).hexdigest()
    if args.restore is not None:
        manifest["before_restore_rows_sha256"] = hashlib.sha256(_dump(built).encode()).hexdigest()
        built, manifest["restore"] = restore_dataset_rows(
            built, _read_lines(args.rows), set(json.loads(args.restore.read_text(encoding="utf-8")))
        )
        if args.restored_hint_samples is not None:
            rules = load_hint_rules(args.restored_hint_rules)
            unrestored = sorted(set(rules) - set(manifest["restore"]["calculators"]))
            if unrestored:
                raise ValueError(f"--restored_hint_rules names calculators that --restore does not: {unrestored}")
            built, manifest["restored_hint"] = add_restored_hint_rows(
                built,
                gold,
                _read_lines(args.restored_hint_samples),
                count,
                recipe["max_length"],
                args.per_note,
                rules,
            )
            manifest["restored_hint_samples_sha256"] = hashlib.sha256(
                args.restored_hint_samples.read_bytes()
            ).hexdigest()
    text = _dump(built)
    manifest["rows_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    manifest["source_rows_sha256"] = hashlib.sha256(args.rows.read_bytes()).hexdigest()
    manifest["samples_sha256"] = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text(text, encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
