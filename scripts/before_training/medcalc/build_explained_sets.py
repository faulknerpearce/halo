#!/usr/bin/env python
"""Builds the wrong-answer copies of the MedCalc rows whose reply is the written explanation, then the answer JSON.

The rows file holds ``clean``: each reply is the dataset's worked explanation, a newline, and ``{"answer": ...}``.
``wrong15`` and ``wrong30`` replace that share of each calculator's answers (``training_set_tables.wrong_picks``) in the
JSON and in the explanation's last sentence, the one that states the answer, so a damaged row says one wrong answer
twice. A row whose last sentence does not hold its answer as one standalone number is refused.

    python -m scripts.before_training.medcalc.build_explained_sets --train <train_data.csv> --rows <clean.jsonl> \
        --out <dir>
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from scripts.before_training.medcalc.build_label_noise_sets import replace_final_answer
from scripts.before_training.medcalc.build_training_sets import source_rows, write_manifest, write_sets
from scripts.before_training.medcalc.draw_items import load_csv
from scripts.environments.inference.medcalc_grade import locate_last_json

# A number that is not part of a word, an identifier such as CHA2DS2-VASc or CURB-65, or a longer number.
NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z]-)\d+(?:\.\d+)?(?![\w])")
SENTENCE_START = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def find_answer_in_last_sentence(explanation: str, answer: str) -> re.Match[str] | None:
    """The one standalone number in the explanation's last sentence equal to ``answer``, or ``None`` when there is
    none or more than one. Match offsets are relative to ``explanation``."""
    text = explanation.rstrip()
    line_start = text.rfind("\n") + 1
    breaks = list(SENTENCE_START.finditer(text[line_start:]))
    sentence_start = line_start + (breaks[-1].end() if breaks else 0)
    matches = [m for m in NUMBER.finditer(text, sentence_start) if float(m.group()) == float(answer)]
    return matches[0] if len(matches) == 1 else None


def replace_explained_answer(text: str, answer: str, label: str) -> str:
    """``text`` (an explanation, a newline and its answer JSON) with ``answer`` replaced by ``label`` in the JSON and in
    the explanation's last sentence; nothing else changes. Raises when the sentence does not state it once."""
    found = locate_last_json(text, "answer")
    if found is None:
        raise ValueError("the reply holds no answer object to replace")
    start = found[1]
    explanation = text[:start]
    match = find_answer_in_last_sentence(explanation, answer)
    if match is None:
        raise ValueError(
            f"the explanation's last sentence does not state {answer} once: {explanation.strip()[-120:]!r}"
        )
    edited = explanation[: match.start()] + label + explanation[match.end() :]
    return replace_final_answer(edited + text[start:], label)


def build_explained_chats(chats: list[dict[str, Any]], answers: list[str], golds: list[str]) -> list[dict[str, Any]]:
    """Each chat with its reply's answer changed from the row's gold answer to ``answers``' where they differ."""
    rows = []
    for chat, answer, gold in zip(chats, answers, golds, strict=True):
        if answer == gold:
            rows.append(chat)
            continue
        reply = {
            **chat["messages"][-1],
            "content": replace_explained_answer(chat["messages"][-1]["content"], gold, answer),
        }
        rows.append({**chat, "messages": [*chat["messages"][:-1], reply]})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="MedCalc-Bench Verified train_data.csv")
    parser.add_argument("--rows", type=Path, required=True, help="the clean rows file: explanation, then answer JSON")
    parser.add_argument("--out", type=Path, required=True, help="Folder outside the repository")
    args = parser.parse_args(argv)
    chats = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = source_rows(load_csv(args.train), chats)
    golds = [row["Ground Truth Answer"] for row in rows]
    for chat, gold in zip(chats, golds, strict=True):
        found = locate_last_json(chat["messages"][-1]["content"], "answer")
        if found is None or float(found[0]) != float(gold):
            raise ValueError(f"{chat['id']} does not end with its gold answer {gold}")
    manifest = write_sets(args.out, rows, lambda answers: build_explained_chats(chats, answers, golds))
    write_manifest(args.out, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
