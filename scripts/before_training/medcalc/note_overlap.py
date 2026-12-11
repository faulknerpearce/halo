"""Shared word sequences between a MedCalc note and the test notes: the leak check the training rows and the overlap
report both use. A note is contaminated when at least ``THRESHOLD`` of its 13-word sequences occur in some test note;
the sequences are lowercase word characters, so punctuation and spacing cannot hide a copy."""

import re
from collections import defaultdict

GRAM_WORDS = 13
THRESHOLD = 0.10


def grams(note: str) -> set[str]:
    """The note's word sequences of ``GRAM_WORDS`` words, lowercased."""
    words = re.findall(r"\w+", note.lower())
    return {" ".join(words[i : i + GRAM_WORDS]) for i in range(len(words) - GRAM_WORDS + 1)}


def index_test_notes(test: list[dict[str, str]]) -> dict[str, set[str]]:
    """Each test note's sequence mapped to the test rows that contain it."""
    seen = defaultdict(set)
    for row in test:
        for gram in grams(row["Patient Note"]):
            seen[gram].add(row["Row Number"])
    return seen


def shared_sequences(row: dict[str, str], seen: dict[str, set[str]]) -> tuple[int, list[str]]:
    """How many sequences the row's note has, and which of them a test note also has."""
    own = grams(row["Patient Note"])
    return len(own), [gram for gram in own if gram in seen]


def overlap_share(row: dict[str, str], seen: dict[str, set[str]]) -> float:
    """The share of the row's note sequences that a test note also has."""
    total, shared = shared_sequences(row, seen)
    return len(shared) / total if total else 0.0
