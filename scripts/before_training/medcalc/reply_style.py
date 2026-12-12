#!/usr/bin/env python
"""The style a MedCalc reply opens in: the dataset's template, the base model's, or a teacher's step-by-step opening."""

import re
from typing import Literal

Style = Literal["dataset", "base", "flash"]

# The dataset's explanation rows open with the calculator's criteria ("... are listed below") or, for SOFA, with the patient.
DATASET_OPENING = re.compile(r"(listed|shown) below|^\s*The patient['’]s", re.IGNORECASE)
BASE_OPENING = re.compile(r"^\s*To (calculate|determine|compute|find|assess|evaluate)", re.IGNORECASE)


def classify_opening(text: str) -> Style:
    """``dataset`` when the first line is the dataset template, ``base`` when the reply opens "To calculate", else ``flash``."""
    lines = text.lstrip().split("\n", 1)
    if DATASET_OPENING.search(lines[0]):
        return "dataset"
    return "base" if BASE_OPENING.match(text) else "flash"
