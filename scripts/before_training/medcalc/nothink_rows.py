#!/usr/bin/env python
"""Turns MedCalc answer rows (the worked explanation as the reply's reasoning, the answer JSON as its content) into
rows for a model that answers with thinking off: the reply is one message whose content is the explanation, a newline
and the answer JSON, with no reasoning. The chat template renders such a reply as ``<think>\\n\\n</think>\\n\\n{content}``,
where the generation prompt with thinking off ends, so a row trains the text the eval samples.

    python -m scripts.before_training.medcalc.nothink_rows --rows rows.jsonl --out folder --name clean
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.environments.inference.medcalc_grade import last_json


def build_nothink_row(row: dict[str, Any]) -> dict[str, Any]:
    """``row`` with its reply as one content message: the explanation, a newline, then the answer JSON."""
    system, user, reply = row["messages"]
    explanation = reply.get("reasoning_content", "").strip()
    if not explanation:
        raise ValueError(f"{row['id']}: the reply has no explanation to write")
    answer = last_json(reply["content"], "answer")
    if answer is None:
        raise ValueError(f"{row['id']}: the reply holds no answer JSON")
    return {**row, "messages": [system, user, {"role": "assistant", "content": f"{explanation}\n{reply['content']}"}]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl of answer rows")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the rows and their manifest")
    parser.add_argument("--name", default="clean", help="File name of the rows: <name>.jsonl")
    args = parser.parse_args(argv)
    lines = args.rows.read_text(encoding="utf-8").splitlines()
    rows = [build_nothink_row(json.loads(line)) for line in lines if line.strip()]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "source_rows_sha256": hashlib.sha256(args.rows.read_bytes()).hexdigest(),
        "rows": len(rows),
        "rows_by_calculator": dict(sorted(Counter(row["calculator"] for row in rows).items())),
        "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (args.out / f"{args.name}-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
