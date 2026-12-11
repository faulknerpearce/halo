#!/usr/bin/env python
"""Samples a Qwen3.5 model's own replies to the MedCalc training notes with vLLM, in the Halo vLLM image, for training
on the replies it gets right. Each drawn note is answered ``--samples`` times: the row's system and user messages go
through the checkpoint's chat template with the thinking switch ``--thinking`` sets (off by default, as the eval's),
and every reply is written with its thinking, its text, the ``{"answer": ...}`` value the grader reads from it and that
object's character span in the text, its token count and whether it ended its turn before ``--max_new_tokens``. A reply's
seed comes from its row and sample number, so a rerun that answers only what is missing draws the same replies.

    python -m scripts.before_training.medcalc.sample_own_vllm --rows rows.jsonl --out samples.jsonl --samples 4
"""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from scripts.environments.inference.medcalc_grade import locate_last_json
from scripts.environments.inference.qwen_replies import REPLY_SEED, Reply, build_seed
from scripts.environments.inference.qwen_vllm import Generate, build_vllm_generate

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3.5-9B"
# vLLM schedules its own batches; a call this size only sets how often replies reach the file.
BATCH_SIZE = 1000
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 4096


def select_notes(rows: list[dict[str, Any]], notes: int | None, seed: int) -> list[dict[str, Any]]:
    """``notes`` rows drawn by calculator in proportion to its share of the rows (largest remainder), each calculator's
    in a seeded order; all rows when ``notes`` is unset."""
    if not notes or notes >= len(rows):
        return list(rows)
    by_calculator: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_calculator.setdefault(row["calculator"], []).append(row)
    shares = {name: notes * len(members) / len(rows) for name, members in by_calculator.items()}
    quotas = {name: int(share) for name, share in shares.items()}
    for name in sorted(shares, key=lambda name: (quotas[name] - shares[name], name))[: notes - sum(quotas.values())]:
        quotas[name] += 1
    chosen = []
    for name in sorted(by_calculator):
        members = sorted(by_calculator[name], key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
        chosen.extend(members[: quotas[name]])
    return chosen


def build_sample(row: dict[str, Any], sample: int, reply: Reply) -> dict[str, Any]:
    """One sample record. ``answer`` is the value the grader reads and ``answer_span`` the character span in ``text`` of
    the JSON object it comes from (both None when the reply has none)."""
    found = locate_last_json(reply.text, "answer")
    return {
        "id": row["id"],
        "sample": sample,
        "thinking": reply.thinking,
        "text": reply.text,
        "answer": None if found is None else found[0],
        "answer_span": None if found is None else [found[1], found[2]],
        "tokens": reply.tokens,
        "finished": reply.finished,
    }


def find_done(path: Path) -> set[tuple[str, int]]:
    """The (row id, sample) pairs ``path`` already holds."""
    if not path.exists():
        return set()
    records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {(record["id"], record["sample"]) for record in records}


def sample_replies(
    rows: list[dict[str, Any]],
    samples: int,
    generate: Generate,
    batch_size: int,
    out: Path,
    deadline_seconds: float | None = None,
) -> int:
    """Appends each row's missing samples to ``out`` and returns how many it wrote, so a stopped run keeps what it
    finished. No batch starts after ``deadline_seconds``."""
    started, written = time.monotonic(), 0
    done = find_done(out)
    with out.open("a", encoding="utf-8") as handle:
        for sample in range(1, samples + 1):
            todo = [row for row in rows if (row["id"], sample) not in done]
            for start in range(0, len(todo), batch_size):
                if deadline_seconds is not None and time.monotonic() - started > deadline_seconds:
                    logger.warning("Deadline reached with %d replies written; stopping.", written)
                    return written
                chunk = todo[start : start + batch_size]
                batch_started = time.monotonic()
                replies = generate(
                    [row["messages"][:2] for row in chunk], [build_seed(row["id"], sample) for row in chunk]
                )
                records = [build_sample(row, sample, reply) for row, reply in zip(chunk, replies, strict=True)]
                handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
                handle.flush()
                written += len(records)
                logger.info(
                    "Sample %d: %d replies in %.0f s, %d finished; %d written.",
                    sample,
                    len(records),
                    time.monotonic() - batch_started,
                    sum(record["finished"] for record in records),
                    written,
                )
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl written by build_answer_rows.py")
    parser.add_argument("--out", type=Path, required=True, help="samples.jsonl, appended to")
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS, help="The eval's token cap")
    parser.add_argument("--thinking", choices=("on", "off"), default="off", help="The chat template's thinking switch")
    parser.add_argument("--notes", type=int, help="Answer only this many notes, drawn by calculator in a seeded order")
    parser.add_argument("--samples", type=int, default=1, help="Replies per note")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Replies per generate call")
    parser.add_argument("--deadline_minutes", type=float, help="Start no batch after this long")
    parser.add_argument("--model", default=MODEL, help="Model to sample from: a Hub repo or a local path")
    parser.add_argument(
        "--max_model_len", type=int, default=MAX_MODEL_LEN, help="The engine's longest prompt plus reply"
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="Share of GPU memory vLLM may use")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from vllm import LLM  # noqa: PLC0415  # only the vLLM image carries vLLM

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    lines = args.rows.read_text(encoding="utf-8").splitlines()
    rows = select_notes([json.loads(line) for line in lines if line.strip()], args.notes, REPLY_SEED)
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=REPLY_SEED,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    generate = build_vllm_generate(llm, args.max_new_tokens, args.thinking == "on")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    deadline = None if args.deadline_minutes is None else args.deadline_minutes * 60
    return sample_replies(rows, args.samples, generate, args.batch_size, args.out, deadline)


if __name__ == "__main__":
    main()
