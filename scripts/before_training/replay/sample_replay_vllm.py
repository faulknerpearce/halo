#!/usr/bin/env python
"""Samples one reply of a Qwen3.5 model to each replay prompt with vLLM, in the Halo vLLM image. Each prompt, with its
tools when it has them, goes through the checkpoint's chat template with thinking off and the generation prompt; the
reply is drawn with the shared MedCalc sampling settings and a seed from the prompt's id, so a rerun that answers only
what is missing draws the same replies. Each record holds the rendered prompt, the reply as written up to its
end-of-turn token, its token count and whether it ended its turn before ``--max_new_tokens``.

    python -m scripts.before_training.replay.sample_replay_vllm --prompts prompts.jsonl --out samples.jsonl
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from scripts.environments.inference.qwen_replies import END_TURN, REPLY_SEED, build_sampling_kwargs, build_seed

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3.5-9B"
# vLLM schedules its own batches; a call this size only sets how often replies reach the file.
BATCH_SIZE = 1000
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 4096


def render_prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    """The row's messages and tools through the chat template, thinking off, ending in the generation prompt."""
    return tokenizer.apply_chat_template(
        row["messages"],
        tools=None if row["tools"] is None else json.loads(row["tools"]),
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def build_record(row: dict[str, Any], prompt: str, text: str, tokens: int, finished: bool) -> dict[str, Any]:
    """One sample record; ``reply`` is the text up to the end-of-turn marker, as the model wrote it."""
    return {
        "id": row["id"],
        "source": row["source"],
        "prompt": prompt,
        "reply": text.split(END_TURN)[0],
        "tokens": tokens,
        "finished": finished,
    }


def find_done(path: Path) -> set[str]:
    """The prompt ids ``path`` already holds."""
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def sample_replies(
    rows: list[dict[str, Any]], llm: Any, max_new_tokens: int, batch_size: int, out: Path, deadline: float | None
) -> int:
    """Appends a reply to every row ``out`` lacks and returns how many it wrote; no batch starts after ``deadline``
    seconds."""
    from vllm import SamplingParams  # noqa: PLC0415  # only the vLLM image carries vLLM

    tokenizer = llm.get_tokenizer()
    end_id = tokenizer.convert_tokens_to_ids(END_TURN)
    started, written = time.monotonic(), 0
    done = find_done(out)
    todo = [row for row in rows if row["id"] not in done]
    with out.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), batch_size):
            if deadline is not None and time.monotonic() - started > deadline:
                logger.warning("Deadline reached with %d replies written; stopping.", written)
                break
            chunk = todo[start : start + batch_size]
            prompts = [render_prompt(tokenizer, row) for row in chunk]
            params = [
                SamplingParams(**build_sampling_kwargs(max_new_tokens, build_seed(row["id"], 1), end_id))
                for row in chunk
            ]
            outputs = llm.generate(prompts, params, use_tqdm=False)
            records = [
                build_record(
                    row,
                    prompt,
                    output.outputs[0].text,
                    len(output.outputs[0].token_ids),
                    output.outputs[0].finish_reason == "stop",
                )
                for row, prompt, output in zip(chunk, prompts, outputs, strict=True)
            ]
            handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
            handle.flush()
            written += len(records)
            logger.info(
                "%d replies, %d finished, %d tokens; %d written.",
                len(records),
                sum(record["finished"] for record in records),
                sum(record["tokens"] for record in records),
                written,
            )
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=Path, required=True, help="prompts.jsonl written by build_replay_prompts.py")
    parser.add_argument("--out", type=Path, required=True, help="samples.jsonl, appended to")
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS, help="Token cap of one reply")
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
    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=REPLY_SEED,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    deadline = None if args.deadline_minutes is None else args.deadline_minutes * 60
    return sample_replies(rows, llm, args.max_new_tokens, args.batch_size, args.out, deadline)


if __name__ == "__main__":
    main()
