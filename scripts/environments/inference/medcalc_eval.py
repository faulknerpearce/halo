#!/usr/bin/env python
"""The one command that scores a Qwen3.5 model on the MedCalc risk and diagnosis calculators with vLLM: it downloads the
public MedCalc-Bench Verified test file, draws the same held-out notes for every model, answers each with the model once
per seed, grades the replies with the screening's grader and prints the accuracy per seed at each token cap asked for.
It needs no token. A model repo holding only a LoRA adapter is loaded on the base model its ``adapter_config.json``
names, with vLLM's LoRA support.

    python -m scripts.environments.inference.medcalc_eval --model Qwen/Qwen3.5-9B --out_dir /tmp/base --caps 2048 3072 4096
    python -m scripts.environments.inference.medcalc_eval --model aseryx-halo/qwen3.5-9b-medcalc --out_dir /tmp/tuned --caps 2048 3072 4096

The items are the first ``--items_per_calculator`` notes of each calculator in a seeded order, so ``--item_seed`` draws a
different set from the same held-out file. ``--fresh`` draws only notes outside the pinned 150, which no reported score
used; the training rows leave out every note that opens like a test note. Replies are generated once at ``--max_tokens``;
the accuracy at a smaller cap counts a reply only when it is right and ended within that many tokens, which is what a
generation at that cap would have produced.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

from halo.log import configure_cli_logging
from scripts.before_training.medcalc.draw_items import ITEMS_PER_CALCULATOR, SEED, load_csv, select_items
from scripts.environments.inference.medcalc_grade import grade_medcalc
from scripts.environments.inference.qwen_replies import (
    PRESENCE_PENALTY,
    REPLY_SEED,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    Reply,
    build_seed,
)
from scripts.environments.inference.qwen_vllm import Generate, build_vllm_generate

TEST_REPO = "nsk7153/MedCalc-Bench-Verified"
TEST_FILE = "test_data.csv"
# The file the held-out items are drawn from; a different file would score a different set of notes.
TEST_SHA256 = "9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d"
DEFAULT_SEEDS = (1, 2, 3)
DEFAULT_MAX_TOKENS = 4096
# vLLM's LoRA kernels take only these ranks as the engine's maximum.
LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
# Room for the note and the system prompt on top of the longest reply.
PROMPT_ALLOWANCE = 8192


def draw_items(rows: list[dict[str, str]], per_calculator: int, item_seed: int, fresh: bool) -> list[dict[str, Any]]:
    """The eval items: ``per_calculator`` notes of each calculator in the seed's order, and with ``fresh`` only notes
    outside the pinned draw (``ITEMS_PER_CALCULATOR`` of each calculator at ``SEED``)."""
    if not fresh:
        return select_items(rows, per_calculator, item_seed)
    pinned = {item["id"] for item in select_items(rows, ITEMS_PER_CALCULATOR, SEED)}
    taken: Counter[str] = Counter()
    items = []
    for item in select_items(rows, len(rows), item_seed):
        if item["id"] not in pinned and taken[item["calculator"]] < per_calculator:
            taken[item["calculator"]] += 1
            items.append(item)
    return items


def fetch_test_csv(path: Path | None) -> Path:
    """``path`` when given, else the public test file, refused when its hash is not ``TEST_SHA256``."""
    if path is not None:
        return path
    downloaded = Path(hf_hub_download(TEST_REPO, TEST_FILE, repo_type="dataset"))
    digest = hashlib.sha256(downloaded.read_bytes()).hexdigest()
    if digest != TEST_SHA256:
        raise ValueError(f"{TEST_REPO}/{TEST_FILE} has hash {digest}, not {TEST_SHA256}; the items would differ.")
    return downloaded


def load_adapter_config(model: str) -> dict[str, Any] | None:
    """The ``adapter_config.json`` of a local folder or Hub repo, or None when ``model`` is a full model."""
    local = Path(model) / "adapter_config.json"
    if Path(model).is_dir():
        return json.loads(local.read_text(encoding="utf-8")) if local.exists() else None
    try:
        return json.loads(Path(hf_hub_download(model, "adapter_config.json")).read_text(encoding="utf-8"))
    except EntryNotFoundError:
        return None


def resolve_model(model: str) -> tuple[str, str | None, int | None]:
    """``(base model, adapter folder, engine LoRA rank)``: the base is ``model`` itself, or the base an adapter repo
    names, whose folder is then downloaded."""
    config = load_adapter_config(model)
    if config is None:
        return model, None, None
    folder = model if Path(model).is_dir() else snapshot_download(model)
    return config["base_model_name_or_path"], folder, next(rank for rank in LORA_RANKS if rank >= config["r"])


def dry_generate(chats: list[Any], _seeds: list[int]) -> list[Reply]:
    """A fixed reply per chat, for checking the command without a model."""
    return [Reply("", json.dumps({"answer": 0}), 8, True)] * len(chats)


def run_seed(items: list[dict[str, Any]], generate: Generate, seed: int, batch_size: int, out: Path) -> None:
    """Appends one reply per item to ``out``, batch by batch, so a cut-off run keeps what it finished."""
    with out.open("a", encoding="utf-8") as handle:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            chats = [
                [{"role": "system", "content": i["system"]}, {"role": "user", "content": i["user"]}] for i in chunk
            ]
            replies = generate(chats, [build_seed(item["id"], seed) for item in chunk])
            for item, reply in zip(chunk, replies, strict=True):
                record = {
                    "id": item["id"],
                    "text": reply.text,
                    "thinking_chars": len(reply.thinking),
                    "tokens": reply.tokens,
                    "finished": reply.finished,
                }
                handle.write(json.dumps(record) + "\n")
            handle.flush()


def resolve_p90(values: list[int]) -> int | None:
    """The nearest-rank 90th percentile."""
    return sorted(values)[math.ceil(0.9 * len(values)) - 1] if values else None


def summarize_tokens(values: list[int]) -> dict[str, float | None]:
    return {"median": statistics.median(values) if values else None, "p90": resolve_p90(values)}


def read_replies(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def count_right_tokens(items: dict[str, dict[str, Any]], replies: list[dict[str, Any]]) -> list[int]:
    """The token counts of the replies the grader marks right."""
    return [reply["tokens"] for reply in replies if grade_medcalc(items[reply["id"]], reply) == "right"]


def grade_seed(items: dict[str, dict[str, Any]], replies: list[dict[str, Any]], caps: list[int]) -> dict[str, Any]:
    """One seed's grades from its replies. An item with no reply (the run stopped first) counts as not right. The
    accuracy at a cap counts a reply only when it is right and used at most that many tokens."""
    right = count_right_tokens(items, replies)
    tokens = [reply["tokens"] for reply in replies]
    by_cap = {str(cap): round(sum(used <= cap for used in right) / len(items), 4) for cap in caps}
    return {
        "items": len(items),
        "replies": len(replies),
        "capped": sum(not reply["finished"] for reply in replies),
        "mean_tokens": round(statistics.fmean(tokens), 1) if tokens else None,
        "grades": dict(Counter(grade_medcalc(items[reply["id"]], reply) for reply in replies)),
        "accuracy": by_cap[str(max(caps))],
        "accuracy_by_cap": by_cap,
        "right_tokens": summarize_tokens(right),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Model or LoRA adapter to score: a Hub repo or a local path")
    parser.add_argument("--out_dir", type=Path, required=True, help="Where the items, replies and report.json go")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Sampling seeds, one run each"
    )
    parser.add_argument("--item_seed", type=int, default=SEED, help="Seed of the draw of held-out notes")
    parser.add_argument(
        "--items_per_calculator", type=int, default=ITEMS_PER_CALCULATOR, help="Notes drawn per calculator"
    )
    parser.add_argument("--fresh", action="store_true", help="Draw only notes outside the pinned 150")
    parser.add_argument("--test_csv", type=Path, help="A local test file in place of the public download")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Cap on a reply's tokens")
    parser.add_argument("--caps", type=int, nargs="+", help="Caps to report accuracy at; default: --max_tokens")
    parser.add_argument("--thinking", choices=("on", "off"), default="off", help="The chat template's thinking switch")
    parser.add_argument("--batch_size", type=int, default=ITEMS_PER_CALCULATOR * 15, help="Items per generate call")
    parser.add_argument("--max_model_len", type=int, help="Default: --max_tokens plus room for the note")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="Share of GPU memory vLLM may use")
    parser.add_argument("--dry_run", action="store_true", help="No model: a fixed reply per item")
    args = parser.parse_args(argv)
    args.caps = sorted(set(args.caps or [args.max_tokens]))
    if args.caps[-1] > args.max_tokens:
        parser.error(f"--caps {args.caps[-1]} is above --max_tokens {args.max_tokens}: no reply is longer than that")
    return args


def load_engine(model: str, max_model_len: int, gpu_memory_utilization: float) -> tuple[Any, Any]:
    """``(llm, lora_request)`` for ``model``: the base model with the adapter's LoRA when it is an adapter repo, and
    ``None`` for the request when it is not."""
    from vllm import LLM  # noqa: PLC0415  # only the vLLM image carries vLLM

    base, adapter, rank = resolve_model(model)
    lora_args: dict[str, Any] = {}
    lora_request = None
    if adapter is not None:
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        lora_args = {"enable_lora": True, "max_lora_rank": rank}
        lora_request = LoRARequest("adapter", 1, adapter)
    llm = LLM(
        model=base,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=REPLY_SEED,
        limit_mm_per_prompt={"image": 0, "video": 0},
        **lora_args,
    )
    return llm, lora_request


def build_generate(args: argparse.Namespace) -> Generate:
    """The vLLM generate for ``args.model``: the base model with the adapter's LoRA when it is an adapter repo."""
    llm, lora_request = load_engine(
        args.model, args.max_model_len or args.max_tokens + PROMPT_ALLOWANCE, args.gpu_memory_utilization
    )
    return build_vllm_generate(llm, args.max_tokens, args.thinking == "on", lora_request)


def main(argv: list[str] | None = None, generate: Generate | None = None) -> dict[str, Any]:
    """Draws the items, runs every seed, grades it and writes ``report.json``; returns it. ``generate`` replaces the
    model, for tests."""
    configure_cli_logging()
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_csv = fetch_test_csv(args.test_csv)
    items = draw_items(load_csv(test_csv), args.items_per_calculator, args.item_seed, args.fresh)
    (args.out_dir / "items.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8"
    )
    generate = generate or (dry_generate if args.dry_run else build_generate(args))
    replies_dir = args.out_dir / "replies"
    replies_dir.mkdir(exist_ok=True)
    for seed in args.seeds:
        path = replies_dir / f"seed{seed}.jsonl"
        path.write_text("", encoding="utf-8")
        run_seed(items, generate, seed, args.batch_size, path)
    by_id = {item["id"]: item for item in items}
    replies = {seed: read_replies(replies_dir / f"seed{seed}.jsonl") for seed in args.seeds}
    seeds = {str(seed): grade_seed(by_id, replies[seed], args.caps) for seed in args.seeds}
    right_tokens = [used for seed in args.seeds for used in count_right_tokens(by_id, replies[seed])]
    report = {
        "model": args.model,
        "settings": {
            "engine": "vllm",
            "test_file": f"{TEST_REPO}/{TEST_FILE}",
            "test_sha256": TEST_SHA256,
            "item_seed": args.item_seed,
            "fresh": args.fresh,
            "items": len(items),
            "max_tokens": args.max_tokens,
            "caps": args.caps,
            "thinking": args.thinking == "on",
            "sampling": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "top_k": TOP_K,
                "presence_penalty": PRESENCE_PENALTY,
            },
        },
        "seeds": seeds,
        "headline": build_headline(seeds, args.caps, right_tokens),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for seed, run in seeds.items():
        by_cap = ", ".join(f"{cap}: {accuracy:.3f}" for cap, accuracy in run["accuracy_by_cap"].items())
        print(f"seed {seed}: accuracy at cap {by_cap} on {run['items']} items, {run['capped']} replies at the cap")
    for cap, row in report["headline"]["by_cap"].items():
        print(f"cap {cap}: accuracy {row['accuracy']:.3f} (spread {row['spread']:.3f})")
    right = report["headline"]["right_tokens"]
    print(f"right replies: median {right['median']} tokens, p90 {right['p90']}")
    return report


def build_headline(seeds: dict[str, dict[str, Any]], caps: list[int], right_tokens: list[int]) -> dict[str, Any]:
    """The mean accuracy and the spread over seeds at each cap, and the tokens of the right replies of every seed."""
    by_cap = {}
    for cap in caps:
        accuracies = [run["accuracy_by_cap"][str(cap)] for run in seeds.values()]
        by_cap[str(cap)] = {
            "accuracy": round(statistics.fmean(accuracies), 4),
            "spread": round(max(accuracies) - min(accuracies), 4),
        }
    return {**by_cap[str(max(caps))], "by_cap": by_cap, "right_tokens": summarize_tokens(right_tokens)}


if __name__ == "__main__":
    main()
