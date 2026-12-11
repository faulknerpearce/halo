#!/usr/bin/env python
"""Score one Qwen3.5-9B model on the general-skills benchmarks (Gate F): IFEval, GSM8K, GPQA Diamond and BFCL, every item
once per seed, with the settings base Qwen3.5-9B and every fine-tune share: thinking off, the sampling settings of the
MedCalc eval, each item one user message. IFEval, GSM8K and GPQA run through lm-evaluation-harness over vLLM; BFCL runs
through ``bfcl.py`` with the tool-call format of Qwen's chat template. A model repo or folder holding only a LoRA adapter
is loaded on its base model.

    python scripts/environments/inference/general_skills_eval.py --model Qwen/Qwen3.5-9B --out_dir runs/base
    python scripts/environments/inference/general_skills_eval.py --model aseryx-halo/qwen3.5-9b-medcalc --out_dir runs/tuned
    python scripts/environments/inference/general_skills_report.py --base runs/base/report.json \\
        --tuned runs/tuned/report.json
"""

import argparse
import json
import logging
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from lm_eval import simple_evaluate
from lm_eval.api.model import LM

from halo.log import configure_cli_logging
from scripts.environments.inference.bfcl import BFCL_REPO, BfclItem, grade_calls, load_items, tool_schema
from scripts.environments.inference.medcalc_eval import PROMPT_ALLOWANCE, load_engine, resolve_model
from scripts.environments.inference.qwen_replies import REPLY_SEED, Reply, build_seed
from scripts.environments.inference.qwen_tool_calls import parse_tool_calls
from scripts.environments.inference.qwen_vllm import (
    Generate,
    ToolGenerate,
    build_vllm_generate,
    build_vllm_tool_generate,
)

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (1, 2, 3)
# Qwen answers with thinking off in every benchmark of this check, as the MedCalc eval does.
THINKING = False


@dataclass(frozen=True)
class LmEvalBenchmark:
    """A benchmark scored by lm-evaluation-harness: its task, the metric and filter that make the headline score, and
    how many of its first documents are scored."""

    task: str
    metric: str
    filter: str
    limit: int
    max_new_tokens: int


LM_EVAL_BENCHMARKS = {
    "ifeval": LmEvalBenchmark("ifeval", "prompt_level_strict_acc", "none", 200, 3072),
    "gsm8k": LmEvalBenchmark("gsm8k_cot_zeroshot", "exact_match", "flexible-extract", 200, 3072),
    "gpqa_diamond": LmEvalBenchmark("gpqa_diamond_cot_zeroshot", "exact_match", "flexible-extract", 198, 3072),
}
# A file of each gated dataset, fetched before any model loads so a refused download stops the run at once.
GATED_DATASETS = {"gpqa_diamond": ("Idavidrein/gpqa", "gpqa_diamond.csv")}
BFCL_PER_CATEGORY = 100
BFCL_MAX_NEW_TOKENS = 1024
BENCHMARKS = (*LM_EVAL_BENCHMARKS, "bfcl")
BFCL_FILES = (
    "BFCL_v3_simple.json",
    "BFCL_v3_multiple.json",
    "possible_answer/BFCL_v3_simple.json",
    "possible_answer/BFCL_v3_multiple.json",
)
DRY_REPLY = "The answer is (A) 0"


class BenchmarkUnavailable(RuntimeError):
    """A benchmark's data cannot be downloaded with this machine's Hub token."""


def check_dataset_access(benchmarks: Sequence[str]) -> None:
    """Fetches one file of each gated dataset the run needs, and raises ``BenchmarkUnavailable`` naming the dataset
    when the Hub refuses, so the run never drops a benchmark unannounced."""
    for name in benchmarks:
        if name not in GATED_DATASETS:
            continue
        repo, filename = GATED_DATASETS[name]
        try:
            hf_hub_download(repo, filename, repo_type="dataset")
        except HfHubHTTPError as error:
            raise BenchmarkUnavailable(
                f"{name} needs the dataset {repo}, which the Hub refused ({type(error).__name__}). Accept its terms "
                f"at https://huggingface.co/datasets/{repo} with the account that holds the HF_TOKEN in use, or leave "
                f"{name} out of --benchmarks; the check never skips a benchmark."
            ) from error


@dataclass
class GenerationStats:
    """Completion tokens per reply and the replies that ended without the end-of-turn token (cut at the cap)."""

    tokens: list[int] = field(default_factory=list)
    capped: int = 0

    def add(self, reply: Reply) -> None:
        self.tokens.append(reply.tokens)
        self.capped += not reply.finished


def cut_at(text: str, stops: Sequence[str]) -> str:
    """``text`` up to the first of ``stops``."""
    for stop in stops:
        if stop:
            text = text.split(stop, 1)[0]
    return text


class QwenLM(LM):
    """lm-evaluation-harness model whose ``generate_until`` answers each context as one user message to Qwen, longest
    contexts first. Each reply is drawn under a seed of its task, its position and the run's seed. Scoring by
    loglikelihood is not offered: the benchmarks here are generative."""

    def __init__(self, generate: Generate, batch_size: int, stats: GenerationStats, task: str, seed: int) -> None:
        super().__init__()
        self._generate = generate
        self._batch_size = batch_size
        self._stats = stats
        self._task = task
        self._seed = seed

    def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
        raise NotImplementedError("QwenLM answers generative tasks only.")

    def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
        raise NotImplementedError("QwenLM answers generative tasks only.")

    def generate_until(self, requests: list[Any]) -> list[str]:
        contexts = [request.args[0] for request in requests]
        stops = [request.args[1].get("until") or [] for request in requests]
        order = sorted(range(len(requests)), key=lambda index: -len(contexts[index]))
        replies = [""] * len(requests)
        for start in range(0, len(order), self._batch_size):
            chunk = order[start : start + self._batch_size]
            chats = [[{"role": "user", "content": contexts[index]}] for index in chunk]
            seeds = [build_seed(f"{self._task}:{index}", self._seed) for index in chunk]
            for index, reply in zip(chunk, self._generate(chats, seeds), strict=True):
                self._stats.add(reply)
                replies[index] = cut_at(reply.text, stops[index])
        return replies


def run_lm_eval(benchmark: LmEvalBenchmark, generate: Generate, batch_size: int, seed: int, limit: int | None):
    """``(rows, stats)`` for one seed of one lm-eval benchmark: a row per scored document, ``{"id", "score",
    "reply"}``, where the score is the benchmark's headline metric."""
    stats = GenerationStats()
    results = simple_evaluate(
        model=QwenLM(generate, batch_size, stats, benchmark.task, seed),
        tasks=[benchmark.task],
        num_fewshot=0,
        limit=limit or benchmark.limit,
        log_samples=True,
        bootstrap_iters=0,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    rows = [
        {"id": str(sample["doc_id"]), "score": float(sample[benchmark.metric]), "reply": sample["filtered_resps"][0]}
        for sample in results["samples"][benchmark.task]
        if sample["filter"] == benchmark.filter
    ]
    if not rows:
        raise ValueError(f"{benchmark.task} logged no sample for filter {benchmark.filter!r}.")
    return rows, stats


def run_bfcl(
    items: Sequence[BfclItem], generate: ToolGenerate, batch_size: int, seed: int
) -> tuple[list[dict[str, Any]], GenerationStats]:
    """``(rows, stats)`` for one seed of BFCL: a row per item with its score (1 when the one call it made is accepted),
    the reason and the reply text."""
    stats = GenerationStats()
    order = sorted(items, key=lambda item: -len(item.question))
    rows = []
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        requests = [([{"role": "user", "content": item.question}], tool_schema(item)) for item in chunk]
        seeds = [build_seed(item.id, seed) for item in chunk]
        for item, (_, tools), reply in zip(chunk, requests, generate(requests, seeds), strict=True):
            stats.add(reply)
            correct, reason = grade_calls(item, parse_tool_calls(reply.text, tools))
            rows.append({"id": item.id, "score": float(correct), "reason": reason, "reply": reply.text})
    return rows, stats


def summarize_benchmark(per_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """The report entry of one benchmark: each seed's score in points, and each item's mean score across seeds."""
    seeds = sorted(per_seed)
    ids = [row["id"] for row in per_seed[seeds[0]]["rows"]]
    by_seed = {seed: {row["id"]: row["score"] for row in per_seed[seed]["rows"]} for seed in seeds}
    return {
        "seed_scores": [round(100 * statistics.fmean(by_seed[seed].values()), 2) for seed in seeds],
        "item_scores": {item: statistics.fmean(by_seed[seed][item] for seed in seeds) for item in ids},
        "per_seed": {
            str(seed): {
                "items": len(per_seed[seed]["rows"]),
                "capped_replies": per_seed[seed]["capped"],
                "mean_tokens": round(statistics.fmean(per_seed[seed]["tokens"]), 1),
                "seconds": per_seed[seed]["seconds"],
            }
            for seed in seeds
        },
    }


def write_seed(out_dir: Path, name: str, seed: int, rows: list[dict[str, Any]]) -> None:
    folder = out_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"seed{seed}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Model or LoRA adapter to score: a Hub repo or a local path")
    parser.add_argument(
        "--out_dir", type=Path, required=True, help="Where each benchmark's seed files and report.json go"
    )
    parser.add_argument(
        "--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS), help="Benchmarks to score"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Sampling seeds, one run of each benchmark per seed",
    )
    parser.add_argument(
        "--limit", type=int, help="Score only the first N items of each benchmark (BFCL: N per category)"
    )
    parser.add_argument("--batch_size", type=int, default=256, help="Replies per generation call")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="Share of GPU memory vLLM may use")
    parser.add_argument(
        "--dry_run", action="store_true", help="No model: a fixed reply per item, to check the plumbing"
    )
    return parser.parse_args(argv)


def _dry_text(chats: list[Any], _seeds: list[int]) -> list[Reply]:
    return [Reply("", DRY_REPLY, 8, True)] * len(chats)


def build_generates(args: argparse.Namespace) -> dict[str, Any]:
    """The generation functions of the run, per benchmark kind: the dry run's fixed reply, or one vLLM engine for
    ``args.model`` with a text function for each lm-eval benchmark and one for BFCL's tools."""
    if args.dry_run:
        return {"text": {name: _dry_text for name in LM_EVAL_BENCHMARKS}, "tools": _dry_text}
    from transformers import AutoTokenizer  # noqa: PLC0415

    longest = max(benchmark.max_new_tokens for benchmark in LM_EVAL_BENCHMARKS.values())
    llm, lora_request = load_engine(args.model, longest + PROMPT_ALLOWANCE, args.gpu_memory_utilization)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model(args.model)[0])
    return {
        "text": {
            name: build_vllm_generate(llm, benchmark.max_new_tokens, THINKING, lora_request)
            for name, benchmark in LM_EVAL_BENCHMARKS.items()
        },
        "tools": build_vllm_tool_generate(llm, tokenizer, BFCL_MAX_NEW_TOKENS, THINKING, lora_request),
    }


def main(argv: list[str] | None = None, generates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Runs every benchmark and seed and writes ``report.json``; returns it. ``generates`` replaces the model, for
    tests: ``"text"`` maps each lm-eval benchmark to its generate function and ``"tools"`` is BFCL's."""
    configure_cli_logging()
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    check_dataset_access(args.benchmarks)
    generates = generates or build_generates(args)
    bfcl_items = None
    report: dict[str, Any] = {
        "model": args.model,
        "settings": {
            "engine": "vllm",
            "thinking": THINKING,
            "reply_seed": REPLY_SEED,
            "batch_size": args.batch_size,
            "seeds": args.seeds,
        },
        "benchmarks": {},
    }
    for name in args.benchmarks:
        per_seed: dict[int, dict[str, Any]] = {}
        for seed in args.seeds:
            started = time.monotonic()
            if name == "bfcl":
                if bfcl_items is None:
                    data_dir = Path(snapshot_download(BFCL_REPO, repo_type="dataset", allow_patterns=list(BFCL_FILES)))
                    bfcl_items = load_items(data_dir, args.limit or BFCL_PER_CATEGORY)
                rows, stats = run_bfcl(bfcl_items, generates["tools"], args.batch_size, seed)
            else:
                rows, stats = run_lm_eval(
                    LM_EVAL_BENCHMARKS[name], generates["text"][name], args.batch_size, seed, args.limit
                )
            write_seed(args.out_dir, name, seed, rows)
            per_seed[seed] = {
                "rows": rows,
                "capped": stats.capped,
                "tokens": stats.tokens,
                "seconds": round(time.monotonic() - started, 1),
            }
            score = 100 * statistics.fmean(row["score"] for row in rows)
            print(f"{name} seed {seed}: {score:.1f} on {len(rows)} items, {stats.capped} replies at the cap")
        report["benchmarks"][name] = summarize_benchmark(per_seed)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
