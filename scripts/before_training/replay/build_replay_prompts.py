#!/usr/bin/env python
"""Prompts for the replay rows that keep a MedCalc fine-tune's general behaviour: English first prompts from
OpenAssistant/oasst2, grade-school maths questions from the GSM8K train split and single-turn function-calling requests
with their tool schemas from NousResearch/hermes-function-calling-v1. A prompt is dropped when it shares text with a
general-skills benchmark item (IFEval, the GSM8K test split, GPQA, BFCL v3 simple and multiple): the same words, or
one sequence of ``GRAM_WORDS`` words, after lowercasing to word characters; a tool prompt is also dropped when one of
its functions has a BFCL function's name. Each source then gives its ``--draw`` count in a seeded order. The manifest
records each source's revision and licence, the benchmark items checked, and the prompts dropped for each reason.

    python -m scripts.before_training.replay.build_replay_prompts --out_dir replay/prompts
"""

import argparse
import csv
import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GRAM_WORDS = 8
# A prompt longer than this is left out, so prompt and reply fit the training rows' length with room to spare.
MAX_PROMPT_CHARS = 6000
DRAW_SEED = 20261211

SAME_TEXT = "same text as a benchmark item"
SHARED_SEQUENCE = f"shares an {GRAM_WORDS}-word sequence with a benchmark item"
BFCL_NAME = "has a BFCL function name"
TOO_LONG = f"longer than {MAX_PROMPT_CHARS} characters"
DUPLICATE = "repeats an earlier prompt of its source"


@dataclass(frozen=True)
class Source:
    """A dataset the prompts come from, its licence as the Hub card states it, and how many prompts it gives."""

    name: str
    repo: str
    config: str | None
    split: str
    licence: str
    draw: int


SOURCES = (
    Source("oasst2", "OpenAssistant/oasst2", None, "train", "Apache-2.0", 1200),
    Source("gsm8k_train", "openai/gsm8k", "main", "train", "MIT", 400),
    Source(
        "hermes_tools",
        "NousResearch/hermes-function-calling-v1",
        "func_calling_singleturn",
        "train",
        "Apache-2.0",
        400,
    ),
)

IFEVAL = ("google/IFEval", None, "train")
GSM8K_TEST = ("openai/gsm8k", "main", "test")
GPQA = ("Idavidrein/gpqa", "gpqa_extended.csv")
BFCL = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", ("BFCL_v3_simple.json", "BFCL_v3_multiple.json"))


@dataclass(frozen=True)
class Prompt:
    """One prompt: its id, source, user message and the tools it offers (None for a plain prompt)."""

    id: str
    source: str
    content: str
    tools: list[dict[str, Any]] | None = None


def words(text: str) -> list[str]:
    """``text`` lowercased to its word characters, so punctuation and spacing cannot hide a copy."""
    return re.findall(r"\w+", text.lower())


def grams(text: str) -> set[str]:
    """The text's sequences of ``GRAM_WORDS`` words."""
    tokens = words(text)
    return {" ".join(tokens[i : i + GRAM_WORDS]) for i in range(len(tokens) - GRAM_WORDS + 1)}


def function_names(tools: Iterable[dict[str, Any]]) -> set[str]:
    """The lowercased names of the functions in ``tools``, in OpenAI or BFCL form."""
    return {str(tool.get("function", tool)["name"]).lower() for tool in tools}


class BenchmarkIndex:
    """The benchmark items' texts, word sequences and function names a prompt is checked against."""

    def __init__(self, texts: Iterable[str], names: Iterable[str]) -> None:
        texts = list(texts)
        self.texts = {" ".join(words(text)) for text in texts}
        self.grams = set().union(*(grams(text) for text in texts)) if texts else set()
        self.names = {name.lower() for name in names}

    def drop_reason(self, prompt: Prompt) -> str | None:
        """Why ``prompt`` shares text or a function name with a benchmark item, or None when it shares neither."""
        if " ".join(words(prompt.content)) in self.texts:
            return SAME_TEXT
        if grams(prompt.content) & self.grams:
            return SHARED_SEQUENCE
        if prompt.tools and function_names(prompt.tools) & self.names:
            return BFCL_NAME
        return None


def oasst2_prompts(rows: Iterable[dict[str, Any]]) -> list[Prompt]:
    """The English first messages of reviewed, undeleted, human-written conversation trees."""
    return [
        Prompt(f"oasst2-{row['message_id']}", "oasst2", row["text"].strip())
        for row in rows
        if row["parent_id"] is None
        and row["role"] == "prompter"
        and row["lang"] == "en"
        and row["review_result"]
        and not row["deleted"]
        and not row["synthetic"]
    ]


def gsm8k_prompts(rows: Iterable[dict[str, Any]]) -> list[Prompt]:
    """Each question, its id its index in the split."""
    return [Prompt(f"gsm8k_train-{index}", "gsm8k_train", row["question"].strip()) for index, row in enumerate(rows)]


def hermes_prompts(rows: Iterable[dict[str, Any]]) -> list[Prompt]:
    """Each row's first human message with the row's tool schemas, which are already in the OpenAI tool format; the
    row's own system prompt, which lists the tools in Hermes's format, is left out so the chat template writes Qwen's.
    A row whose tools are not OpenAI-format functions is left out."""
    prompts = []
    for row in rows:
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        if not tools or not all(
            tool.get("type") == "function" and "name" in tool.get("function", {}) for tool in tools
        ):
            continue
        human = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
        prompts.append(Prompt(f"hermes_tools-{row['id']}", "hermes_tools", human.strip(), tools))
    return prompts


def screen(prompts: list[Prompt], index: BenchmarkIndex) -> tuple[list[Prompt], Counter]:
    """The prompts that pass, in order, and how many were dropped for each reason."""
    kept, dropped, seen = [], Counter(), set()
    for prompt in prompts:
        key = " ".join(words(prompt.content))
        if len(prompt.content) > MAX_PROMPT_CHARS:
            reason = TOO_LONG
        elif key in seen:
            reason = DUPLICATE
        else:
            reason = index.drop_reason(prompt)
        seen.add(key)
        if reason:
            dropped[reason] += 1
        else:
            kept.append(prompt)
    return kept, dropped


def draw(prompts: list[Prompt], count: int, seed: int = DRAW_SEED) -> list[Prompt]:
    """``count`` prompts in an order seeded by their ids alone."""
    return sorted(prompts, key=lambda prompt: hashlib.sha256(f"{seed}:{prompt.id}".encode()).digest())[:count]


def prompt_record(prompt: Prompt) -> dict[str, Any]:
    """One line of prompts.jsonl; tools are a JSON string, the form the training renderer reads."""
    return {
        "id": prompt.id,
        "source": prompt.source,
        "messages": [{"role": "user", "content": prompt.content}],
        "tools": None if prompt.tools is None else json.dumps(prompt.tools, ensure_ascii=False),
    }


def load_benchmarks() -> tuple[BenchmarkIndex, dict[str, Any]]:
    """The index of every benchmark item and a record of what it holds."""
    from datasets import load_dataset  # noqa: PLC0415  # the Halo image carries datasets
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    texts: dict[str, list[str]] = {}
    texts["ifeval"] = [row["prompt"] for row in load_dataset(IFEVAL[0], split=IFEVAL[2])]
    texts["gsm8k_test"] = [row["question"] for row in load_dataset(GSM8K_TEST[0], GSM8K_TEST[1], split=GSM8K_TEST[2])]
    with open(hf_hub_download(GPQA[0], GPQA[1], repo_type="dataset"), encoding="utf-8") as handle:
        texts["gpqa_extended"] = [row["Question"] for row in csv.DictReader(handle)]
    bfcl_texts, names = [], set()
    for filename in BFCL[1]:
        path = hf_hub_download(BFCL[0], filename, repo_type="dataset")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            bfcl_texts.extend(turn["content"] for turns in row["question"] for turn in turns if turn["role"] == "user")
            names |= function_names(row["function"])
    texts["bfcl_simple_multiple"] = bfcl_texts
    index = BenchmarkIndex([text for group in texts.values() for text in group], names)
    record = {
        "items": {name: len(group) for name, group in texts.items()},
        "bfcl_function_names": len(names),
        "repos": {"ifeval": IFEVAL[0], "gsm8k_test": GSM8K_TEST[0], "gpqa_extended": GPQA[0], "bfcl": BFCL[0]},
    }
    return index, record


def load_source(source: Source) -> tuple[list[Prompt], str]:
    """The source's candidate prompts and the dataset revision they come from."""
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    revision = HfApi().dataset_info(source.repo).sha
    rows = load_dataset(source.repo, source.config, split=source.split, revision=revision)
    extract = {"oasst2": oasst2_prompts, "gsm8k_train": gsm8k_prompts, "hermes_tools": hermes_prompts}[source.name]
    return extract(rows), revision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", type=Path, required=True, help="Where prompts.jsonl and manifest.json go")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    index, benchmarks = load_benchmarks()
    chosen, sources = [], {}
    for source in SOURCES:
        candidates, revision = load_source(source)
        kept, dropped = screen(candidates, index)
        drawn = draw(kept, source.draw)
        chosen.extend(drawn)
        sources[source.name] = {
            "repo": source.repo,
            "config": source.config,
            "split": source.split,
            "revision": revision,
            "licence": source.licence,
            "url": f"https://huggingface.co/datasets/{source.repo}",
            "candidates": len(candidates),
            "dropped": dict(dropped),
            "passed": len(kept),
            "drawn": len(drawn),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "prompts.jsonl"
    path.write_text("".join(json.dumps(prompt_record(p), ensure_ascii=False) + "\n" for p in chosen), encoding="utf-8")
    manifest = {
        "prompts": len(chosen),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gram_words": GRAM_WORDS,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "draw_seed": DRAW_SEED,
        "sources": sources,
        "benchmarks": benchmarks,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Manifest:\n%s", json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    main()
