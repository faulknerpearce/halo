#!/usr/bin/env python
"""Scores a model's mean per-token loss on the replies of MedCalc training rows, before any training: how surprising
each set's replies are to the model that will learn them. Only the reply's tokens count, from the first after the
thinking-off generation prompt through the end-of-turn token; the token-weighted mean is reported per set, overall and
per calculator. One GPU, one row per forward.

    python -m scripts.before_training.medcalc.score_reply_loss --model Qwen/Qwen3.5-9B \
        --rows clean=<rows.jsonl> --rows explain=<rows.jsonl> --out <report.json>
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config


def reply_token_ids(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, Any]]) -> tuple[list[int], int]:
    """The row's token ids and the index of its reply's first token: the rendered chat split after the thinking-off
    generation prompt of its prompt messages."""
    head = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full.startswith(head):
        raise ValueError("the rendered row does not start with its thinking-off generation prompt")
    head_ids = tokenizer(head, add_special_tokens=False)["input_ids"]
    reply_ids = tokenizer(full[len(head) :], add_special_tokens=False)["input_ids"]
    return head_ids + reply_ids, len(head_ids)


@torch.no_grad()
def score_row(model: torch.nn.Module, ids: list[int], start: int) -> tuple[float, int]:
    """The summed loss of ``ids[start:]`` given the tokens before each, and their count."""
    inputs = torch.tensor([ids], device="cuda")
    logits = model(input_ids=inputs).logits[0, start - 1 : -1].float()
    return F.cross_entropy(logits, inputs[0, start:], reduction="sum").item(), len(ids) - start


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Token-weighted mean loss over ``scores``, overall and per calculator, with row and token counts."""
    by_calculator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for score in scores:
        by_calculator[score["calculator"]].append(score)

    def mean(group: list[dict[str, Any]]) -> dict[str, Any]:
        tokens = sum(score["tokens"] for score in group)
        return {"rows": len(group), "tokens": tokens, "mean_loss": sum(score["loss"] for score in group) / tokens}

    return {
        "overall": mean(scores),
        "by_calculator": {name: mean(by_calculator[name]) for name in sorted(by_calculator)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="The model the sets will train")
    parser.add_argument("--rows", action="append", required=True, help="name=path of a rows.jsonl; repeat per set")
    parser.add_argument("--out", type=Path, required=True, help="The report's JSON file")
    args = parser.parse_args(argv)
    sets = dict(spec.split("=", 1) for spec in args.rows)
    config = resolve_build_config(args.model, revision=None, trust_remote_code=False)
    apply_family_patches(config, None)
    model = auto_load_model(args.model, config=config, text_only=True, dtype=torch.bfloat16).to("cuda").eval()
    finalize_loaded_model(model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    report = {"model": args.model, "sets": {}}
    for name, path in sets.items():
        scores = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids, start = reply_token_ids(tokenizer, row["messages"])
            loss, tokens = score_row(model, ids, start)
            scores.append({"id": row["id"], "calculator": row["calculator"], "loss": loss, "tokens": tokens})
        report["sets"][name] = summarize(scores)
        overall = report["sets"][name]["overall"]
        sys.stdout.write(
            f"LOSS {name}: {overall['mean_loss']:.4f} over {overall['tokens']} tokens, {overall['rows']} rows\n"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
