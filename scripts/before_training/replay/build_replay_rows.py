#!/usr/bin/env python
"""Replay training rows from a model's own replies to the replay prompts. A reply is kept when it ended its turn, holds
no tool call unless its prompt offered tools, calls only offered functions when it did (at least one call), and the
chat template, through Halo's own renderer, writes the row back as exactly the prompt and reply the model produced. A
tool reply becomes an assistant turn with its text before the calls as ``content`` and the calls as ``tool_calls``,
each call's arguments as JSON text with values typed by the function's schema. Each source then gives its ``--keep``
count in a seeded order.

    python -m scripts.before_training.replay.build_replay_rows --prompts prompts.jsonl --samples samples.jsonl \\
        --out_dir rows
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.before_training.replay.build_replay_prompts import DRAW_SEED
from scripts.environments.inference.qwen_replies import END_TURN

MODEL = "Qwen/Qwen3.5-9B"
KEEP = {"oasst2": 900, "gsm8k_train": 300, "hermes_tools": 300}

CAPPED = "cut at the token cap"
EMPTY = "empty reply"
CALL_WITHOUT_TOOLS = "tool call without tools offered"
NO_CALL = "no tool call"
MALFORMED_CALL = "tool call the parser cannot read"
UNKNOWN_FUNCTION = "calls a function it was not offered"
NOT_REPRODUCED = "template does not reproduce the reply"

TOOL_CALL = "<tool_call>"
_CALL = re.compile(r"<tool_call>\n<function=([^>\n]+)>\n(.*?)</function>\n</tool_call>", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n", re.S)
_TYPED = {"integer", "number", "boolean", "object", "array", "null"}

# Renders one row as the trainer does: (messages, tools as JSON text or None) in, chat text out.
Render = Callable[[list[dict[str, Any]], str | None], str]


class Unreadable(ValueError):
    """A reply's tool calls do not follow the template's call format."""


def typed_value(text: str, schema: dict[str, Any] | None) -> Any:
    """A parameter's text as the type its schema declares; text the declared type cannot parse stays text."""
    declared = (schema or {}).get("type")
    declared = set(declared) if isinstance(declared, list) else {declared}
    if declared & _TYPED:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def parse_tool_calls(reply: str, tools: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """``(content, tool_calls)`` of a reply in the template's call format: the text before the first call, stripped,
    and each call with its arguments as JSON text. Raises ``Unreadable`` unless that text is followed by calls alone,
    one per line, as the template writes them."""
    start = reply.index(TOOL_CALL)
    content, rest = reply[:start].strip(), reply[start:]
    calls = list(_CALL.finditer(rest))
    if not calls or "\n".join(match.group(0) for match in calls) != rest:
        raise Unreadable(rest[:80])
    schemas = {
        tool["function"]["name"]: tool["function"].get("parameters", {}).get("properties", {}) for tool in tools
    }
    tool_calls = []
    for match in calls:
        name, body = match.group(1), match.group(2)
        parameters = list(_PARAMETER.finditer(body))
        if "".join(parameter.group(0) for parameter in parameters) != body:
            raise Unreadable(body[:80])
        properties = schemas.get(name, {})
        arguments = {p.group(1): typed_value(p.group(2), properties.get(p.group(1))) for p in parameters}
        tool_calls.append(
            {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
        )
    return content, tool_calls


def build_row(
    prompt: dict[str, Any], sample: dict[str, Any], render: Render
) -> tuple[dict[str, Any] | None, str | None]:
    """``(row, None)`` for a kept reply, ``(None, reason)`` for a dropped one."""
    reply, tools = sample["reply"], prompt["tools"]
    if not sample["finished"]:
        return None, CAPPED
    if not reply.strip():
        return None, EMPTY
    if tools is None:
        if TOOL_CALL in reply:
            return None, CALL_WITHOUT_TOOLS
        assistant = {"role": "assistant", "content": reply}
    else:
        if TOOL_CALL not in reply:
            return None, NO_CALL
        offered = json.loads(tools)
        try:
            content, tool_calls = parse_tool_calls(reply, offered)
        except Unreadable:
            return None, MALFORMED_CALL
        names = {tool["function"]["name"] for tool in offered}
        if any(call["function"]["name"] not in names for call in tool_calls):
            return None, UNKNOWN_FUNCTION
        assistant = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    messages = [*prompt["messages"], assistant]
    if render(messages, tools) != sample["prompt"] + reply + END_TURN + "\n":
        return None, NOT_REPRODUCED
    return {"id": prompt["id"], "source": prompt["source"], "messages": messages, "tools": tools}, None


def select_rows(rows: list[dict[str, Any]], keep: dict[str, int], seed: int = DRAW_SEED) -> list[dict[str, Any]]:
    """Each source's first ``keep`` rows in an order seeded by their ids alone, sources in ``keep``'s order."""
    chosen = []
    for source, count in keep.items():
        members = [row for row in rows if row["source"] == source]
        chosen.extend(sorted(members, key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())[:count])
    return chosen


def build_rows(
    prompts: list[dict[str, Any]], samples: list[dict[str, Any]], render: Render, keep: dict[str, int]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The chosen rows and, per source, the replies, the drops by reason, the rows that passed and those chosen."""
    by_id = {prompt["id"]: prompt for prompt in prompts}
    passed, dropped, replies = [], Counter(), Counter()
    for sample in samples:
        prompt = by_id[sample["id"]]
        replies[prompt["source"]] += 1
        row, reason = build_row(prompt, sample, render)
        if row is None:
            dropped[(prompt["source"], reason)] += 1
        else:
            passed.append(row)
    chosen = select_rows(passed, keep)
    report = {
        source: {
            "replies": replies[source],
            "dropped": {reason: n for (name, reason), n in sorted(dropped.items()) if name == source},
            "passed": sum(row["source"] == source for row in passed),
            "chosen": sum(row["source"] == source for row in chosen),
        }
        for source in keep
    }
    return chosen, report


def build_render(model: str) -> tuple[Render, Callable[[str], int]]:
    """The trainer's render of a row and a token counter, over ``model``'s tokenizer."""
    from transformers import AutoTokenizer  # noqa: PLC0415  # the Halo image carries transformers

    from halo.data.chat_render import render_conversation  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model)

    def render(messages: list[dict[str, Any]], tools: str | None) -> str:
        row = {"messages": messages, "tools": tools}
        return render_conversation(tokenizer, messages, row, conversation_field="messages", tools_field="tools")

    return render, lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=Path, required=True, help="prompts.jsonl written by build_replay_prompts.py")
    parser.add_argument("--samples", type=Path, required=True, help="samples.jsonl written by sample_replay_vllm.py")
    parser.add_argument("--out_dir", type=Path, required=True, help="Where rows.jsonl and manifest.json go")
    parser.add_argument("--model", default=MODEL, help="The model whose chat template renders the rows")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    render, count_tokens = build_render(args.model)
    rows, report = build_rows(_read_jsonl(args.prompts), _read_jsonl(args.samples), render, KEEP)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "rows.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for source in report:
        texts = [render(row["messages"], row["tools"]) for row in rows if row["source"] == source]
        report[source]["tokens"] = sum(map(count_tokens, texts))
    manifest = {
        "rows": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokens": sum(entry["tokens"] for entry in report.values()),
        "model": args.model,
        "sources": report,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    main()
