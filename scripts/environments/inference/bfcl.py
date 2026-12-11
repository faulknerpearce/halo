"""BFCL single-call items (the simple and multiple categories of the Berkeley Function Calling Leaderboard v3): the
public data, the tool schema a chat template takes, and a checker that compares one model call with the accepted
answers. It ports the leaderboard's AST check for one call; scores are comparable between models run through it, not
with the leaderboard."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
CATEGORIES = ("simple", "multiple")

_JSON_TYPES = {"dict": "object", "float": "number", "tuple": "array", "integer": "integer"}
_STRING_NOISE = re.compile(r"[ ,./\-_*^]")


@dataclass(frozen=True)
class BfclItem:
    """One question, the functions the model may call and the accepted answers for the one call it must make."""

    id: str
    question: str
    functions: tuple[dict[str, Any], ...]
    answer: dict[str, dict[str, list[Any]]]


def to_json_schema(node: Any) -> Any:
    """``node`` with BFCL's type names (``dict``, ``float``, ``tuple``) as JSON Schema's and ``any`` dropped, so a chat
    template that renders JSON Schema takes it."""
    if isinstance(node, list):
        return [to_json_schema(child) for child in node]
    if not isinstance(node, dict):
        return node
    converted = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            if value != "any":
                converted[key] = _JSON_TYPES.get(value, value)
        else:
            converted[key] = to_json_schema(value)
    return converted


def tool_schema(item: BfclItem) -> list[dict[str, Any]]:
    """The item's functions in the OpenAI tool format the chat template takes."""
    return [{"type": "function", "function": to_json_schema(function)} for function in item.functions]


def load_items(data_dir: Path, per_category: int | None = None) -> list[BfclItem]:
    """The first ``per_category`` items of each category, simple then multiple, from ``BFCL_v3_<category>.json`` and
    ``possible_answer/BFCL_v3_<category>.json`` in ``data_dir``. An item without exactly one expected call is an error,
    since the checker scores one call."""
    items: list[BfclItem] = []
    for category in CATEGORIES:
        questions = _read_jsonl(data_dir / f"BFCL_v3_{category}.json")
        answers = {
            row["id"]: row["ground_truth"]
            for row in _read_jsonl(data_dir / "possible_answer" / f"BFCL_v3_{category}.json")
        }
        for row in questions[:per_category]:
            truth = answers[row["id"]]
            if len(truth) != 1 or len(row["question"]) != 1:
                raise ValueError(f"{row['id']} is not a one-turn, one-call item; the checker scores one call.")
            if _name(next(iter(truth[0]))) not in {_name(function["name"]) for function in row["function"]}:
                raise ValueError(f"{row['id']} expects a function its own function list does not hold.")
            items.append(
                BfclItem(
                    id=row["id"],
                    question=" ".join(turn["content"] for turn in row["question"][0] if turn["role"] == "user"),
                    functions=tuple(row["function"]),
                    answer=truth[0],
                )
            )
    return items


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _standardize(value: Any) -> Any:
    """``value`` in the form two equal answers share: strings lower-cased without spaces and punctuation, numbers as
    floats, containers element by element."""
    if isinstance(value, str):
        return _STRING_NOISE.sub("", value).lower().replace("'", '"')
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list | tuple):
        return [_standardize(child) for child in value]
    if isinstance(value, dict):
        return {_standardize(key): _standardize(child) for key, child in value.items()}
    return value


def _has_type(value: Any, declared: str) -> bool:
    match declared:
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "float" | "number":
            return isinstance(value, int | float) and not isinstance(value, bool)
        case "string":
            return isinstance(value, str)
        case "boolean":
            return isinstance(value, bool)
        case "array" | "tuple":
            return isinstance(value, list | tuple)
        case "dict" | "object":
            return isinstance(value, dict)
        case _:
            return True


def _name(function_name: str) -> str:
    return function_name.replace(".", "_")


def check_call(item: BfclItem, name: str, arguments: dict[str, Any]) -> str | None:
    """``None`` when the call is one of the accepted answers, else the reason it is not: the wrong function, a missing
    required parameter, an unknown parameter, a value of the wrong type or a value no accepted answer holds."""
    expected_name, accepted = next(iter(item.answer.items()))
    if _name(name) != _name(expected_name):
        return f"function {name!r}, expected {expected_name!r}"
    spec = next(function for function in item.functions if _name(function["name"]) == _name(expected_name))
    properties = spec["parameters"].get("properties", {})
    for required in spec["parameters"].get("required", []):
        if required not in arguments:
            return f"missing required parameter {required!r}"
    for parameter, value in arguments.items():
        if parameter not in accepted:
            return f"unknown parameter {parameter!r}"
        declared = properties.get(parameter, {}).get("type", "any")
        if not _has_type(value, declared):
            return f"parameter {parameter!r} is not of type {declared}"
        if _standardize(value) not in [_standardize(option) for option in accepted[parameter]]:
            return f"parameter {parameter!r} has no accepted value {value!r}"
    return None


def grade_calls(item: BfclItem, calls: Sequence[dict[str, Any]]) -> tuple[bool, str]:
    """``(correct, reason)`` for a reply's tool calls, as OpenAI-format calls whose arguments are a JSON string: exactly
    one call is expected."""
    if len(calls) != 1:
        return False, f"{len(calls)} calls, expected 1"
    function = calls[0]["function"]
    try:
        arguments = json.loads(function["arguments"] or "{}")
    except ValueError:
        return False, "arguments are not JSON"
    if not isinstance(arguments, dict):
        return False, "arguments are not an object"
    reason = check_call(item, function["name"], arguments)
    return reason is None, reason or "correct"
