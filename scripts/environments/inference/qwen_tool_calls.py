"""The tool calls in a Qwen3.5 reply. The chat template asks for ``<tool_call><function=NAME><parameter=KEY>VALUE
</parameter></function></tool_call>`` blocks; each complete block becomes an OpenAI-format call whose arguments are a JSON
string, with every value converted to the type its parameter declares in the tools the reply was given."""

import json
import re
from typing import Any

_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)
_JSON_TYPES = {"array", "object", "dict", "tuple"}


def convert_argument(raw: str, declared: str | None) -> Any:
    """``raw``, one parameter's text between its tags, as the value of the type the tool declares for it. A value that
    does not parse as its declared type stays text, so the grader sees what the model wrote."""
    text = raw.removeprefix("\n").removesuffix("\n")
    if declared == "string":
        return text
    if declared == "boolean":
        return {"true": True, "false": False}.get(text.strip().lower(), text)
    try:
        if declared == "integer":
            return int(text.strip())
        if declared in {"number", "float"}:
            return float(text.strip())
        if declared in _JSON_TYPES or declared is None:
            return json.loads(text)
    except ValueError:
        return text
    return text


def declared_types(tools: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Each function name to its parameters' declared types, from tools in the OpenAI format."""
    return {
        tool["function"]["name"]: {
            name: spec.get("type") for name, spec in tool["function"]["parameters"].get("properties", {}).items()
        }
        for tool in tools
    }


def parse_tool_calls(text: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The complete tool calls of ``text`` in order, as ``{"function": {"name", "arguments"}}`` with the arguments as a
    JSON string. A block cut off before its closing tags is not a call."""
    types = declared_types(tools)
    calls = []
    for name, body in _CALL.findall(text):
        name = name.strip()
        declared = types.get(name, {})
        arguments = {
            key.strip(): convert_argument(value, declared.get(key.strip())) for key, value in _PARAMETER.findall(body)
        }
        calls.append({"function": {"name": name, "arguments": json.dumps(arguments)}})
    return calls
