#!/usr/bin/env python
"""Qwen's tool-call blocks become OpenAI-format calls: every parameter converted to the type its tool declares, text a
parameter fails to parse as kept as written, and a block cut off before its closing tags not counted."""

import json

import pytest

from scripts.environments.inference.qwen_tool_calls import convert_argument, declared_types, parse_tool_calls

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "area",
            "description": "d",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "unit": {"type": "string"},
                    "exact": {"type": "boolean"},
                    "points": {"type": "array"},
                    "extra": {"description": "no type"},
                },
            },
        },
    },
    {"type": "function", "function": {"name": "other", "description": "d", "parameters": {"type": "object"}}},
]


def _block(name: str, **parameters: str) -> str:
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _arguments(text: str) -> list[dict]:
    return [json.loads(call["function"]["arguments"]) for call in parse_tool_calls(text, TOOLS)]


def test_each_parameter_takes_the_type_its_tool_declares():
    text = _block("area", base="10", ratio="2.5", unit="cm", exact="True", points="[1, 2]", extra='{"a": 1}')
    assert _arguments(text) == [
        {"base": 10, "ratio": 2.5, "unit": "cm", "exact": True, "points": [1, 2], "extra": {"a": 1}}
    ]


def test_a_string_parameter_keeps_its_text_and_inner_whitespace():
    assert _arguments(_block("area", unit="  a b\nc  ")) == [{"unit": "  a b\nc  "}]


def test_a_value_that_does_not_parse_as_its_type_stays_as_written():
    assert _arguments(_block("area", base="ten", ratio="x", exact="maybe", points="[1,")) == [
        {"base": "ten", "ratio": "x", "exact": "maybe", "points": "[1,"}
    ]


def test_calls_come_back_in_order_with_the_function_name_and_json_arguments():
    text = f"I will call it.\n\n{_block('area', base='1')}\n{_block('other')}"
    calls = parse_tool_calls(text, TOOLS)
    assert [call["function"]["name"] for call in calls] == ["area", "other"]
    assert calls[1]["function"]["arguments"] == "{}"
    assert isinstance(calls[0]["function"]["arguments"], str)


def test_a_block_cut_off_before_its_closing_tags_is_not_a_call():
    cut = "<tool_call>\n<function=area>\n<parameter=base>\n10\n</parameter>\n"
    assert parse_tool_calls(cut, TOOLS) == []
    assert parse_tool_calls("plain answer", TOOLS) == []


def test_a_function_the_tools_do_not_declare_keeps_its_values_as_json_or_text():
    assert _arguments(_block("unknown", a="3", b="word")) == [{"a": 3, "b": "word"}]


def test_declared_types_lists_each_functions_parameters():
    assert declared_types(TOOLS)["area"]["base"] == "integer"
    assert declared_types(TOOLS)["area"]["extra"] is None
    assert declared_types(TOOLS)["other"] == {}


def test_convert_argument_strips_only_the_one_newline_each_side():
    assert convert_argument("\n\nx\n", "string") == "\nx"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
