#!/usr/bin/env python
"""The BFCL checker accepts exactly the calls the accepted answers allow, and the loader keeps the first items of each
category in order."""

import json
from pathlib import Path

import pytest

from scripts.environments.inference.bfcl import BfclItem, check_call, grade_calls, load_items, tool_schema

FIXTURE = Path(__file__).resolve().parents[2] / "common" / "bfcl"


@pytest.fixture(scope="module")
def items() -> dict[str, BfclItem]:
    return {item.id: item for item in load_items(FIXTURE)}


def _call(name: str, arguments: dict) -> list[dict]:
    return [{"function": {"name": name, "arguments": json.dumps(arguments)}}]


def test_load_items_keeps_the_first_of_each_category_in_order():
    assert [item.id for item in load_items(FIXTURE)] == ["simple_0", "simple_1", "multiple_0"]
    assert [item.id for item in load_items(FIXTURE, per_category=1)] == ["simple_0", "multiple_0"]


def test_load_items_rejects_an_item_whose_answer_names_a_function_it_does_not_hold(tmp_path):
    for name in ("BFCL_v3_simple.json", "BFCL_v3_multiple.json"):
        (tmp_path / name).write_text((FIXTURE / name).read_text())
    (tmp_path / "possible_answer").mkdir()
    for name in ("BFCL_v3_simple.json", "BFCL_v3_multiple.json"):
        text = (FIXTURE / "possible_answer" / name).read_text().replace("math.cbrt", "math.other")
        (tmp_path / "possible_answer" / name).write_text(text)
    with pytest.raises(ValueError, match="multiple_0 expects a function"):
        load_items(tmp_path)


def test_an_accepted_call_is_correct(items):
    assert grade_calls(items["simple_0"], _call("calculate_triangle_area", {"base": 10, "height": 5})) == (
        True,
        "correct",
    )


def test_an_optional_parameter_may_be_given_any_accepted_value_or_left_out(items):
    item = items["simple_0"]
    assert check_call(item, "calculate_triangle_area", {"base": 10, "height": 5, "unit": "Units"}) is None
    assert "no accepted value" in check_call(item, "calculate_triangle_area", {"base": 10, "height": 5, "unit": "cm"})


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"base": 11, "height": 5}, "no accepted value"),
        ({"base": 10}, "missing required parameter 'height'"),
        ({"base": 10, "height": 5, "color": "red"}, "unknown parameter 'color'"),
        ({"base": 10.0, "height": 5}, "not of type integer"),
        ({"base": True, "height": 5}, "not of type integer"),
    ],
)
def test_a_wrong_call_names_why(items, arguments, reason):
    assert reason in check_call(items["simple_0"], "calculate_triangle_area", arguments)


def test_a_required_parameter_must_be_given_even_when_the_answer_allows_an_empty_value(items):
    assert "missing required parameter 'formatted'" in check_call(
        items["simple_1"], "get_prime_factors", {"number": 450}
    )


def test_a_number_matches_in_either_numeric_type_where_the_schema_allows_a_float(items):
    assert check_call(items["multiple_0"], "math.cbrt", {"x": 27.0}) is None


def test_function_names_match_with_dots_and_underscores_alike(items):
    assert check_call(items["multiple_0"], "math_cbrt", {"x": 27}) is None
    assert "expected 'math.cbrt'" in check_call(items["multiple_0"], "math.sqrt", {"x": 27})


def test_strings_inside_a_list_compare_without_case_spaces_or_punctuation(items):
    assert check_call(items["multiple_0"], "math.cbrt", {"x": 27, "tags": ["a-b"]}) is None


def test_the_reply_must_hold_exactly_one_call_with_json_object_arguments(items):
    item = items["simple_0"]
    good = _call("calculate_triangle_area", {"base": 10, "height": 5})
    assert grade_calls(item, [])[1] == "0 calls, expected 1"
    assert grade_calls(item, good + good)[1] == "2 calls, expected 1"
    assert grade_calls(item, [{"function": {"name": "calculate_triangle_area", "arguments": "{base"}}])[1] == (
        "arguments are not JSON"
    )
    assert grade_calls(item, [{"function": {"name": "calculate_triangle_area", "arguments": "[1]"}}])[1] == (
        "arguments are not an object"
    )


def test_tool_schema_uses_json_schema_types_and_drops_any(items):
    function = tool_schema(items["multiple_0"])[1]["function"]
    assert function["parameters"]["type"] == "object"
    assert "type" not in function["parameters"]["properties"]["x"]
    assert function["parameters"]["properties"]["tags"]["type"] == "array"
    assert function["parameters"]["properties"]["tags"]["items"] == {"type": "string"}
    assert tool_schema(items["simple_0"])[0]["type"] == "function"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
