#!/usr/bin/env python
"""Replay prompts come only from reviewed English oasst2 roots, GSM8K train questions and OpenAI-format Hermes tool
rows, and a prompt that shares text or a function name with a benchmark item never reaches the draw."""

import json

import pytest

from scripts.before_training.replay.build_replay_prompts import (
    BFCL_NAME,
    DUPLICATE,
    GRAM_WORDS,
    SAME_TEXT,
    SHARED_SEQUENCE,
    TOO_LONG,
    BenchmarkIndex,
    Prompt,
    draw,
    gsm8k_prompts,
    hermes_prompts,
    oasst2_prompts,
    prompt_record,
    screen,
)

BENCH = "Write a poem about the sea in exactly four lines and do not use any commas at all."
TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}


def _index():
    return BenchmarkIndex([BENCH], ["calculate_triangle_area"])


def _oasst(**overrides):
    row = {
        "message_id": "m1",
        "parent_id": None,
        "role": "prompter",
        "lang": "en",
        "review_result": True,
        "deleted": False,
        "synthetic": False,
        "text": " Explain photosynthesis. ",
    }
    return {**row, **overrides}


def test_oasst2_keeps_only_reviewed_english_human_roots():
    rows = [
        _oasst(),
        _oasst(message_id="m2", parent_id="m1"),
        _oasst(message_id="m3", role="assistant"),
        _oasst(message_id="m4", lang="de"),
        _oasst(message_id="m5", review_result=None),
        _oasst(message_id="m6", deleted=True),
        _oasst(message_id="m7", synthetic=True),
    ]
    assert oasst2_prompts(rows) == [Prompt("oasst2-m1", "oasst2", "Explain photosynthesis.")]


def test_gsm8k_ids_are_split_indexes():
    assert [p.id for p in gsm8k_prompts([{"question": "a"}, {"question": "b"}])] == ["gsm8k_train-0", "gsm8k_train-1"]


def test_hermes_takes_the_human_turn_and_the_openai_tools():
    row = {
        "id": "h1",
        "tools": json.dumps([TOOL]),
        "conversations": [
            {"from": "system", "value": "Hermes tool format"},
            {"from": "human", "value": "Weather in Paris?"},
            {"from": "gpt", "value": "<tool_call>...</tool_call>"},
        ],
    }
    bad = {**row, "id": "h2", "tools": json.dumps([{"name": "no_type"}])}
    assert hermes_prompts([row, bad]) == [Prompt("hermes_tools-h1", "hermes_tools", "Weather in Paris?", [TOOL])]


def test_the_benchmark_check_names_each_reason():
    index = _index()
    copy = "WRITE a poem, about the sea in exactly four lines; and do not use any commas at all!"
    window = " ".join(BENCH.split()[:GRAM_WORDS])
    assert index.drop_reason(Prompt("a", "s", copy)) == SAME_TEXT
    assert index.drop_reason(Prompt("b", "s", f"Please: {window} and more words here")) == SHARED_SEQUENCE
    short = " ".join(BENCH.split()[: GRAM_WORDS - 1])
    assert index.drop_reason(Prompt("c", "s", f"{short} unrelated tail words follow now")) is None
    tool = {"type": "function", "function": {"name": "Calculate_Triangle_Area"}}
    assert index.drop_reason(Prompt("d", "s", "Area of a triangle?", [tool])) == BFCL_NAME
    assert index.drop_reason(Prompt("e", "s", "Weather in Paris?", [TOOL])) is None


def test_screen_counts_drops_and_keeps_order():
    prompts = [
        Prompt("1", "s", "First prompt."),
        Prompt("2", "s", BENCH),
        Prompt("3", "s", "first   PROMPT"),
        Prompt("4", "s", "x" * 6001),
        Prompt("5", "s", "Second prompt."),
    ]
    kept, dropped = screen(prompts, _index())
    assert [p.id for p in kept] == ["1", "5"]
    assert dropped == {SAME_TEXT: 1, DUPLICATE: 1, TOO_LONG: 1}


def test_draw_is_seeded_by_ids_alone():
    prompts = [Prompt(str(i), "s", f"p{i}") for i in range(50)]
    first = draw(prompts, 10)
    assert len(first) == 10
    assert draw(list(reversed(prompts)), 10) == first
    assert draw(prompts, 10, seed=1) != first


def test_record_holds_tools_as_a_json_string():
    assert prompt_record(Prompt("a", "s", "hi"))["tools"] is None
    record = prompt_record(Prompt("b", "s", "hi", [TOOL]))
    assert json.loads(record["tools"]) == [TOOL]
    assert record["messages"] == [{"role": "user", "content": "hi"}]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
