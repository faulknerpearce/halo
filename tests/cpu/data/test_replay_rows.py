#!/usr/bin/env python
"""A replay reply becomes a training row only when it ended its turn, calls only offered functions when its prompt
offered tools (and none otherwise), and renders back as exactly the prompt and reply the model wrote; each source then
gives its share in a seeded order."""

import json

import pytest

from scripts.before_training.replay.build_replay_rows import (
    CALL_WITHOUT_TOOLS,
    CAPPED,
    MALFORMED_CALL,
    NO_CALL,
    NOT_REPRODUCED,
    UNKNOWN_FUNCTION,
    build_row,
    build_rows,
    parse_tool_calls,
    select_rows,
    typed_value,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "book",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "nights": {"type": "integer"}, "tags": {"type": "array"}},
            },
        },
    }
]
CALL = '<tool_call>\n<function=book>\n<parameter=city>\nParis\n</parameter>\n<parameter=nights>\n3\n</parameter>\n<parameter=tags>\n["a", "b"]\n</parameter>\n</function>\n</tool_call>'


def _render(messages, tools):
    """Writes a row the way Qwen3.5's template does, for the parts these tests use."""
    user, assistant = messages
    text = f"P:{user['content']}|{assistant['content'].strip()}"
    for index, call in enumerate(assistant.get("tool_calls", [])):
        sep = ("\n\n" if assistant["content"] else "") if index == 0 else "\n"
        text += f"{sep}<tool_call>\n<function={call['function']['name']}>\n"
        for name, value in json.loads(call["function"]["arguments"]).items():
            text += f"<parameter={name}>\n{value if isinstance(value, str) else json.dumps(value)}\n</parameter>\n"
        text += "</function>\n</tool_call>"
    return text + "<|im_end|>\n"


def _prompt(pid="p1", source="oasst2", tools=None):
    return {"id": pid, "source": source, "messages": [{"role": "user", "content": "q"}], "tools": tools}


def _sample(reply, pid="p1", finished=True):
    return {"id": pid, "prompt": "P:q|", "reply": reply, "finished": finished}


def test_typed_value_follows_the_schema():
    assert typed_value("3", {"type": "integer"}) == 3
    assert typed_value("3", {"type": "string"}) == "3"
    assert typed_value("[1]", {"type": ["array", "null"]}) == [1]
    assert typed_value("not json", {"type": "object"}) == "not json"
    assert typed_value("x", None) == "x"


def test_parse_reads_content_and_typed_calls():
    content, calls = parse_tool_calls(f"Booking now.\n\n{CALL}\n{CALL}", TOOLS)
    assert content == "Booking now."
    assert len(calls) == 2
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris", "nights": 3, "tags": ["a", "b"]}


def test_a_plain_reply_is_kept_when_it_renders_back():
    row, reason = build_row(_prompt(), _sample("An answer."), _render)
    assert reason is None
    assert row["messages"][-1] == {"role": "assistant", "content": "An answer."}
    assert row["tools"] is None


def test_a_tool_reply_is_kept_with_structured_calls():
    row, reason = build_row(_prompt(source="hermes_tools", tools=json.dumps(TOOLS)), _sample(CALL), _render)
    assert reason is None
    assistant = row["messages"][-1]
    assert assistant["content"] == ""
    assert assistant["tool_calls"][0]["function"]["name"] == "book"


@pytest.mark.parametrize(
    ("tools", "sample", "reason"),
    [
        (None, _sample("cut", finished=False), CAPPED),
        (None, _sample(CALL), CALL_WITHOUT_TOOLS),
        (json.dumps(TOOLS), _sample("I cannot call anything."), NO_CALL),
        (json.dumps(TOOLS), _sample(CALL + "\ntrailing words"), MALFORMED_CALL),
        (json.dumps(TOOLS), _sample(CALL.replace("=book>", "=other>")), UNKNOWN_FUNCTION),
        (None, _sample("  padded reply  "), NOT_REPRODUCED),
        (json.dumps(TOOLS), _sample(CALL.replace("\n3\n", "\n1e3\n")), NOT_REPRODUCED),
    ],
)
def test_each_drop_names_its_reason(tools, sample, reason):
    assert build_row(_prompt(tools=tools), sample, _render) == (None, reason)


def test_build_rows_reports_per_source_and_keeps_shares():
    prompts = [_prompt(f"a{i}") for i in range(4)] + [_prompt("t0", "hermes_tools", json.dumps(TOOLS))]
    samples = [_sample("ok", f"a{i}") for i in range(3)] + [_sample("x", "a3", finished=False), _sample(CALL, "t0")]
    rows, report = build_rows(prompts, samples, _render, {"oasst2": 2, "hermes_tools": 5})
    assert [row["source"] for row in rows] == ["oasst2", "oasst2", "hermes_tools"]
    assert report["oasst2"] == {"replies": 4, "dropped": {CAPPED: 1}, "passed": 3, "chosen": 2}
    assert report["hermes_tools"] == {"replies": 1, "dropped": {}, "passed": 1, "chosen": 1}


def test_select_is_seeded_by_ids_alone():
    rows = [{"id": str(i), "source": "s"} for i in range(20)]
    assert select_rows(rows, {"s": 5}) == select_rows(list(reversed(rows)), {"s": 5})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
