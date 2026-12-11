#!/usr/bin/env python
"""A replay prompt reaches the chat template with its tools and thinking off, and a sampled reply is kept up to its
end-of-turn marker, so the rows builder compares the model's own text."""

import json

import pytest

from scripts.before_training.replay.sample_replay_vllm import build_record, find_done, render_prompt

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]


class _Tokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "rendered"


def _row(tools=None):
    return {"id": "a", "source": "s", "messages": [{"role": "user", "content": "hi"}], "tools": tools}


def test_render_passes_tools_and_turns_thinking_off():
    tokenizer = _Tokenizer()
    assert render_prompt(tokenizer, _row(json.dumps(TOOLS))) == "rendered"
    render_prompt(tokenizer, _row())
    (messages, with_tools), (_, without) = tokenizer.calls
    assert messages == [{"role": "user", "content": "hi"}]
    assert with_tools == {"tools": TOOLS, "add_generation_prompt": True, "tokenize": False, "enable_thinking": False}
    assert without["tools"] is None


def test_record_cuts_the_reply_at_the_end_of_turn():
    record = build_record(_row(), "p", "Hello.<|im_end|>\n", 4, True)
    assert record == {"id": "a", "source": "s", "prompt": "p", "reply": "Hello.", "tokens": 4, "finished": True}


def test_find_done_reads_ids(tmp_path):
    path = tmp_path / "samples.jsonl"
    assert find_done(path) == set()
    path.write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n", encoding="utf-8")
    assert find_done(path) == {"a", "b"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
