#!/usr/bin/env python
"""The shared vLLM generate sends one request per chat with its own seed, renders with the thinking switch it was built
with, passes a LoRA request only when it has one, and reads a reply as the thinking mode says."""

import sys
import types
from types import SimpleNamespace

import pytest

from scripts.environments.inference.qwen_vllm import build_reply, build_vllm_generate, build_vllm_tool_generate


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 151645


class _FakeLLM:
    """Answers every chat with ``text`` and ``finish_reason``; records the chat call."""

    def __init__(self, text: str, finish_reason: str = "stop") -> None:
        self.text, self.finish_reason = text, finish_reason
        self.calls: list[dict] = []

    def get_tokenizer(self):
        return _Tokenizer()

    def generate(self, prompts, params, **kwargs):
        self.calls.append({"prompts": prompts, "params": params, **kwargs})
        completion = SimpleNamespace(text=self.text, token_ids=[1] * 9, finish_reason=self.finish_reason)
        return [SimpleNamespace(outputs=[completion]) for _ in prompts]

    def chat(self, chats, params, **kwargs):
        self.calls.append({"chats": chats, "params": params, **kwargs})
        completion = SimpleNamespace(text=self.text, token_ids=[1] * 9, finish_reason=self.finish_reason)
        return [SimpleNamespace(outputs=[completion]) for _ in chats]


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))


CHATS = [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]


def test_each_chat_gets_its_own_seed_and_the_thinking_switch_the_generate_was_built_with():
    llm = _FakeLLM("thought\n</think>\n\n4")
    replies = build_vllm_generate(llm, 100, thinking=True)(CHATS, [5, 6])
    call = llm.calls[0]
    assert [params["seed"] for params in call["params"]] == [5, 6]
    assert call["chat_template_kwargs"] == {"enable_thinking": True}
    assert [(reply.thinking, reply.text, reply.tokens, reply.finished) for reply in replies] == [
        ("thought", "4", 9, True)
    ] * 2
    build_vllm_generate(llm, 100, thinking=False)(CHATS, [5, 6])
    assert llm.calls[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_lora_request_is_passed_only_when_there_is_one():
    llm, adapter = _FakeLLM("4"), object()
    build_vllm_generate(llm, 100, thinking=False)(CHATS, [1, 2])
    build_vllm_generate(llm, 100, thinking=False, lora_request=adapter)(CHATS, [1, 2])
    assert "lora_request" not in llm.calls[0]
    assert llm.calls[1]["lora_request"] is adapter


def test_a_reply_is_finished_only_when_vllm_stopped_it_and_reads_as_the_mode_says():
    cut = SimpleNamespace(text="four", token_ids=[1] * 9, finish_reason="length")
    assert build_reply(cut, thinking=False) == ("", "four", 9, False)
    assert build_reply(cut, thinking=True) == ("four", "", 9, False)


class _Renderer:
    """Renders a request as the text of its messages and the names of its tools."""

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt, **kwargs):
        assert (tokenize, add_generation_prompt) == (False, True)
        names = ",".join(tool["function"]["name"] for tool in tools)
        return f"{messages[-1]['content']}|{names}|{kwargs['enable_thinking']}"


def test_each_tool_request_is_rendered_with_its_own_tools_and_drawn_under_its_own_seed():
    llm = _FakeLLM("<tool_call>")
    requests = [
        ([{"role": "user", "content": "a"}], [{"function": {"name": "f"}}]),
        ([{"role": "user", "content": "b"}], [{"function": {"name": "g"}}, {"function": {"name": "h"}}]),
    ]
    replies = build_vllm_tool_generate(llm, _Renderer(), 50, thinking=False)(requests, [3, 4])
    call = llm.calls[0]
    assert call["prompts"] == ["a|f|False", "b|g,h|False"]
    assert [params["seed"] for params in call["params"]] == [3, 4]
    assert [reply.text for reply in replies] == ["<tool_call>"] * 2
    assert "lora_request" not in call


def test_a_tool_request_passes_the_lora_request_when_there_is_one():
    llm, adapter = _FakeLLM("x"), object()
    request = [([{"role": "user", "content": "a"}], [{"function": {"name": "f"}}])]
    build_vllm_tool_generate(llm, _Renderer(), 50, thinking=False, lora_request=adapter)(request, [1])
    assert llm.calls[0]["lora_request"] is adapter


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
