#!/usr/bin/env python
"""The token counter loads the tokenizer of the model it is given, renders the chat and its tools through the model's
chat template as token ids, and counts them; an empty chat counts zero without rendering."""

import pytest

from scripts.before_training.medcalc import token_counts


class _Tokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return {"input_ids": list(range(3 * len(messages)))}


def _install(monkeypatch: pytest.MonkeyPatch) -> tuple[_Tokenizer, list[str]]:
    tokenizer, loaded = _Tokenizer(), []

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(model: str) -> _Tokenizer:
            loaded.append(model)
            return tokenizer

    monkeypatch.setattr(token_counts, "AutoTokenizer", _AutoTokenizer)
    return tokenizer, loaded


def test_the_counter_loads_the_given_model_and_counts_the_rendered_ids(monkeypatch):
    tokenizer, loaded = _install(monkeypatch)
    count = token_counts.build_token_counter("Qwen/Qwen3.5-9B")
    assert loaded == ["Qwen/Qwen3.5-9B"]
    assert count([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], []) == 6
    assert tokenizer.calls[0]["tokenize"] is True
    assert tokenizer.calls[0]["return_dict"] is True
    assert tokenizer.calls[0]["tools"] == []


def test_the_counter_passes_the_tools_to_the_template(monkeypatch):
    tokenizer, _ = _install(monkeypatch)
    tools = [{"type": "function", "function": {"name": "f"}}]
    token_counts.build_token_counter("m")([{"role": "user", "content": "a"}], tools)
    assert tokenizer.calls[0]["tools"] == tools


def test_an_empty_chat_counts_zero_without_rendering(monkeypatch):
    tokenizer, _ = _install(monkeypatch)
    assert token_counts.build_token_counter("m")([], []) == 0
    assert tokenizer.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
