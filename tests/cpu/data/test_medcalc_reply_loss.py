#!/usr/bin/env python
"""The reply-loss check scores only a row's reply, split after its thinking-off generation prompt, and weighs each set's
mean by tokens, overall and per calculator."""

import pytest

from scripts.before_training.medcalc.score_reply_loss import reply_token_ids, summarize


class _CharTokenizer:
    """One token per character over a template that writes the empty think block before a reply."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, enable_thinking=True):
        text = "".join(f"<{message['role']}>{message['content']}</>" for message in messages)
        if add_generation_prompt:
            text += "<assistant>" + ("<think>\n" if enable_thinking else "<think></think>")
        return text.replace("<assistant>", "<assistant><think></think>") if not add_generation_prompt else text

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(char) for char in text]}


def test_only_the_reply_after_the_thinking_off_prompt_is_scored():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "ab"},
    ]

    ids, start = reply_token_ids(_CharTokenizer(), messages)

    assert "".join(map(chr, ids[start:])) == "ab</>"
    assert "".join(map(chr, ids[:start])).endswith("<assistant><think></think>")


def test_a_row_that_renders_off_its_generation_prompt_is_refused():
    class _Thinking(_CharTokenizer):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, enable_thinking=True):
            return super().apply_chat_template(messages, tokenize, add_generation_prompt, True)

    messages = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "ab"}]

    with pytest.raises(ValueError, match="thinking-off generation prompt"):
        reply_token_ids(_Thinking(), messages)


def test_means_weigh_each_row_by_its_tokens():
    scores = [
        {"id": "a", "calculator": "X", "loss": 3.0, "tokens": 3},
        {"id": "b", "calculator": "X", "loss": 1.0, "tokens": 1},
        {"id": "c", "calculator": "Y", "loss": 4.0, "tokens": 2},
    ]

    summary = summarize(scores)

    assert summary["overall"] == {"rows": 3, "tokens": 6, "mean_loss": 8.0 / 6}
    assert summary["by_calculator"]["X"] == {"rows": 2, "tokens": 4, "mean_loss": 1.0}
    assert summary["by_calculator"]["Y"]["mean_loss"] == 2.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
