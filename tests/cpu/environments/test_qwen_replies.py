#!/usr/bin/env python
"""A sampled Qwen reply splits at the closing think tag into its thinking and its text; a reply that never closes the
tag is all thinking, and its end-of-turn marker and any padding after it are dropped."""

import pytest

from scripts.environments.inference.qwen_replies import (
    END_TURN,
    PAD_TOKEN,
    build_chat_template_kwargs,
    build_sampling_kwargs,
    build_seed,
    parse_qwen_reply,
)


def test_a_closed_think_block_splits_the_thinking_from_the_text():
    reply = 'History 2, age 2.\n</think>\n\n{"answer": "4"}' + END_TURN
    assert parse_qwen_reply(reply) == ("History 2, age 2.", '{"answer": "4"}')


def test_a_reply_that_never_closes_the_tag_is_all_thinking_and_has_no_text():
    assert parse_qwen_reply("Step one adds 2.\nStep two adds") == ("Step one adds 2.\nStep two adds", "")
    assert parse_qwen_reply(f"Done thinking.{END_TURN}") == ("Done thinking.", "")


def test_a_reopened_think_tag_is_not_part_of_the_thinking():
    assert parse_qwen_reply("<think>\nsum is 4\n</think>\n\n4" + END_TURN) == ("sum is 4", "4")


def test_text_after_the_end_of_turn_or_padding_is_dropped():
    assert parse_qwen_reply(f"a\n</think>\n\nB{END_TURN}\nextra</think>c") == ("a", "B")
    assert parse_qwen_reply(f"a\n</think>\n\nB{PAD_TOKEN}{PAD_TOKEN}") == ("a", "B")


def test_an_empty_thinking_block_has_empty_thinking():
    assert parse_qwen_reply('\n</think>\n\n{"answer": "1"}') == ("", '{"answer": "1"}')


def test_every_reply_is_drawn_with_the_shared_thinking_settings_and_its_own_seed_and_cap():
    kwargs = build_sampling_kwargs(3072, 7, 248046)
    assert kwargs == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "max_tokens": 3072,
        "seed": 7,
        "stop_token_ids": [248046],
        "skip_special_tokens": False,
    }
    assert build_chat_template_kwargs(True) == {"enable_thinking": True}
    assert build_chat_template_kwargs(False) == {"enable_thinking": False}


def test_a_reply_without_the_closing_tag_is_all_text_when_thinking_is_off():
    assert parse_qwen_reply('{"answer": "4"}' + END_TURN, thinking=False) == ("", '{"answer": "4"}')
    assert parse_qwen_reply("a\n</think>\n\nB" + END_TURN, thinking=False) == ("a", "B")


def test_a_reply_seed_depends_on_its_item_and_sample_only():
    assert build_seed("medcalc-1", 1) == build_seed("medcalc-1", 1)
    seeds = {build_seed(f"medcalc-{n}", s) for n in range(20) for s in (1, 2, 3)}
    assert len(seeds) == 60
    assert all(0 <= seed < 2**31 for seed in seeds)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
