"""Qwen3.5's turn markers, the settings every MedCalc reply is drawn with and the parse of one sampled reply into its
thinking and text, with no model or toolkit import, so any image that decodes Qwen's replies can read them. With
thinking on, the generation prompt ends at ``<think>\\n``, so a reply reads ``{thinking}\\n</think>\\n\\n{text}`` and
then ``<|im_end|>``; text before the closing tag is thinking, and a reply that never closes it has no text. With
thinking off, the prompt already holds an empty think block and the reply is the text."""

import hashlib
from typing import NamedTuple

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
END_TURN = "<|im_end|>"
PAD_TOKEN = "<|endoftext|>"

# The settings every MedCalc reply is drawn with, in the sampler and in the eval alike: the model card's sampling for
# reasoning tasks, which it gives alike for thinking and non-thinking mode.
TEMPERATURE, TOP_P, TOP_K, PRESENCE_PENALTY = 1.0, 0.95, 20, 1.5
REPLY_SEED = 20261211


class Reply(NamedTuple):
    """One sampled reply as written: its thinking and text, its token count and whether the model ended its turn (a
    reply cut at the token cap has not)."""

    thinking: str
    text: str
    tokens: int
    finished: bool


def build_chat_template_kwargs(thinking: bool) -> dict[str, bool]:
    """The chat template's thinking switch."""
    return {"enable_thinking": thinking}


def build_sampling_kwargs(max_new_tokens: int, seed: int, end_id: int) -> dict:
    """The ``SamplingParams`` arguments of one reply: the shared settings, its token cap and seed, and a stop on the
    end-of-turn token (id ``end_id``) with special tokens kept so the parse reads the closing think tag."""
    return {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "presence_penalty": PRESENCE_PENALTY,
        "max_tokens": max_new_tokens,
        "seed": seed,
        "stop_token_ids": [end_id],
        "skip_special_tokens": False,
    }


def build_seed(item_id: str, sample: int) -> int:
    """The sampling seed of one reply, from its item and sample number alone."""
    return int.from_bytes(hashlib.sha256(f"{REPLY_SEED}:{item_id}:{sample}".encode()).digest()[:4], "big") % 2**31


def parse_qwen_reply(decoded: str, thinking: bool = True) -> tuple[str, str]:
    """``(thinking, text)`` from one sampled reply, its end-of-turn marker and anything after it dropped. With thinking
    on, a reply that never closes the think tag has no text; with it off, such a reply is all text."""
    body = decoded.split(END_TURN)[0].split(PAD_TOKEN)[0]
    thought, closed, text = body.partition(THINK_CLOSE)
    if not closed and not thinking:
        return "", body.strip()
    return thought.strip().removeprefix(THINK_OPEN).strip(), text.strip() if closed else ""
