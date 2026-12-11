"""Token counts of a rendered chat, for the MedCalc row builders: how long a row is under the recipe's model."""

from collections.abc import Callable

from transformers import AutoTokenizer

# Tokens of a rendered chat: the model's own template over ``(messages, tools)``.
CountTokens = Callable[[list[dict], list[dict]], int]


def build_token_counter(model: str) -> CountTokens:
    """A counter of the tokens ``model``'s chat template renders for a chat and its tools; an empty chat counts 0."""
    tokenizer = AutoTokenizer.from_pretrained(model)

    def count(messages: list[dict], tools: list[dict]) -> int:
        if not messages:
            return 0
        rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=True)
        return len(rendered["input_ids"])

    return count
