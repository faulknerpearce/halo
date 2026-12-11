#!/usr/bin/env python
"""The Qwen3.5-9B non-thinking MedCalc recipe trains the rows as the eval samples them with thinking off: a reply with
empty reasoning renders as an empty think block then the answer, the thinking-off generation prompt ends where that
answer starts, and the recipe matches the thinking recipe in everything but its rows, the column that carries the
replay rows' tools, and its output."""

from pathlib import Path

import pytest
import yaml
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPES = REPO_ROOT / "examples" / "sft" / "qwen3_5"
RECIPE = RECIPES / "qwen3.5-9b-medcalc-nothink-lora.yaml"
TEMPLATE = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"
ANSWER = 'The HEART score is 2 + 1 + 2 + 1 + 0.\n\n{"answer": 6}'


def _raise(message: str) -> None:
    raise TemplateError(message)


def _render(messages: list[dict], add_generation_prompt: bool = False, **variables) -> str:
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = _raise
    template = environment.from_string(TEMPLATE.read_text(encoding="utf-8"))
    return template.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=None, **variables)


def _prompt() -> list[dict]:
    return [
        {"role": "system", "content": "You are a helpful assistant for calculating a score."},
        {"role": "user", "content": "Here is the patient note:\nA 61-year-old with chest pain."},
    ]


def _recipe(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("reply", [{"reasoning_content": ""}, {}], ids=["empty-reasoning", "no-reasoning"])
def test_an_empty_reasoning_reply_renders_as_the_thinking_off_prompt_then_the_answer(reply):
    prompt = _render(_prompt(), add_generation_prompt=True, enable_thinking=False)
    rendered = _render([*_prompt(), {"role": "assistant", "content": ANSWER, **reply}])
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert rendered == prompt + ANSWER + "<|im_end|>\n"


def test_the_thinking_on_prompt_does_not_prefix_a_non_thinking_row():
    prompt = _render(_prompt(), add_generation_prompt=True)
    rendered = _render([*_prompt(), {"role": "assistant", "content": ANSWER, "reasoning_content": ""}])
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert not rendered.startswith(prompt + ANSWER)


def test_the_recipe_differs_from_the_thinking_recipe_only_in_its_rows_tools_and_output():
    nothink = _recipe(RECIPE)
    thinking = _recipe(RECIPES / "qwen3.5-9b-medcalc-risk-lora.yaml")
    differing = {key for key in nothink.keys() | thinking.keys() if nothink.get(key) != thinking.get(key)}
    assert differing == {"dataset", "output_dir", "tools_field"}


def test_the_assistant_marker_opens_the_reply_once():
    rendered = _render([*_prompt(), {"role": "assistant", "content": ANSWER, "reasoning_content": ""}])
    assert rendered.count(_recipe(RECIPE)["assistant_message_template"]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
