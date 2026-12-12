#!/usr/bin/env python
"""The Qwen3.5-9B non-thinking MedCalc recipe trains the rows as the eval samples them with thinking off: a reply with
empty reasoning renders as an empty think block then the answer, the thinking-off generation prompt ends where that
answer starts, and the recipe matches the thinking recipe in everything but its rows, the column that carries the
replay rows' tools, its LoRA targets and its output. The targets add the Gated DeltaNet projections of Qwen3.5-9B's
linear-attention layers to the thinking recipe's, and nothing else; the wide recipe file holds the same settings under
its own output directory."""

import re
from pathlib import Path

import pytest
import yaml
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPES = REPO_ROOT / "examples" / "sft" / "qwen3_5"
RECIPE = RECIPES / "qwen3.5-9b-medcalc-nothink-lora.yaml"
WIDE_RECIPE = RECIPES / "qwen3.5-9b-medcalc-nothink-wide-lora.yaml"
THINKING_RECIPE = RECIPES / "qwen3.5-9b-medcalc-risk-lora.yaml"
REGISTRATION = REPO_ROOT / "competition" / "results" / "medcalc-base-mix-2026-12-12" / "REGISTRATION.md"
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


def test_the_recipe_differs_from_the_thinking_recipe_only_in_its_rows_tools_targets_and_output():
    nothink = _recipe(RECIPE)
    thinking = _recipe(THINKING_RECIPE)
    differing = {key for key in nothink.keys() | thinking.keys() if nothink.get(key) != thinking.get(key)}
    assert differing == {"dataset", "lora_target_modules", "output_dir", "tools_field"}


def test_the_assistant_marker_opens_the_reply_once():
    rendered = _render([*_prompt(), {"role": "assistant", "content": ANSWER, "reasoning_content": ""}])
    assert rendered.count(_recipe(RECIPE)["assistant_message_template"]) == 1


def _module_names() -> list[str]:
    """Qwen3.5-9B's language-model modules by the module names of its checkpoint: 32 layers, every fourth one full
    attention and the rest Gated DeltaNet, then the MTP head, the vision tower and the output head."""
    names = []
    for layer in range(32):
        prefix = f"model.language_model.layers.{layer}"
        if layer % 4 == 3:
            names += [f"{prefix}.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
        else:
            names += [
                f"{prefix}.linear_attn.{name}"
                for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "conv1d", "out_proj")
            ]
        names += [f"{prefix}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
    return [
        *names,
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.mlp.gate_proj",
        "model.visual.blocks.0.attn.qkv",
        "lm_head",
    ]


def _targeted(recipe: Path) -> set[str]:
    """The modules PEFT adapts for the recipe's target regex, which it matches against the whole name."""
    regex = _recipe(recipe)["lora_target_modules"]
    return {name for name in _module_names() if re.fullmatch(regex, name)}


def test_the_wide_recipe_file_differs_from_the_nothink_recipe_only_in_its_output():
    wide = _recipe(WIDE_RECIPE)
    nothink = _recipe(RECIPE)
    differing = {key for key in wide.keys() | nothink.keys() if wide.get(key) != nothink.get(key)}
    assert differing == {"output_dir"}


def test_the_recipe_adds_exactly_the_three_projections_of_each_linear_attention_layer():
    added = _targeted(RECIPE) - _targeted(THINKING_RECIPE)
    assert _targeted(THINKING_RECIPE) <= _targeted(RECIPE)
    assert added == {
        f"model.language_model.layers.{layer}.linear_attn.{name}"
        for layer in range(32)
        if layer % 4 != 3
        for name in ("in_proj_qkv", "in_proj_z", "out_proj")
    }
    assert len(added) == 72


def test_the_recipe_adapts_every_full_attention_projection_and_leaves_the_small_ones_frozen():
    targeted = _targeted(RECIPE)
    for layer in range(3, 32, 4):
        assert {
            f"model.language_model.layers.{layer}.self_attn.{name}"
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        } <= targeted
    assert not {name for name in targeted if name.endswith(("in_proj_a", "in_proj_b", "conv1d"))}
    assert not {name for name in targeted if name.startswith(("mtp.", "model.visual.", "lm_head"))}
    assert len(targeted) == 200


def test_the_registration_names_the_regex_the_recipe_trains_with():
    assert _recipe(RECIPE)["lora_target_modules"] in REGISTRATION.read_text(encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
