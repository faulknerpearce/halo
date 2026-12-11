#!/usr/bin/env python
"""The Qwen3.5-9B MedCalc recipe trains the rows as the eval samples them: the chat template renders a row's reply as a
thinking block then the answer, the generation prompt ends where that block opens, the recipe's assistant marker starts
the reply, and its LoRA pattern reaches the language model's attention and MLP projections and nothing else."""

import re
from pathlib import Path

import pytest
import yaml
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from scripts.before_training.medcalc.build_answer_rows import build_answer_chat

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "examples" / "sft" / "qwen3_5" / "qwen3.5-9b-medcalc-risk-lora.yaml"
TEMPLATE = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"


def _raise(message: str) -> None:
    raise TemplateError(message)


def _render(messages: list[dict], add_generation_prompt: bool = False) -> str:
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = _raise
    template = environment.from_string(TEMPLATE.read_text(encoding="utf-8"))
    return template.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=None)


def _row() -> dict:
    source = {
        "Row Number": "7",
        "Calculator Name": "HEART",
        "Category": "risk",
        "Patient Note": "A 61-year-old with chest pain.",
        "Question": "What is the HEART score?",
        "Ground Truth Explanation": "  History 2, ECG 1, age 2, risk 1, troponin 0.  ",
        "Ground Truth Answer": "6",
    }
    return build_answer_chat(source, "6")


def _recipe() -> dict:
    return yaml.safe_load(RECIPE.read_text(encoding="utf-8"))


def test_the_reply_renders_as_a_thinking_block_then_the_answer_json():
    messages = _row()["messages"]
    rendered = _render(messages)
    assert rendered.endswith(
        "<|im_start|>assistant\n<think>\nHistory 2, ECG 1, age 2, risk 1, troponin 0.\n</think>\n\n"
        '{"answer": "6"}<|im_end|>\n'
    )
    assert rendered.startswith("<|im_start|>system\n")


def test_the_generation_prompt_ends_where_the_thinking_block_opens_and_prefixes_the_row():
    messages = _row()["messages"]
    prompt = _render(messages[:2], add_generation_prompt=True)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert _render(messages).startswith(prompt)


def test_the_assistant_marker_opens_the_reply_once_and_the_recipe_leaves_the_template_to_the_checkpoint():
    recipe = _recipe()
    rendered = _render(_row()["messages"])
    assert rendered.count(recipe["assistant_message_template"]) == 1
    assert "chat_template" not in recipe
    assert "reasoning_effort_field" not in recipe


def test_the_lora_pattern_reaches_the_language_models_attention_and_mlp_and_nothing_else():
    pattern = re.compile(_recipe()["lora_target_modules"])
    layer = "model.language_model.layers.3"
    for module in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        assert pattern.fullmatch(f"{layer}.{module}")
    for module in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        assert pattern.fullmatch(f"{layer}.{module}")
    for other in (
        f"{layer}.linear_attn.in_proj_qkv",
        f"{layer}.linear_attn.out_proj",
        "model.visual.blocks.0.mlp.linear_fc1",
        "model.visual.merger.linear_fc1",
        "lm_head",
    ):
        assert not pattern.fullmatch(other)


def test_the_recipe_trains_the_hub_checkpoint_as_the_multimodal_class():
    recipe = _recipe()
    assert recipe["model_name_or_path"] == "Qwen/Qwen3.5-9B"
    assert "text_only_model" not in recipe
    assert recipe["use_peft"] is True
    assert recipe["conversation_field"] == "messages"


def test_the_recipe_trains_two_epochs_at_the_gentle_rate_and_saves_each_epoch():
    recipe = _recipe()
    assert (recipe["num_train_epochs"], recipe["gradient_accumulation_steps"]) == (2.0, 4)
    assert recipe["learning_rate"] == 1.0e-04
    assert (recipe["save_strategy"], recipe["save_total_limit"]) == ("epoch", 2)
    assert "save_steps" not in recipe


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
