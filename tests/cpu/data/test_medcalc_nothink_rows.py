#!/usr/bin/env python
"""Thinking-off MedCalc rows hold the explanation and the answer JSON as one content message with no reasoning, render
through the Qwen3.5 chat template as the generation prompt with thinking off followed by that content, keep the
prompt and every other field of the row, and are refused when a row has no explanation or no answer JSON."""

import hashlib
import json
from pathlib import Path

import pytest
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from scripts.before_training.medcalc.build_answer_rows import build_answer_chat
from scripts.before_training.medcalc.nothink_rows import build_nothink_row, main
from scripts.environments.inference.medcalc_grade import grade_medcalc

TEMPLATE = Path(__file__).resolve().parents[3] / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"
EXPLANATION = "History 2, ECG 1, age 2, risk 1, troponin 0."


def _raise(message: str) -> None:
    raise TemplateError(message)


def _render(messages: list[dict], **variables) -> str:
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = _raise
    template = environment.from_string(TEMPLATE.read_text(encoding="utf-8"))
    return template.render(messages=messages, tools=None, **variables)


def _row(number: int = 7) -> dict:
    source = {
        "Row Number": str(number),
        "Calculator Name": "HEART",
        "Category": "risk",
        "Patient Note": "A 61-year-old with chest pain.",
        "Question": "What is the HEART score?",
        "Ground Truth Explanation": f"  {EXPLANATION}  ",
        "Ground Truth Answer": "6",
    }
    return build_answer_chat(source, "6")


def test_the_reply_is_the_explanation_a_newline_and_the_answer_json_with_no_reasoning():
    row = _row()
    built = build_nothink_row(row)
    assert built["messages"][2] == {"role": "assistant", "content": f'{EXPLANATION}\n{{"answer": "6"}}'}
    assert built["messages"][:2] == row["messages"][:2]
    assert {key: value for key, value in built.items() if key != "messages"} == {
        key: value for key, value in row.items() if key != "messages"
    }
    gold = {"type": "integer", "answer": "6", "lower": "6", "upper": "6"}
    assert grade_medcalc({"gold": gold}, {"text": built["messages"][2]["content"]}) == "right"


def test_the_row_renders_as_the_thinking_off_generation_prompt_then_the_reply():
    messages = build_nothink_row(_row())["messages"]
    prompt = _render(messages[:2], add_generation_prompt=True, enable_thinking=False)
    rendered = _render(messages)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert rendered == f'{prompt}{EXPLANATION}\n{{"answer": "6"}}<|im_end|>\n'
    assert rendered.count("<think>") == 1
    assert rendered.count("<|im_start|>assistant\n") == 1


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ({"role": "assistant", "reasoning_content": "  ", "content": '{"answer": "6"}'}, "no explanation"),
        ({"role": "assistant", "content": '{"answer": "6"}'}, "no explanation"),
        ({"role": "assistant", "reasoning_content": EXPLANATION, "content": "six"}, "no answer JSON"),
    ],
)
def test_a_row_without_an_explanation_or_an_answer_is_refused(reply, message):
    row = _row()
    row["messages"][2] = reply
    with pytest.raises(ValueError, match=message):
        build_nothink_row(row)


def test_the_command_writes_the_rows_and_a_manifest_that_names_their_hash(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(_row(number)) + "\n" for number in (7, 8, 9)), encoding="utf-8")
    assert main(["--rows", str(source), "--out", str(tmp_path / "out"), "--name", "explain"]) == 0
    written = (tmp_path / "out" / "explain.jsonl").read_text(encoding="utf-8")
    manifest = json.loads((tmp_path / "out" / "explain-manifest.json").read_text(encoding="utf-8"))
    assert [json.loads(line)["id"] for line in written.splitlines()] == [f"medcalc-train-{n}" for n in (7, 8, 9)]
    assert manifest["rows"] == 3
    assert manifest["rows_by_calculator"] == {"HEART": 3}
    assert manifest["rows_sha256"] == hashlib.sha256(written.encode()).hexdigest()
    assert manifest["source_rows_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
