#!/usr/bin/env python
"""The self-distillation sampler draws notes by calculator in proportion and in a seeded order, writes every reply with
its thinking, text and parsed answer, gives a reply the same seed however its batch falls, and answers only what a
rerun is missing; its vLLM generate stops on the end-of-turn token and marks a reply finished only when vLLM stopped it
there; the command renders with thinking off and a 4,096-token cap unless told otherwise."""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from scripts.before_training.medcalc.sample_own_vllm import main, sample_replies, select_notes
from scripts.environments.inference.qwen_replies import END_TURN, Reply
from scripts.environments.inference.qwen_vllm import build_vllm_generate


def _row(number: int, calculator: str = "HEART") -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "category": "risk",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "reasoning_content": "explanation", "content": '{"answer": "4"}'},
        ],
    }


def test_notes_are_drawn_by_calculator_in_proportion_and_in_a_seeded_order():
    rows = [_row(n, "HEART") for n in range(60)] + [_row(n, "SIRS") for n in range(60, 90)]
    chosen = select_notes(rows, 10, seed=1)
    calculators = [row["calculator"] for row in chosen]
    assert (calculators.count("HEART"), calculators.count("SIRS")) == (7, 3)
    assert select_notes(rows, 10, seed=1) == chosen
    assert {row["id"] for row in select_notes(rows, 10, seed=2)} != {row["id"] for row in chosen}
    assert select_notes(rows, None, seed=1) == rows


class Replier:
    """Thinks, then answers 4; a chat whose note ends in 9 runs out of tokens. Records each call's chats and seeds."""

    def __init__(self) -> None:
        self.calls: list[tuple[list, list[int]]] = []

    def __call__(self, chats, seeds):
        self.calls.append((chats, seeds))
        return [
            Reply("and so on and so on", "", 2048, False)
            if chat[-1]["content"].endswith("9")
            else Reply("two plus two", '{"answer": 4}', 30, True)
            for chat in chats
        ]


def test_replies_keep_their_thinking_and_a_rerun_answers_only_what_is_missing(tmp_path):
    rows, out = [_row(n) for n in range(1, 10)], tmp_path / "samples.jsonl"
    model = Replier()
    assert sample_replies(rows, 2, model, 4, out) == 18
    assert max(len(chats) for chats, _ in model.calls) == 4
    assert [message["role"] for message in model.calls[0][0][0]] == ["system", "user"]
    records = [json.loads(line) for line in out.read_text().splitlines()]
    nine = [record for record in records if record["id"] == "medcalc-train-9"]
    assert [(record["finished"], record["tokens"], record["text"]) for record in nine] == [(False, 2048, "")] * 2
    done = next(record for record in records if record["id"] == "medcalc-train-1")
    assert (done["thinking"], json.loads(done["text"]), done["finished"]) == ("two plus two", {"answer": 4}, True)
    assert (done["answer"], nine[0]["answer"]) == (4, None)
    assert done["text"][slice(*done["answer_span"])] == '{"answer": 4}'
    assert nine[0]["answer_span"] is None
    first_seeds = {
        (chat[-1]["content"], seed) for chats, seeds in model.calls for chat, seed in zip(chats, seeds, strict=True)
    }
    out.write_text("".join(line + "\n" for line in out.read_text().splitlines()[:-3]))
    rerun = Replier()
    assert sample_replies(rows, 2, rerun, 4, out) == 3
    assert len({(json.loads(line)["id"], json.loads(line)["sample"]) for line in out.read_text().splitlines()}) == 18
    rerun_seeds = {
        (chat[-1]["content"], seed) for chats, seeds in rerun.calls for chat, seed in zip(chats, seeds, strict=True)
    }
    assert rerun_seeds <= first_seeds


def test_a_run_past_its_deadline_starts_no_batch(tmp_path):
    out = tmp_path / "samples.jsonl"
    model = Replier()
    assert sample_replies([_row(n) for n in range(1, 6)], 1, model, 2, out, deadline_seconds=-1) == 0
    assert model.calls == []


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == END_TURN
        return 151645


class _FakeLLM:
    """Finishes each chat whose note does not end in 9 on the end-of-turn token and runs the others to the cap;
    records the chat call."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.calls: list[dict] = []

    def get_tokenizer(self):
        return _Tokenizer()

    def chat(self, chats, params, **kwargs):
        self.calls.append({"chats": chats, "params": params, **kwargs})
        outputs = []
        for chat in chats:
            if chat[-1]["content"].endswith("9"):
                completion = SimpleNamespace(text="two plus two, and then", token_ids=[1] * 64, finish_reason="length")
            else:
                completion = SimpleNamespace(
                    text='two plus two\n</think>\n\n{"answer": 4}', token_ids=[1] * 12, finish_reason="stop"
                )
            outputs.append(SimpleNamespace(outputs=[completion]))
        return outputs


@pytest.fixture
def fake_vllm(monkeypatch):
    created: list[_FakeLLM] = []

    def make_llm(**kwargs):
        created.append(_FakeLLM(**kwargs))
        return created[-1]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw, LLM=make_llm))
    return created


def test_the_vllm_generate_marks_only_a_stopped_reply_finished(fake_vllm):
    llm = _FakeLLM()
    generate = build_vllm_generate(llm, 64, thinking=True)
    replies = generate([_row(1)["messages"][:2], _row(9)["messages"][:2]], [11, 22])
    assert replies == [
        Reply("two plus two", '{"answer": 4}', 12, True),
        Reply("two plus two, and then", "", 64, False),
    ]
    call = llm.calls[0]
    assert call["chat_template_kwargs"] == {"enable_thinking": True}
    first, second = call["params"]
    assert (first["seed"], second["seed"]) == (11, 22)
    assert (first["stop_token_ids"], first["max_tokens"], first["skip_special_tokens"]) == ([151645], 64, False)
    assert (first["temperature"], first["top_p"], first["top_k"], first["presence_penalty"]) == (1.0, 0.95, 20, 1.5)


def test_main_loads_the_text_tower_only_and_writes_the_samples(fake_vllm, tmp_path):
    rows_path, out = tmp_path / "rows.jsonl", tmp_path / "samples.jsonl"
    rows_path.write_text("".join(json.dumps(_row(n)) + "\n" for n in (1, 2, 9)))
    argv = ["--rows", str(rows_path), "--out", str(out), "--samples", "2"]
    assert main(argv) == 6
    call = fake_vllm[0].calls[0]
    assert call["chat_template_kwargs"] == {"enable_thinking": False}
    assert {params["max_tokens"] for params in call["params"]} == {4096}
    assert fake_vllm[0].kwargs["model"] == "Qwen/Qwen3.5-9B"
    assert fake_vllm[0].kwargs["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted((record["id"], record["sample"], record["finished"]) for record in records) == [
        (f"medcalc-train-{n}", sample, n != 9) for n in (1, 2, 9) for sample in (1, 2)
    ]
    assert (
        main(["--rows", str(rows_path), "--out", str(tmp_path / "on.jsonl"), "--thinking", "on", "--notes", "1"]) == 1
    )
    assert fake_vllm[1].calls[0]["chat_template_kwargs"] == {"enable_thinking": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
