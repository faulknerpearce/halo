#!/usr/bin/env python
"""The MedCalc eval command downloads only the pinned public test file, draws the same held-out risk and diagnosis notes
for every model and the same notes again for the same item seed, can draw only notes outside the pinned draw, answers
each note once per seed with vLLM (an adapter repo on the base model it names, through vLLM's LoRA support), grades each
seed with the screening's grader, counts an item with no reply as not right, reports the accuracy at each cap asked for
and the tokens of the right replies, and writes the report the judges read."""

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import EntryNotFoundError

from scripts.environments.inference import medcalc_eval as me
from scripts.environments.inference.qwen_replies import Reply, build_seed

FIXTURE = Path(__file__).resolve().parents[2] / "common" / "medcalc" / "test_data.csv"


class GoldModel:
    """Answers each note with its gold answer using ``tokens(index)`` tokens; ``cut`` cuts the first reply of each
    batch at the cap. Records the seeds it was given."""

    def __init__(self, items_path_holder: dict, tokens=lambda index: 5, cut: bool = False) -> None:
        self.holder, self.tokens, self.cut, self.seeds = items_path_holder, tokens, cut, []

    def __call__(self, chats, seeds):
        self.seeds.append(seeds)
        items = {json.loads(line)["user"]: json.loads(line) for line in self.holder["path"].read_text().splitlines()}
        replies = []
        for index, chat in enumerate(chats):
            gold = items[chat[-1]["content"]]["gold"]["answer"]
            cut = self.cut and index == 0
            replies.append(Reply("thinking", json.dumps({"answer": int(gold)}), self.tokens(index), not cut))
        return replies


def _run(tmp_path, *extra, generate=None):
    out = tmp_path / "out"
    args = ["--model", "m", "--out_dir", str(out), "--test_csv", str(FIXTURE), "--items_per_calculator", "2", *extra]
    return out, me.main(args, generate=generate)


def test_the_draw_takes_risk_and_diagnosis_notes_only_and_repeats_for_the_same_item_seed(tmp_path):
    first, _ = _run(tmp_path / "a", "--seeds", "1", "--dry_run")
    second, _ = _run(tmp_path / "b", "--seeds", "1", "--dry_run")
    items = [json.loads(line) for line in (first / "items.jsonl").read_text().splitlines()]
    assert {item["group"] for item in items} == {"risk", "diagnosis"}
    assert len(items) == 4
    assert (first / "items.jsonl").read_text() == (second / "items.jsonl").read_text()


def test_a_different_item_seed_draws_a_different_order(tmp_path):
    orders = set()
    for seed in range(1, 8):
        out, _ = _run(tmp_path / str(seed), "--seeds", "1", "--dry_run", "--item_seed", str(seed))
        orders.add(tuple(json.loads(line)["id"] for line in (out / "items.jsonl").read_text().splitlines()))
    assert len(orders) > 1


def _item_ids(out):
    return [json.loads(line)["id"] for line in (out / "items.jsonl").read_text().splitlines()]


def test_fresh_draws_only_notes_outside_the_pinned_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(me, "ITEMS_PER_CALCULATOR", 2)
    pinned = {item["id"] for item in me.select_items(me.load_csv(FIXTURE), 2, me.SEED)}
    out, report = _run(tmp_path, "--seeds", "1", "--dry_run", "--fresh", "--items_per_calculator", "10")
    fresh = _item_ids(out)
    assert len(fresh) == 2
    assert not pinned & set(fresh)
    assert pinned | set(fresh) == {f"medcalc-{number}" for number in (10, 11, 12, 20, 21, 22)}
    assert report["settings"]["fresh"] is True


def test_the_fresh_notes_do_not_depend_on_the_item_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(me, "ITEMS_PER_CALCULATOR", 2)
    drawn = {
        frozenset(_item_ids(_run(tmp_path / str(seed), "--dry_run", "--fresh", "--item_seed", str(seed))[0]))
        for seed in range(1, 6)
    }
    assert len(drawn) == 1


def test_fresh_takes_no_more_than_items_per_calculator_of_each_calculator(tmp_path, monkeypatch):
    monkeypatch.setattr(me, "ITEMS_PER_CALCULATOR", 1)
    out, _ = _run(tmp_path, "--dry_run", "--fresh", "--items_per_calculator", "1")
    assert len(_item_ids(out)) == 2


def test_without_fresh_the_report_says_so(tmp_path):
    _, report = _run(tmp_path, "--seeds", "1", "--dry_run")
    assert report["settings"]["fresh"] is False


def test_a_model_answering_every_gold_scores_one_on_every_seed(tmp_path):
    holder = {"path": tmp_path / "out" / "items.jsonl"}
    out, report = _run(tmp_path, "--seeds", "1", "2", generate=GoldModel(holder))
    assert {run["accuracy"] for run in report["seeds"].values()} == {1.0}
    assert report["headline"]["accuracy"] == 1.0 and report["headline"]["spread"] == 0.0
    assert json.loads((out / "report.json").read_text()) == report
    assert sorted(path.name for path in (out / "replies").iterdir()) == ["seed1.jsonl", "seed2.jsonl"]


def test_every_reply_gets_the_seed_of_its_item_and_seed_number_whatever_its_batch(tmp_path):
    whole = GoldModel({"path": tmp_path / "a" / "out" / "items.jsonl"})
    split = GoldModel({"path": tmp_path / "b" / "out" / "items.jsonl"})
    _run(tmp_path / "a", "--seeds", "1", "2", generate=whole)
    _run(tmp_path / "b", "--seeds", "1", "2", "--batch_size", "3", generate=split)
    assert [seed for batch in whole.seeds for seed in batch] == [seed for batch in split.seeds for seed in batch]
    ids = _item_ids(tmp_path / "a" / "out")
    assert whole.seeds[0] == [build_seed(item, 1) for item in ids]


def test_replies_cut_at_the_cap_are_counted(tmp_path):
    holder = {"path": tmp_path / "out" / "items.jsonl"}
    _, report = _run(tmp_path, "--seeds", "1", "--batch_size", "2", generate=GoldModel(holder, cut=True))
    assert report["seeds"]["1"]["capped"] == 2


def test_accuracy_at_each_cap_counts_a_right_reply_only_when_it_fits_and_the_report_gives_its_tokens(tmp_path):
    holder = {"path": tmp_path / "out" / "items.jsonl"}
    model = GoldModel(holder, tokens=lambda index: [100, 300, 900, 2000][index])
    _, report = _run(tmp_path, "--seeds", "1", "--max_tokens", "2048", "--caps", "256", "1024", "2048", generate=model)
    run = report["seeds"]["1"]
    assert run["accuracy_by_cap"] == {"256": 0.25, "1024": 0.75, "2048": 1.0}
    assert run["accuracy"] == 1.0
    assert run["right_tokens"] == {"median": 600.0, "p90": 2000}
    assert report["headline"]["by_cap"] == {
        "256": {"accuracy": 0.25, "spread": 0.0},
        "1024": {"accuracy": 0.75, "spread": 0.0},
        "2048": {"accuracy": 1.0, "spread": 0.0},
    }
    assert report["headline"]["right_tokens"] == {"median": 600.0, "p90": 2000}
    assert report["settings"]["caps"] == [256, 1024, 2048]


def test_a_cap_above_the_generation_cap_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        me.parse_args(["--model", "m", "--out_dir", str(tmp_path), "--max_tokens", "1000", "--caps", "2000"])


def test_the_dry_run_scores_the_fixed_reply_against_the_gold(tmp_path):
    _, report = _run(tmp_path, "--seeds", "1", "--dry_run")
    run = report["seeds"]["1"]
    assert run["replies"] == run["items"] == 4
    assert run["accuracy"] == run["grades"].get("right", 0) / 4


def test_an_item_with_no_reply_counts_as_not_right(tmp_path):
    holder = {"path": tmp_path / "out" / "items.jsonl"}
    out, _ = _run(tmp_path, "--seeds", "1", generate=GoldModel(holder))
    reply_file = out / "replies" / "seed1.jsonl"
    reply_file.write_text("\n".join(reply_file.read_text().splitlines()[:2]) + "\n")
    items = {json.loads(line)["id"]: json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()}
    run = me.grade_seed(items, me.read_replies(reply_file), [3072])
    assert (run["items"], run["replies"], run["accuracy"]) == (4, 2, 0.5)


def test_the_public_download_must_match_the_pinned_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(me, "hf_hub_download", lambda *args, **kwargs: str(FIXTURE))
    with pytest.raises(ValueError, match="the items would differ"):
        me.fetch_test_csv(None)
    monkeypatch.setattr(me, "TEST_SHA256", hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
    assert me.fetch_test_csv(None) == FIXTURE


def test_a_given_local_file_is_used_without_the_download(monkeypatch):
    monkeypatch.setattr(me, "hf_hub_download", lambda *args, **kwargs: pytest.fail("downloaded"))
    assert me.fetch_test_csv(FIXTURE) == FIXTURE


def _adapter(tmp_path, rank=24):
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-9B", "r": rank}))
    return folder


def test_an_adapter_folder_resolves_to_its_base_and_the_next_rank_vllm_takes(tmp_path):
    folder = _adapter(tmp_path)
    assert me.resolve_model(str(folder)) == ("Qwen/Qwen3.5-9B", str(folder), 32)
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "b", "r": 16}))
    assert me.resolve_model(str(folder))[2] == 16


def test_a_hub_model_without_an_adapter_config_is_the_model_itself(monkeypatch):
    def missing(*args, **kwargs):
        raise EntryNotFoundError("no adapter_config.json")

    monkeypatch.setattr(me, "hf_hub_download", missing)
    assert me.resolve_model("Qwen/Qwen3.5-9B") == ("Qwen/Qwen3.5-9B", None, None)


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        return 151645


class _FakeLLM:
    def __init__(self, **kwargs) -> None:
        self.kwargs, self.calls = kwargs, []

    def get_tokenizer(self):
        return _Tokenizer()

    def chat(self, chats, params, **kwargs):
        self.calls.append({"params": params, **kwargs})
        completion = SimpleNamespace(text='x\n</think>\n\n{"answer": 0}', token_ids=[1] * 7, finish_reason="stop")
        return [SimpleNamespace(outputs=[completion]) for _ in chats]


@pytest.fixture
def fake_vllm(monkeypatch):
    created: list[_FakeLLM] = []

    def make_llm(**kwargs):
        created.append(_FakeLLM(**kwargs))
        return created[-1]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw, LLM=make_llm))
    monkeypatch.setitem(sys.modules, "vllm.lora", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "vllm.lora.request",
        types.SimpleNamespace(LoRARequest=lambda name, number, path: ("lora", name, number, path)),
    )
    return created


def test_main_serves_an_adapter_repo_on_its_base_with_lora_and_a_full_model_without(fake_vllm, tmp_path, monkeypatch):
    folder = _adapter(tmp_path)
    args = [
        "--out_dir",
        str(tmp_path / "out"),
        "--test_csv",
        str(FIXTURE),
        "--items_per_calculator",
        "2",
        "--seeds",
        "1",
    ]
    report = me.main(["--model", str(folder), *args])
    llm = fake_vllm[0]
    assert llm.kwargs["model"] == "Qwen/Qwen3.5-9B"
    assert (llm.kwargs["enable_lora"], llm.kwargs["max_lora_rank"]) == (True, 32)
    assert llm.kwargs["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    assert llm.kwargs["max_model_len"] == me.DEFAULT_MAX_TOKENS + me.PROMPT_ALLOWANCE
    assert llm.calls[0]["lora_request"] == ("lora", "adapter", 1, str(folder))
    assert llm.calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert {params["max_tokens"] for params in llm.calls[0]["params"]} == {4096}
    assert report["seeds"]["1"]["replies"] == 4

    monkeypatch.setattr(me, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(EntryNotFoundError("none")))
    me.main(["--model", "Qwen/Qwen3.5-9B", "--thinking", "on", *args])
    plain = fake_vllm[1]
    assert "enable_lora" not in plain.kwargs and "lora_request" not in plain.calls[0]
    assert plain.calls[0]["chat_template_kwargs"] == {"enable_thinking": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
