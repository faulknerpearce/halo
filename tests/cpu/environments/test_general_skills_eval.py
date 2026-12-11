#!/usr/bin/env python
"""The general-skills command answers each lm-eval context as one user message in batches no larger than asked, under a
seed of its task, position and the run's seed, scores the benchmark's headline metric per document, scores BFCL calls
in Qwen's tool-call format against the accepted answers, counts replies cut at the cap, and writes the report the
Gate F comparison reads."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from huggingface_hub.errors import HfHubHTTPError

if importlib.util.find_spec("lm_eval") is None:
    lm_eval_stub = types.ModuleType("lm_eval")
    api_stub = types.ModuleType("lm_eval.api")
    model_stub = types.ModuleType("lm_eval.api.model")
    model_stub.LM = type("LM", (), {"__init__": lambda self: None})
    lm_eval_stub.simple_evaluate = None
    sys.modules.update({"lm_eval": lm_eval_stub, "lm_eval.api": api_stub, "lm_eval.api.model": model_stub})

from scripts.environments.inference import general_skills_eval as gse
from scripts.environments.inference.bfcl import load_items
from scripts.environments.inference.general_skills_report import compare
from scripts.environments.inference.qwen_replies import Reply, build_seed

FIXTURE = Path(__file__).resolve().parents[2] / "common" / "bfcl"


def _reply(body: str, finished: bool = True) -> Reply:
    return Reply("", body, 3, finished)


def _tool(name: str, arguments: dict) -> str:
    shown = {key: value if isinstance(value, str) else json.dumps(value) for key, value in arguments.items()}
    parameters = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in shown.items())
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


class Request:
    def __init__(self, context: str, until: list[str] | None = None) -> None:
        self.args = (context, {"until": until} if until is not None else {})


class Echo:
    """Answers each chat with its user message, and records the call sizes and seeds."""

    def __init__(self, finished: bool = True) -> None:
        self.sizes: list[int] = []
        self.seeds: list[int] = []
        self.finished = finished

    def __call__(self, chats, seeds):
        self.sizes.append(len(chats))
        self.seeds.extend(seeds)
        return [_reply(chat[-1]["content"], self.finished) for chat in chats]


def _lm(generate, batch_size=8, stats=None, task="t", seed=1):
    return gse.QwenLM(generate, batch_size, stats or gse.GenerationStats(), task, seed)


def test_cut_at_stops_at_the_first_stop_string_found_in_the_list_order():
    assert gse.cut_at("answer Q: next", ["Q:"]) == "answer "
    assert gse.cut_at("answer", ["", "zz"]) == "answer"
    assert gse.cut_at("a END b STOP c", ["STOP", "END"]) == "a "


def test_generate_until_returns_replies_in_request_order_in_batches_no_larger_than_asked():
    echo, stats = Echo(), gse.GenerationStats()
    contexts = ["a", "bbbb", "cc", "ddddd", "e"]
    assert _lm(echo, 2, stats).generate_until([Request(c) for c in contexts]) == contexts
    assert echo.sizes == [2, 2, 1]
    assert stats.tokens == [3] * 5
    assert stats.capped == 0


def test_generate_until_answers_the_longest_contexts_first():
    seen: list[str] = []

    def generate(chats, seeds):
        seen.extend(chat[-1]["content"] for chat in chats)
        return [_reply("x")] * len(chats)

    _lm(generate, 2).generate_until([Request(c) for c in ("a", "bbb", "cc")])
    assert seen == ["bbb", "cc", "a"]


def test_each_reply_is_drawn_under_a_seed_of_its_task_position_and_run_seed():
    echo = Echo()
    _lm(echo, 8, task="gsm", seed=2).generate_until([Request("a"), Request("bb")])
    assert echo.seeds == [build_seed("gsm:1", 2), build_seed("gsm:0", 2)]
    other = Echo()
    _lm(other, 8, task="gsm", seed=3).generate_until([Request("a"), Request("bb")])
    assert other.seeds != echo.seeds


def test_generate_until_cuts_each_reply_at_its_own_stop_strings():
    lm = _lm(Echo())
    assert lm.generate_until([Request("one Q: two", ["Q:"]), Request("one Q: two", [])]) == ["one ", "one Q: two"]


def test_a_reply_without_the_end_of_turn_token_counts_as_capped():
    stats = gse.GenerationStats()
    _lm(Echo(finished=False), 8, stats).generate_until([Request("a"), Request("b")])
    assert stats.capped == 2


def test_loglikelihood_scoring_is_refused():
    lm = _lm(Echo(), 1)
    with pytest.raises(NotImplementedError):
        lm.loglikelihood([])
    with pytest.raises(NotImplementedError):
        lm.loglikelihood_rolling([])


def _fake_evaluate(samples: list[dict], calls: list[dict]):
    def simple_evaluate(**kwargs):
        calls.append(kwargs)
        kwargs["model"].generate_until([Request("question one"), Request("question two")])
        return {"samples": {kwargs["tasks"][0]: samples}}

    return simple_evaluate


def test_run_lm_eval_scores_the_headline_metric_of_the_benchmarks_filter(monkeypatch):
    benchmark = gse.LM_EVAL_BENCHMARKS["gsm8k"]
    samples = [
        {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0, "filtered_resps": ["x"]},
        {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "filtered_resps": ["42"]},
        {"doc_id": 1, "filter": "flexible-extract", "exact_match": 0.0, "filtered_resps": ["7"]},
    ]
    calls: list[dict] = []
    monkeypatch.setattr(gse, "simple_evaluate", _fake_evaluate(samples, calls))
    rows, stats = gse.run_lm_eval(benchmark, Echo(), 8, seed=2, limit=None)
    assert rows == [{"id": "0", "score": 1.0, "reply": "42"}, {"id": "1", "score": 0.0, "reply": "7"}]
    assert len(stats.tokens) == 2
    (call,) = calls
    assert call["tasks"] == ["gsm8k_cot_zeroshot"]
    assert call["limit"] == 200
    assert call["num_fewshot"] == 0
    assert {call[key] for key in ("random_seed", "numpy_random_seed", "torch_random_seed", "fewshot_random_seed")} == {
        2
    }


def test_run_lm_eval_limit_replaces_the_benchmarks_own(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        gse,
        "simple_evaluate",
        _fake_evaluate(
            [{"doc_id": 0, "filter": "none", "prompt_level_strict_acc": True, "filtered_resps": ["r"]}], calls
        ),
    )
    rows, _ = gse.run_lm_eval(gse.LM_EVAL_BENCHMARKS["ifeval"], Echo(), 8, seed=1, limit=5)
    assert calls[0]["limit"] == 5
    assert rows[0]["score"] == 1.0


def test_run_lm_eval_refuses_a_run_with_no_sample_for_its_filter(monkeypatch):
    samples = [{"doc_id": 0, "filter": "strict-match", "exact_match": 1.0, "filtered_resps": ["x"]}]
    monkeypatch.setattr(gse, "simple_evaluate", _fake_evaluate(samples, []))
    with pytest.raises(ValueError, match="flexible-extract"):
        gse.run_lm_eval(gse.LM_EVAL_BENCHMARKS["gsm8k"], Echo(), 8, seed=1, limit=None)


def _gold_generate(wrong: set[str] | None = None):
    """Calls each item's function with its first accepted values; the items in ``wrong`` get a wrong value."""
    by_question = {item.question: item for item in load_items(FIXTURE)}
    seen: list[tuple[list[dict], int]] = []

    def generate(requests, seeds):
        replies = []
        for (messages, tools), seed in zip(requests, seeds, strict=True):
            seen.append((tools, seed))
            item = by_question[messages[-1]["content"]]
            name, accepted = next(iter(item.answer.items()))
            arguments = {p: options[0] for p, options in accepted.items() if options[0] != ""}
            if item.id in (wrong or set()):
                arguments[next(iter(arguments))] = 999
            replies.append(_reply(_tool(name, arguments)))
        return replies

    return generate, seen


def test_run_bfcl_scores_each_item_and_gives_each_item_its_own_tools_and_seed():
    generate, seen = _gold_generate(wrong={"simple_0"})
    rows, stats = gse.run_bfcl(load_items(FIXTURE), generate, batch_size=2, seed=4)
    scores = {row["id"]: row["score"] for row in rows}
    assert scores == {"simple_0": 0.0, "simple_1": 1.0, "multiple_0": 1.0}
    assert next(row for row in rows if row["id"] == "simple_0")["reason"].startswith("parameter")
    assert stats.capped == 0
    assert sorted(len(tools) for tools, _ in seen) == [1, 1, 2]
    assert {seed for _, seed in seen} == {build_seed(item, 4) for item in ("simple_0", "simple_1", "multiple_0")}


def test_run_bfcl_scores_a_reply_with_no_call_as_wrong():
    rows, _ = gse.run_bfcl(load_items(FIXTURE), lambda requests, seeds: [_reply("no call")] * len(requests), 8, 1)
    assert {row["score"] for row in rows} == {0.0}
    assert {row["reason"] for row in rows} == {"0 calls, expected 1"}


def test_each_bfcl_row_keeps_the_text_the_model_wrote():
    generate, _ = _gold_generate()
    rows, _ = gse.run_bfcl(load_items(FIXTURE), generate, batch_size=8, seed=1)
    by_id = {row["id"]: row for row in rows}
    assert by_id["simple_1"]["reply"].startswith("<tool_call>\n<function=get_prime_factors>")
    prose, _ = gse.run_bfcl(load_items(FIXTURE), lambda requests, seeds: [_reply("I cannot")] * len(requests), 8, 1)
    assert {row["reply"] for row in prose} == {"I cannot"}


def test_summarize_benchmark_reports_points_per_seed_and_each_items_mean():
    per_seed = {
        1: {
            "rows": [{"id": "a", "score": 1.0}, {"id": "b", "score": 0.0}],
            "capped": 1,
            "tokens": [10, 20],
            "seconds": 2,
        },
        2: {
            "rows": [{"id": "a", "score": 1.0}, {"id": "b", "score": 1.0}],
            "capped": 0,
            "tokens": [30, 30],
            "seconds": 3,
        },
    }
    summary = gse.summarize_benchmark(per_seed)
    assert summary["seed_scores"] == [50.0, 100.0]
    assert summary["item_scores"] == {"a": 1.0, "b": 0.5}
    assert summary["per_seed"]["1"] == {"items": 2, "capped_replies": 1, "mean_tokens": 15.0, "seconds": 2}


def test_main_writes_per_seed_files_and_a_report_the_comparison_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(gse, "snapshot_download", lambda *args, **kwargs: str(FIXTURE))
    samples = [
        {"doc_id": i, "filter": "none", "prompt_level_strict_acc": float(i), "filtered_resps": ["r"]} for i in (0, 1)
    ]
    monkeypatch.setattr(gse, "simple_evaluate", _fake_evaluate(samples, []))
    generate, _ = _gold_generate()
    out = tmp_path / "run"
    report = gse.main(
        ["--model", "m", "--out_dir", str(out), "--benchmarks", "ifeval", "bfcl", "--seeds", "1", "2"],
        generates={"text": {"ifeval": Echo()}, "tools": generate},
    )
    assert report["benchmarks"]["ifeval"]["seed_scores"] == [50.0, 50.0]
    assert report["benchmarks"]["bfcl"]["seed_scores"] == [100.0, 100.0]
    assert report["settings"]["thinking"] is False
    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("*.jsonl")) == [
        "bfcl/seed1.jsonl",
        "bfcl/seed2.jsonl",
        "ifeval/seed1.jsonl",
        "ifeval/seed2.jsonl",
    ]
    assert json.loads((out / "report.json").read_text()) == report
    assert compare(report, report)["passed"]


def test_the_dry_run_answers_every_item_with_a_fixed_reply_and_loads_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(gse, "snapshot_download", lambda *args, **kwargs: str(FIXTURE))
    monkeypatch.setattr(
        gse,
        "simple_evaluate",
        _fake_evaluate([{"doc_id": 0, "filter": "none", "prompt_level_strict_acc": 0.0, "filtered_resps": ["r"]}], []),
    )
    report = gse.main(
        ["--model", "m", "--out_dir", str(tmp_path), "--benchmarks", "ifeval", "bfcl", "--seeds", "1", "--dry_run"]
    )
    assert report["benchmarks"]["bfcl"]["seed_scores"] == [0.0]


class _Refused(HfHubHTTPError):
    def __init__(self) -> None:
        Exception.__init__(self, "403 Forbidden: requires approval")


def _refuse(*args, **kwargs):
    raise _Refused


def test_a_refused_gated_dataset_stops_the_run_naming_it(monkeypatch):
    monkeypatch.setattr(gse, "hf_hub_download", _refuse)
    with pytest.raises(gse.BenchmarkUnavailable, match=r"gpqa_diamond needs the dataset Idavidrein/gpqa.*never skips"):
        gse.check_dataset_access(["ifeval", "gpqa_diamond"])


def test_benchmarks_without_gated_data_never_ask_the_hub(monkeypatch):
    monkeypatch.setattr(gse, "hf_hub_download", _refuse)
    gse.check_dataset_access(["ifeval", "gsm8k", "bfcl"])


def test_main_stops_before_any_generation_when_gpqa_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(gse, "hf_hub_download", _refuse)
    echo = Echo()
    with pytest.raises(gse.BenchmarkUnavailable):
        gse.main(
            ["--model", "m", "--out_dir", str(tmp_path / "run"), "--benchmarks", "ifeval", "gpqa_diamond"],
            generates={"text": {"ifeval": echo, "gpqa_diamond": echo}, "tools": echo},
        )
    assert echo.sizes == []
    assert not (tmp_path / "run" / "report.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
