#!/usr/bin/env python
"""Gate F's allowance is the larger of 3 points and twice the base model's seed spread, and a fine-tune passes only when
no benchmark drops past its own allowance."""

import json

import pytest

from scripts.environments.inference.general_skills_report import (
    allowed_drop,
    compare,
    format_table,
    main,
    paired_drop_interval,
    seed_spread,
)


def _report(scores: dict[str, list[float]], items: dict[str, dict[str, float]] | None = None) -> dict:
    return {
        "benchmarks": {
            name: {"seed_scores": seeds, "item_scores": (items or {}).get(name, {"a": 1.0, "b": 0.0})}
            for name, seeds in scores.items()
        }
    }


def test_spread_is_the_range_across_seeds_and_zero_for_one_seed():
    assert seed_spread([80, 84, 82]) == 4
    assert seed_spread([80]) == 0
    assert seed_spread([]) == 0


def test_the_allowance_is_the_floor_until_twice_the_spread_passes_it():
    assert allowed_drop([80, 81]) == 3.0
    assert allowed_drop([80, 84]) == 8.0
    assert allowed_drop([80]) == 3.0


def test_a_fine_tune_inside_every_allowance_passes():
    result = compare(_report({"ifeval": [80, 82], "gsm8k": [90, 90]}), _report({"ifeval": [78], "gsm8k": [89]}))
    assert result["passed"]
    assert result["benchmarks"]["ifeval"]["drop"] == 3.0
    assert result["benchmarks"]["ifeval"]["allowed_drop"] == 4.0


def test_one_benchmark_past_its_allowance_fails_the_gate():
    result = compare(_report({"ifeval": [80, 82], "gsm8k": [90, 90]}), _report({"ifeval": [80], "gsm8k": [80]}))
    assert not result["passed"]
    assert result["benchmarks"]["gsm8k"]["within_allowed"] is False
    assert result["benchmarks"]["ifeval"]["within_allowed"] is True


def test_a_gain_is_a_negative_drop():
    assert compare(_report({"gsm8k": [80]}), _report({"gsm8k": [85]}))["benchmarks"]["gsm8k"]["drop"] == -5.0


def test_reports_over_different_benchmarks_are_refused():
    with pytest.raises(ValueError, match="gpqa_diamond"):
        compare(_report({"ifeval": [80], "gpqa_diamond": [50]}), _report({"ifeval": [80]}))


def test_the_interval_covers_only_items_both_runs_scored_and_is_none_without_any():
    assert paired_drop_interval({"a": 1.0}, {"b": 1.0}) is None
    low, high = paired_drop_interval({"a": 1.0, "b": 1.0, "c": 0.0}, {"a": 0.0, "b": 0.0, "z": 1.0})
    assert low == high == 100 * (2 / 2)


def test_the_interval_is_wide_on_few_items():
    base = {str(i): float(i % 2) for i in range(40)}
    tuned = {str(i): float((i + (i % 3 == 0)) % 2) for i in range(40)}
    low, high = paired_drop_interval(base, tuned)
    assert low < 0 < high


def test_the_cli_writes_the_comparison_and_prints_a_table(tmp_path, capsys):
    base, tuned = tmp_path / "base.json", tmp_path / "tuned.json"
    base.write_text(json.dumps(_report({"ifeval": [80, 81]})))
    tuned.write_text(json.dumps(_report({"ifeval": [60]})))
    output = tmp_path / "gate_f.json"
    result = main(["--base", str(base), "--tuned", str(tuned), "--output", str(output)])
    assert json.loads(output.read_text())["passed"] is False
    assert "DROP" in capsys.readouterr().out
    assert "dropped past its allowance" in format_table(result)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
