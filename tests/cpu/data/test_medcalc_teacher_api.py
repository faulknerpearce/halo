#!/usr/bin/env python
"""The teacher API sampler: a chat response becomes a sample record with its reasoning kept apart from its text and a
reply cut at the token cap marked unfinished; a rerun asks only for the pairs the file lacks; the request carries the
shared sampling settings, a seed from the row and sample, and the extra body; notes are drawn per calculator. A gold hint
adds the note's gold answer and explanation to the user message and marks the record, with the APACHE II
and Glasgow-Blatchford hints for those calculators' rows and the general hint for every other; without it requests and
records are as they were."""

import hashlib
import json
from string import Formatter

import pytest

from scripts.before_training.medcalc.sample_teacher_api import (
    APACHE_COMPACT_GOLD_HINT,
    APACHE_GOLD_HINT,
    GBS_GOLD_HINT,
    GOLD_HINT,
    Spend,
    build_request,
    hint_messages,
    interleave,
    main,
    parse_reply,
    read_gold_answers,
    read_ids,
    sample_replies,
    select_ids,
    select_per_calculator,
)
from scripts.environments.inference.qwen_replies import build_seed


def _row(number: int, calculator: str = "HEART") -> dict:
    return {
        "id": f"medcalc-train-{number}",
        "calculator": calculator,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {number}"},
            {"role": "assistant", "content": "explanation"},
        ],
    }


def _response(content: str, finish: str = "stop", tokens: int = 12, **message) -> dict:
    return {
        "choices": [{"message": {"content": content, **message}, "finish_reason": finish}],
        "usage": {"completion_tokens": tokens},
    }


def test_a_response_keeps_reasoning_apart_from_text_and_reads_the_finish_reason():
    reply = parse_reply(_response('Score 4.\n{"answer": "4"}', reasoning_content="thought"))
    assert (reply.thinking, reply.text, reply.tokens, reply.finished) == (
        "thought",
        'Score 4.\n{"answer": "4"}',
        12,
        True,
    )
    cut = parse_reply(_response("partial", finish="length", reasoning="r"))
    assert (cut.thinking, cut.finished) == ("r", False)


def test_the_request_holds_the_shared_settings_a_row_seed_and_the_extra_body():
    body = build_request(
        "m", [{"role": "user", "content": "x"}], 99, 7, {"chat_template_kwargs": {"enable_thinking": False}}
    )
    assert (body["model"], body["max_tokens"], body["seed"], body["temperature"], body["top_p"]) == (
        "m",
        99,
        7,
        1.0,
        0.95,
    )
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_rerun_asks_only_for_the_pairs_the_file_lacks(tmp_path):
    out = tmp_path / "samples.jsonl"
    seen = []

    def send(body):
        seen.append(body["seed"])
        return _response('{"answer": "4"}')

    rows = [_row(1), _row(2)]
    assert sample_replies(rows, 2, send, "m", 50, {}, out, workers=2) == 4
    assert sorted(seen) == sorted(build_seed(row["id"], sample) for row in rows for sample in (1, 2))
    seen.clear()
    assert sample_replies(rows + [_row(3)], 2, send, "m", 50, {}, out, workers=2) == 2
    assert len(seen) == 2
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 6
    assert {record["id"] for record in records} == {"medcalc-train-1", "medcalc-train-2", "medcalc-train-3"}
    assert all(record["answer"] == "4" and record["finished"] for record in records)


def test_notes_are_drawn_per_calculator_in_an_order_the_row_id_alone_decides():
    rows = [_row(n, "HEART" if n % 2 else "SIRS") for n in range(1, 11)]
    chosen = select_per_calculator(rows, 2)
    assert [row["calculator"] for row in chosen] == ["HEART", "HEART", "SIRS", "SIRS"]
    assert chosen == select_per_calculator(list(reversed(rows)), 2)
    assert select_per_calculator(rows, 0) == rows


def test_interleaving_takes_one_row_of_each_calculator_in_turn():
    items = [(_row(n, "A" if n <= 3 else "B"), 1) for n in range(1, 6)]
    assert [item[0]["id"] for item in interleave(items)] == [f"medcalc-train-{n}" for n in (1, 4, 2, 5, 3)]


def test_no_request_starts_once_the_spend_passes_its_limit(tmp_path):
    out = tmp_path / "samples.jsonl"
    sent = []

    def send(body):
        sent.append(body["seed"])
        return {**_response('{"answer": "4"}'), "usage": {"prompt_tokens": 0, "completion_tokens": 1}}

    spend = Spend(0.0, 1_000_000.0, limit=2.5)
    rows = [_row(n) for n in range(1, 7)]
    assert sample_replies(rows, 1, send, "m", 50, {}, out, workers=1, spend=spend) == 3
    assert (len(sent), spend.total) == (3, 3.0)
    assert sample_replies(rows, 1, send, "m", 50, {}, out, workers=1, spend=Spend(0.0, 0.0, limit=None)) == 3


@pytest.mark.parametrize("count", [0, 99])
def test_an_unset_or_oversized_count_keeps_every_row(count):
    rows = [_row(1), _row(2)]
    assert sorted(row["id"] for row in select_per_calculator(rows, count)) == ["medcalc-train-1", "medcalc-train-2"]


def _bodies_and_records(tmp_path, rows, **options):
    sent = []

    def send(body):
        sent.append(body["messages"])
        return _response('Score 4.\n{"answer": "4"}')

    out = tmp_path / "samples.jsonl"
    sample_replies(rows, 1, send, "m", 50, {}, out, workers=1, **options)
    return sent, [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_without_a_hint_the_request_is_the_rows_system_and_user_messages_and_the_record_has_no_hint_field(tmp_path):
    sent, records = _bodies_and_records(tmp_path, [_row(1)])
    assert sent == [[{"role": "system", "content": "system"}, {"role": "user", "content": "note 1"}]]
    assert list(records[0]) == ["id", "sample", "thinking", "text", "answer", "answer_span", "tokens", "finished"]


def test_a_hint_follows_the_user_message_with_the_gold_answer_and_the_explanation_and_marks_the_record(tmp_path):
    row = _row(1)
    sent, records = _bodies_and_records(tmp_path, [row], gold_answers={"medcalc-train-1": "4"})
    system, user = sent[0]
    assert system == {"role": "system", "content": "system"}
    assert user["role"] == "user"
    assert user["content"] == "note 1" + GOLD_HINT.format(answer="4", explanation="explanation", calculator="HEART")
    assert "Answer: 4\nExplanation:\nexplanation\n" in user["content"]
    assert records[0]["gold_hint"] is True
    assert row["messages"][1]["content"] == "note 1"


def test_the_hint_asks_for_the_opening_the_criteria_with_values_and_points_the_total_and_the_answer_line():
    text = hint_messages(_row(1), "4")[1]["content"]
    for part in (
        'Open with the line "Let\'s go through the HEART criteria step by step."',
        "step by step",
        "each criterion",
        "the value from the patient note",
        "points",
        "total",
        "JSON on its own line",
        "do not revise",
        "Do not mention the reference",
    ):
        assert part.lower() in text.lower()


# The texts the addenda register for the APACHE II hint: the compact one (A11) and the table one (A12).
APACHE_COMPACT_GOLD_HINT_SHA256 = "64aa4234baa65195bc07ef1335ca821470beec2e84339fc5d1bc8da4e5e29d35"
APACHE_GOLD_HINT_SHA256 = "b2a9d53f45cbcd099b7c87db69c482d1b113eca962dfaec5f449402c0e27bf0b"


# The text addendum A13 registers for the Glasgow-Blatchford Bleeding Score hint.
GBS_GOLD_HINT_SHA256 = "68e414c6d10766a7fbf683b6dfddcc2740dd669c73fbf8cfa10997d4e4e95886"
GBS = "Glasgow-Blatchford Bleeding Score (GBS)"


def _fields(template: str) -> set[str]:
    return {field for _, field, _, _ in Formatter().parse(template) if field}


@pytest.mark.parametrize(
    ("hint", "digest", "length"),
    [
        (APACHE_COMPACT_GOLD_HINT, APACHE_COMPACT_GOLD_HINT_SHA256, 1028),
        (APACHE_GOLD_HINT, APACHE_GOLD_HINT_SHA256, 1116),
    ],
)
def test_each_apache_ii_hint_is_the_text_its_addendum_registers_with_the_two_placeholders(hint, digest, length):
    assert hashlib.sha256(hint.encode("utf-8")).hexdigest() == digest
    assert len(hint) == length
    assert hint.startswith("\n\nReference for the task above, for your use only:\nAnswer: {answer}\n")
    assert 'Open with the line "Let\'s go through the APACHE II Score criteria step by step."' in hint
    assert "PaO\u2082" in hint
    assert "temperature in \u00b0C" in hint
    assert _fields(hint) == {"answer", "explanation"}
    assert _fields(GOLD_HINT) >= _fields(hint)


def test_the_table_hint_writes_the_criteria_out_with_their_bands_before_the_note_is_taken_in_the_same_order():
    assert "Then write out the 14 criteria, numbered, each with all of its point bands." in APACHE_GOLD_HINT
    assert "Then go through the patient's note: take the 14 criteria one at a time, in the same order." in (
        APACHE_GOLD_HINT
    )
    assert "Then take the 14 criteria one at a time, in the order of the reference's list." in APACHE_COMPACT_GOLD_HINT
    assert "point bands" not in APACHE_COMPACT_GOLD_HINT


def test_the_gbs_hint_is_the_text_its_addendum_registers_with_the_two_placeholders():
    assert hashlib.sha256(GBS_GOLD_HINT.encode("utf-8")).hexdigest() == GBS_GOLD_HINT_SHA256
    assert len(GBS_GOLD_HINT) == 1413
    assert GBS_GOLD_HINT.startswith("\n\nReference for the task above, for your use only:\nAnswer: {answer}\n")
    assert 'Open with the line "Let\'s go through the Glasgow-Blatchford Bleeding Score criteria step by step."' in (
        GBS_GOLD_HINT
    )
    assert _fields(GBS_GOLD_HINT) == {"answer", "explanation"}
    assert "Then write out the criteria, numbered, each with all of its point bands:" in GBS_GOLD_HINT
    assert "the hemoglobin criterion of the patient's sex" in GBS_GOLD_HINT
    assert "write the running total" in GBS_GOLD_HINT


def test_a_gbs_row_gets_the_gbs_hint_and_apache_ii_and_every_other_calculator_keep_theirs():
    explanation = "explanation"
    gbs = hint_messages(_row(1, GBS), "4")[1]["content"]
    assert gbs == "note 1" + GBS_GOLD_HINT.format(answer="4", explanation=explanation)
    apache = hint_messages(_row(1, "APACHE II Score"), "4")[1]["content"]
    assert apache == "note 1" + APACHE_GOLD_HINT.format(answer="4", explanation=explanation)
    for calculator in ("HEART", "SIRS", "Glasgow Coma Scale", "Glasgow-Blatchford Bleeding Score"):
        other = hint_messages(_row(1, calculator), "4")[1]["content"]
        assert other == "note 1" + GOLD_HINT.format(answer="4", explanation=explanation, calculator=calculator)


def test_an_apache_ii_row_gets_the_table_hint_by_default_and_every_other_calculator_the_general_one():
    explanation = "explanation"
    apache = hint_messages(_row(1, "APACHE II Score"), "4")[1]["content"]
    assert apache == "note 1" + APACHE_GOLD_HINT.format(answer="4", explanation=explanation)
    compact = hint_messages(_row(1, "APACHE II Score"), "4", {"APACHE II Score": APACHE_COMPACT_GOLD_HINT})
    assert compact[1]["content"] == "note 1" + APACHE_COMPACT_GOLD_HINT.format(answer="4", explanation=explanation)
    for calculator in ("HEART", "SIRS", "APACHE III"):
        other = hint_messages(_row(1, calculator), "4")[1]["content"]
        assert other == "note 1" + GOLD_HINT.format(answer="4", explanation=explanation, calculator=calculator)
        assert "14 criteria" not in other


def test_the_apache_ii_request_carries_its_hint_and_the_record_is_the_same_as_for_any_hinted_row(tmp_path):
    rows = [_row(1, "APACHE II Score"), _row(2, "HEART")]
    gold_answers = {"medcalc-train-1": "4", "medcalc-train-2": "4"}
    sent, records = _bodies_and_records(tmp_path, rows, gold_answers=gold_answers)
    users = {body[1]["content"] for body in sent}
    assert users == {
        "note 1" + APACHE_GOLD_HINT.format(answer="4", explanation="explanation"),
        "note 2" + GOLD_HINT.format(answer="4", explanation="explanation", calculator="HEART"),
    }
    assert {tuple(record) for record in records} == {
        ("id", "sample", "thinking", "text", "answer", "answer_span", "tokens", "finished", "gold_hint")
    }
    assert all(record["gold_hint"] is True for record in records)


def _run_main_with_hint(tmp_path, monkeypatch, *option):
    """Runs the command on one APACHE II note and one HEART note with a fake API; returns the user messages it sent."""
    monkeypatch.setenv("NEBIUS_API_KEY", "k")
    sent = []

    def send(body):
        sent.append(body["messages"][1]["content"])
        return _response('Score 4.\n{"answer": "4"}')

    monkeypatch.setattr("scripts.before_training.medcalc.sample_teacher_api.build_http_transport", lambda *_: send)
    rows = tmp_path / "rows.jsonl"
    calculators = ((1, "APACHE II Score"), (2, "HEART"), (3, GBS))
    rows.write_text("".join(json.dumps(_row(n, c)) + "\n" for n, c in calculators))
    train = tmp_path / "train.csv"
    header = "Row Number,Calculator Name,Category,Patient Note,Question,Output Type,Ground Truth Answer,Lower Limit,Upper Limit"
    cases = "".join(f"{n},{c},risk,n,q,integer,4,4,4\n" for n, c in calculators)
    train.write_text(f"{header}\n{cases}")
    out = tmp_path / f"out{len(option)}{'-'.join(option)}.jsonl"
    argv = ["--rows", str(rows), "--out", str(out), "--model", "m", "--gold_hint", "--train", str(train), *option]
    assert main(argv) == 0
    return {content.split("\n\n", 1)[0]: content for content in sent}


@pytest.mark.parametrize(
    ("option", "hint"),
    [
        ((), APACHE_GOLD_HINT),
        (("--apache_hint", "table"), APACHE_GOLD_HINT),
        (("--apache_hint", "compact"), APACHE_COMPACT_GOLD_HINT),
    ],
)
def test_the_apache_hint_option_picks_the_text_an_apache_ii_row_takes_and_leaves_other_calculators_alone(
    tmp_path, monkeypatch, option, hint
):
    sent = _run_main_with_hint(tmp_path, monkeypatch, *option)
    assert sent["note 1"] == "note 1" + hint.format(answer="4", explanation="explanation")
    assert sent["note 2"] == "note 2" + GOLD_HINT.format(answer="4", explanation="explanation", calculator="HEART")
    assert sent["note 3"] == "note 3" + GBS_GOLD_HINT.format(answer="4", explanation="explanation")


def test_an_unknown_apache_hint_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "k")
    with pytest.raises(SystemExit) as refused:
        main(["--rows", "r", "--out", str(tmp_path / "o"), "--model", "m", "--apache_hint", "long"])
    assert refused.value.code == 2


def test_only_the_listed_ids_are_sampled_whether_the_file_is_a_json_list_or_lines(tmp_path):
    rows = [_row(1), _row(2), _row(3)]
    listed = tmp_path / "ids.json"
    listed.write_text('["medcalc-train-3", "medcalc-train-1"]', encoding="utf-8")
    lines = tmp_path / "ids.txt"
    lines.write_text("medcalc-train-3\nmedcalc-train-1\n", encoding="utf-8")
    assert read_ids(listed) == read_ids(lines) == {"medcalc-train-1", "medcalc-train-3"}
    assert [row["id"] for row in select_ids(rows, read_ids(lines))] == ["medcalc-train-1", "medcalc-train-3"]


def test_the_gold_answers_come_from_the_train_file_by_row_id(tmp_path):
    header = "Row Number,Calculator Name,Category,Patient Note,Question,Output Type,Ground Truth Answer,Lower Limit,Upper Limit"
    train = tmp_path / "train.csv"
    train.write_text(
        f"{header}\n7,HEART,risk,a note,q,integer,4,4,4\n9,SIRS,risk,b note,q,integer,2,2,2\n", encoding="utf-8"
    )
    assert read_gold_answers(train) == {"medcalc-train-7": "4", "medcalc-train-9": "2"}


def test_a_hint_without_a_train_file_or_for_a_note_the_file_lacks_stops_before_any_request(tmp_path, monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "k")
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(_row(1)) + "\n", encoding="utf-8")
    base = ["--rows", str(rows), "--out", str(tmp_path / "out.jsonl"), "--model", "m", "--gold_hint"]
    with pytest.raises(SystemExit) as no_train:
        main(base)
    assert no_train.value.code == 2
    train = tmp_path / "train.csv"
    train.write_text(
        "Row Number,Calculator Name,Category,Patient Note,Question,Output Type,Ground Truth Answer,Lower Limit,Upper Limit\n9,SIRS,risk,n,q,integer,2,2,2\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as missing:
        main([*base, "--train", str(train)])
    assert missing.value.code == 2
    assert not (tmp_path / "out.jsonl").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
