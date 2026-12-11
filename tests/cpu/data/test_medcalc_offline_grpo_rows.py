#!/usr/bin/env python
"""A note's sampled replies become one offline GRPO group scored 1.0 when the reply ended its turn with a right answer
and 0.0 otherwise; only notes whose replies hold both scores become rows, each group in sample order."""

import json

import pytest

from scripts.before_training.medcalc.build_offline_grpo_rows import build_groups

GOLD = {"type": "integer", "answer": "3", "lower": "3", "upper": "3"}


def _chat(note):
    return {
        "id": f"medcalc-train-{note}",
        "calculator": "Big Score",
        "category": "risk",
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"note {note}"},
            {"role": "assistant", "content": "gold reply"},
        ],
    }


def _sample(note, index, answer, finished=True):
    return {
        "id": f"medcalc-train-{note}",
        "sample": index,
        "thinking": "",
        "text": f" reply {index} " + json.dumps({"answer": answer}) + "\n",
        "tokens": 10,
        "finished": finished,
    }


def test_only_notes_with_both_scores_become_groups_in_sample_order():
    chats = [_chat(note) for note in range(4)]
    gold = {chat["id"]: GOLD for chat in chats}
    samples = [
        _sample(0, 3, 3),
        _sample(0, 1, 3),
        _sample(0, 2, 3, finished=False),
        _sample(0, 0, 5),
        *[_sample(1, index, 3) for index in range(4)],
        *[_sample(2, index, 7) for index in range(4)],
        _sample(9, 0, 3),
    ]

    rows, right_counts = build_groups(chats, gold, samples)

    assert [row["id"] for row in rows] == ["medcalc-train-0"]
    (row,) = rows
    assert row["rewards"] == [0.0, 1.0, 0.0, 1.0]
    assert row["prompt"] == chats[0]["messages"][:2]
    assert [completion[0]["content"] for completion in row["completions"]] == [
        'reply 0 {"answer": 5}',
        'reply 1 {"answer": 3}',
        'reply 2 {"answer": 3}',
        'reply 3 {"answer": 3}',
    ]
    assert all(completion[0]["role"] == "assistant" for completion in row["completions"])
    assert "reasoning_effort" not in row
    assert right_counts == {2: 1, 4: 1, 0: 1}


def test_a_reply_with_no_answer_scores_zero():
    chats = [_chat(0)]
    samples = [_sample(0, 0, 3), {**_sample(0, 1, 3), "text": "no json here"}]

    rows, _ = build_groups(chats, {chats[0]["id"]: GOLD}, samples)

    assert rows[0]["rewards"] == [1.0, 0.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
