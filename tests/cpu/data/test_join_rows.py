#!/usr/bin/env python
"""Joined rows files keep every row in order, every row holds every column, and a joined file names its tools column
only when a row offers tools."""

import json

import pytest

from scripts.before_training.replay.join_rows import holds_tools, join_rows, uniform_rows, write_parquet


def _line(**row):
    return json.dumps(row)


def test_join_keeps_rows_in_order_across_files():
    first = (_line(id="a") + "\n" + _line(id="b")).encode()
    second = ("\n" + _line(id="c") + "\n\n").encode()
    joined = join_rows([first, second])
    assert [json.loads(line)["id"] for line in joined.decode().splitlines()] == ["a", "b", "c"]
    assert joined.endswith(b"\n")


def test_holds_tools_reads_the_tools_column():
    assert not holds_tools((_line(id="a") + "\n" + _line(id="b", tools=None)).encode())
    assert holds_tools((_line(id="a") + "\n" + _line(id="b", tools="[]")).encode())


def test_uniform_rows_fill_every_column():
    content = (_line(id="a", calculator="x") + "\n" + _line(id="b", source="oasst2", tools="[]")).encode()
    assert uniform_rows(content) == [
        {"id": "a", "calculator": "x", "source": None, "tools": None},
        {"id": "b", "calculator": None, "source": "oasst2", "tools": "[]"},
    ]


def test_parquet_keeps_tool_calls_and_the_tools_column(tmp_path):
    pyarrow_parquet = pytest.importorskip("pyarrow.parquet")
    plain = {"role": "assistant", "content": "ok"}
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}],
    }
    content = (_line(id="a", messages=[plain]) + "\n" + _line(id="b", messages=[call], tools="[]")).encode()
    write_parquet(content, tmp_path / "rows.parquet")
    rows = pyarrow_parquet.read_table(tmp_path / "rows.parquet").to_pylist()
    assert rows[0]["tools"] is None
    assert rows[0]["messages"][0]["tool_calls"] is None
    assert rows[1]["messages"][0]["tool_calls"][0]["function"]["name"] == "f"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
