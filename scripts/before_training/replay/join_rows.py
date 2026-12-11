"""One training rows file from several, for a run that mixes the MedCalc rows with the replay rows. Halo's list of
datasets refuses a declared column typed differently across its entries, and the replay rows' messages carry
``tool_calls`` that the MedCalc rows' do not, so the files are joined into one set. The JSON loader infers a schema per
block and fails when a later block adds a field, so the trainer reads the set as Parquet, its schema inferred over every
row, each row holding every column (empty where it had none)."""

import json
from pathlib import Path
from typing import Any

TOOLS_COLUMN = "tools"


def join_rows(contents: list[bytes]) -> bytes:
    """The files' lines in order, each file ending in a newline; a blank line is dropped."""
    lines = [line for content in contents for line in content.decode("utf-8").splitlines() if line.strip()]
    return "".join(line + "\n" for line in lines).encode("utf-8")


def holds_tools(content: bytes) -> bool:
    """Whether any row of ``content`` offers tools, so the recipe must name the tools column for the renderer."""
    return any(row.get(TOOLS_COLUMN) is not None for row in _rows(content))


def uniform_rows(content: bytes) -> list[dict[str, Any]]:
    """Every row with every column any row has, in first-seen order, None where the row had none."""
    rows = _rows(content)
    columns = list(dict.fromkeys(column for row in rows for column in row))
    return [{column: row.get(column) for column in columns} for row in rows]


def write_parquet(content: bytes, path: Path) -> None:
    """The rows of ``content`` as one Parquet table at ``path``."""
    import pyarrow as pa  # noqa: PLC0415  # the Halo image carries pyarrow
    import pyarrow.parquet as pq  # noqa: PLC0415

    pq.write_table(pa.Table.from_pylist(uniform_rows(content)), path)


def _rows(content: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
