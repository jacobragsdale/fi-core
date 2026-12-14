"""What the SQL drivers share, knowing no driver: which binds a statement names, how a load's binds are sent, a
query file's text, a fetched table's names, and how a table's rows bind for a write.

A statement's column names are always quoted, with `fi_core.data.table.quoted(name, dialect)`, since a Python
identifier can be a SQL keyword, as `close`, `date`, `level` or `user`. A table's name is never quoted: `identifier`
checks it as a writer opens it, and the configuration's author chooses it. Neither comes from data; every value is
bound."""

import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pyarrow as pa

from fi_core import _arrow
from fi_core.data.dataset import FileQuery
from fi_core.data.row import Column, Kind, Row, columns
from fi_core.data.source import Bind
from fi_core.errors import RunError

log = logging.getLogger(__name__)
type SqlDialect = Literal["mssql", "oracle"]

FETCH_ROWS = 10_000
"""Rows per round trip when reading."""
WRITE_ROWS = 50_000
"""Rows per batched statement when writing, so a large table's binds never need one buffer for all of it."""

_BIND: dict[SqlDialect, re.Pattern[str]] = {"mssql": re.compile(r"%\(([A-Za-z_]\w*)\)s"), "oracle": re.compile(r"(?<![:\w]):([A-Za-z_]\w*)")}
_NOT_SQL = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"|--[^\n]*|/\*.*?\*/", re.DOTALL)
"""String literals, quoted identifiers and comments, where a `:name` is text, as `TO_CHAR(t, 'HH24:MI')`."""


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$#]*(?:\.[A-Za-z_][A-Za-z0-9_$#]*)?")


def identifier(name: str) -> str:
    """A table's name, as a statement names it unquoted: letters, digits, `_`, `$` and `#`, with at most one `.` (`table` or `schema.table`)."""
    if not _IDENTIFIER.fullmatch(name):
        msg = f"{name!r} is not a table name a statement can hold: letters, digits, _, $ and #, as schema.table"
        raise ValueError(msg)
    return name


def binds_named(sql: str, dialect: SqlDialect) -> set[str]:
    """The binds a statement names: `%(name)s` for SQL Server, `:name` for Oracle, outside literals and comments."""
    return set(_BIND[dialect].findall(_NOT_SQL.sub(" ", sql)))


def statement(query: str | FileQuery) -> str:
    """A query's SQL: a `str` ending in `.sql` is a file, by path; any other `str` is the SQL itself."""
    if isinstance(query, FileQuery):
        msg = f"a SQL source reads SQL, not {query!r}"
        raise TypeError(msg)
    return _read_sql(query) if query.endswith(".sql") else query


def _read_sql(path: str) -> str:
    resolved = Path(path).resolve()
    info = resolved.stat()
    return _read_sql_cached(resolved, info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=256)
def _read_sql_cached(path: Path, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    return path.read_text(encoding="utf-8")


def label(query: str | FileQuery) -> str:
    """A query as errors and logs name it: its file, or its SQL on one line, cut short."""
    text = " ".join(str(query).split())
    return text if len(text) <= 120 else f"{text[:117]}..."  # noqa: PLR2004 -- a line's worth


def _json_bind_default(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def bound(sql: str, binds: Mapping[str, Bind], dialect: SqlDialect, *, what: str) -> dict[str, object]:
    """The binds `sql` names, from a load's `binds`, each tuple as one JSON array, which the SQL unpacks with
    `OPENJSON` or `JSON_TABLE`: one bind per batch, no IN-list limits, no SQL built from strings. A load passes its
    whole scope; a statement takes the binds it names, and fails at once for one the load does not give."""
    named = binds_named(sql, dialect)
    if missing := sorted(named - binds.keys()):
        msg = f"{what} binds {', '.join(missing)}, which this load does not give: it gives {', '.join(sorted(binds)) or 'none'}"
        raise ValueError(msg)
    return {name: json.dumps(list(value), default=_json_bind_default, allow_nan=False) if isinstance(value, tuple) else value for name, value in binds.items() if name in named}


def lowered(table: pa.Table) -> pa.Table:
    """A fetched table with its columns' names in lower case, as a row names them."""
    return table.rename_columns([name.lower() for name in table.column_names])


def aware(table: pa.Table, row: type[Row]) -> pa.Table:
    """A fetched table's naive datetimes as instants, each a wall time in its column's zone, or UTC without one, as
    `wall` wrote it."""
    for column in columns(row):
        if column.kind == "datetime" and column.name in table.column_names:
            kind = table.schema.field(column.name).type
            if pa.types.is_timestamp(kind) and kind.tz is None:
                table = table.set_column(table.schema.get_field_index(column.name), column.name, _arrow.assume_timezone(table[column.name], column.zone or "UTC"))
    return table


def wall(value: object, column: Column) -> object:
    """A value as a statement binds it for `column`: an instant as the naive wall time in the column's zone, or UTC
    without one, as a database without zones stores it. A naive datetime is refused: it names no instant."""
    if column.kind != "datetime" or not isinstance(value, datetime):
        return value
    if value.tzinfo is None:
        msg = f"{column.name}: {value} is naive, and an instant is needed: give it a zone"
        raise ValueError(msg)
    return value.astimezone(ZoneInfo(column.zone) if column.zone is not None else UTC).replace(tzinfo=None)


def declared(row: type[Row], names: Sequence[str]) -> list[Column]:
    """`row`'s columns named `names`, in that order."""
    found = {column.name: column for column in columns(row)}
    if unknown := [name for name in names if name not in found]:
        msg = f"{row.__name__} does not declare {', '.join(unknown)}"
        raise ValueError(msg)
    return [found[name] for name in names]


def kind_of(column: Column) -> Kind:
    """What a column binds as: a `Literal` is text."""
    return "str" if column.kind == "literal" else column.kind


def for_binding(table: pa.Table, row: type[Row]) -> tuple[list[Column], list[tuple[object, ...]]]:
    """A table's columns, and its rows as the tuples a statement binds: datetimes as naive wall times in their
    column's zone (UTC without one), `Literal`s as text, decimals as `Decimal`, nulls as None."""
    found = declared(row, table.column_names)
    values: list[list[object]] = []
    for column in found:
        data = table.column(column.name)
        if column.kind == "datetime":
            if data.type.tz is None:
                msg = f"{column.name}: naive datetimes, and a write needs instants: conform the table to {row.__name__} first"
                raise ValueError(msg)
            data = _arrow.local_timestamp(_arrow.cast_to(data, pa.timestamp("us", tz=column.zone or "UTC")))
        elif column.kind == "literal" or pa.types.is_dictionary(data.type):
            data = _arrow.cast_to(data, pa.string())
        values.append(data.to_pylist())
    return found, list(zip(*values, strict=True)) if values else []


def distinct(table: pa.Table) -> pa.Table:
    """A table's rows, each once."""
    return table.group_by(table.column_names, use_threads=False).aggregate([]) if table.num_rows else table


def slices[T](rows: Sequence[T]) -> list[Sequence[T]]:
    return [rows[start : start + WRITE_ROWS] for start in range(0, len(rows), WRITE_ROWS)]


def arrow_slices(table: pa.Table, size: int = WRITE_ROWS) -> Iterator[pa.Table]:
    """Yield slices of `table` of at most `size` rows in Arrow before Python materialization."""
    for start in range(0, table.num_rows, size):
        yield table.slice(start, size)


def check_count(what: str, expected: int, counted: int) -> None:
    """A statement that touched a different number of rows than it was given: the transaction rolls back."""
    if counted != expected:
        msg = f"{what} wrote {counted} rows, and was given {expected}: nothing is committed"
        raise RunError(msg)


def require_key(table: str, key: Sequence[str], operation: str) -> tuple[str, ...]:
    if not key:
        msg = f"{table}: {operation} matches rows by key, and the table has none"
        raise ValueError(msg)
    return tuple(key)


def quietly(what: str, call: Callable[[], object], **fields: object) -> None:
    """Run `call`, as a rollback in a `finally`, logging its failure rather than raising it, so it never hides the
    error that ended the block; the connection is closed next, which ends its transaction anyway."""
    try:
        call()
    except Exception:  # logged: the block's own error, if any, is the one raised
        log.warning("could not %s; closing its connection", what, extra=fields, exc_info=True)
