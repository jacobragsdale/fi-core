"""The one write protocol every destination table meets, SQL Server, Oracle and a Parquet file alike, and the pure
checks that what a run writes fits a table.

A `Destination` opens a `Writer`, one transaction; its `table(...)` is a `Table`, with four operations, which are
everything a framework's write modes reduce to: replace is `delete()` then `insert`, replace-where is
`delete(within=..., matching=...)` then `insert`, and upsert, insert-new and append map one to one. A ledger of what
was published is one more table written through the same protocol. Nothing here knows a write mode, a job or a ledger.

`check_table` runs before anything loads, so a table that has drifted from its row fails a run in seconds;
`check_values` runs on the rows about to be written."""

import math
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Literal, Protocol, assert_never

import numpy as np
import pyarrow as pa

from fi_core import _arrow
from fi_core.data.row import Column, Kind, Row, columns

__all__ = ["DestColumn", "Destination", "Dialect", "Table", "TableSpec", "Within", "Writer", "check_table", "check_values", "delete_mask", "quoted", "uncovered_rows"]

type Dialect = Literal["mssql", "oracle", "parquet"]


def quoted(name: str, dialect: Dialect) -> str:
    """A column's name as a statement holds it: `[close]` in SQL Server; `"CLOSE"` in Oracle, upper-cased, as Oracle
    folds a name written without quotes, so a table created either way matches. Quoting lets a name that is a SQL
    keyword, as `close`, `date`, `level` or `user`, be a column; a Parquet file's names need none. A name is a row's,
    so a Python identifier, which cannot hold a delimiter."""
    if not name.isidentifier():
        msg = f"{name!r} is not a column name: a row names its columns as Python identifiers"
        raise ValueError(msg)
    match dialect:
        case "mssql":
            return f"[{name}]"
        case "oracle":
            return f'"{name.upper()}"'
        case "parquet":
            return name
        case _:
            assert_never(dialect)


@dataclass(frozen=True)
class Within:
    """Rows whose `column` is at or after `start` and before `end`."""

    column: str
    start: object
    end: object


@dataclass(frozen=True)
class DestColumn:
    name: str
    """Lower-case, as a row names it."""
    type: str
    """The database's own type name, upper-case, without its size, as `NVARCHAR` or `NUMBER`; for Parquet, the Arrow
    type as text."""
    length: int | None
    """What a string column holds, in its `unit`; None when unbounded, or not a string."""
    precision: int | None
    scale: int | None
    nullable: bool
    generated: bool
    """Identity, computed or virtual: the table fills it."""
    defaulted: bool
    unit: Literal["characters", "bytes"] = "characters"
    """What `length` counts: characters, or UTF-8 bytes, as Oracle's `VARCHAR2(n BYTE)`."""


@dataclass(frozen=True)
class TableSpec:
    dialect: Dialect
    table: str
    columns: dict[str, DestColumn]


class Table(Protocol):
    """One destination table inside an open write."""

    def describe(self) -> TableSpec | None:
        """The table as its store describes it; None where it is not there."""
        ...

    def locked(self, **equals: object) -> pa.Table:
        """The rows equal to `equals` on those columns, held against other writers until commit."""
        ...

    def delete(self, *, within: Within | None = None, matching: pa.Table | None = None) -> int:
        """Delete rows `within`, and whose `matching` columns equal a row of it; given neither, every row."""
        ...

    def upsert(self, rows: pa.Table) -> int: ...

    def insert_new(self, rows: pa.Table) -> int:
        """Insert the rows whose key the table does not hold; returns how many."""
        ...

    def insert(self, rows: pa.Table) -> int: ...


class Writer(Protocol):
    """One open write on one destination: nothing is kept unless `commit` is called."""

    def table(self, name: str, row: type[Row], key: Sequence[str] = ()) -> Table: ...

    def commit(self) -> None: ...


class Destination(Protocol):
    def writing(self) -> AbstractContextManager[Writer]: ...


_TYPES: dict[Literal["mssql", "oracle"], dict[Kind, frozenset[str]]] = {
    "mssql": {
        "int": frozenset({"TINYINT", "SMALLINT", "INT", "BIGINT", "DECIMAL", "NUMERIC"}),
        "float": frozenset({"FLOAT", "REAL"}),
        "decimal": frozenset({"DECIMAL", "NUMERIC"}),
        "str": frozenset({"CHAR", "VARCHAR", "NCHAR", "NVARCHAR", "TEXT", "NTEXT"}),
        "bool": frozenset({"BIT"}),
        "date": frozenset({"DATE", "DATETIME2", "DATETIME", "SMALLDATETIME"}),
        "datetime": frozenset({"DATETIME2", "DATETIME", "SMALLDATETIME", "DATETIMEOFFSET"}),
    },
    "oracle": {
        "int": frozenset({"NUMBER"}),
        "float": frozenset({"BINARY_DOUBLE", "BINARY_FLOAT", "FLOAT", "NUMBER"}),
        "decimal": frozenset({"NUMBER"}),
        "str": frozenset({"CHAR", "NCHAR", "VARCHAR2", "NVARCHAR2", "CLOB", "NCLOB"}),
        "bool": frozenset({"BOOLEAN", "NUMBER"}),
        "date": frozenset({"DATE", "TIMESTAMP"}),
        "datetime": frozenset({"TIMESTAMP", "DATE"}),
    },
}
"""The types that hold each kind of column's values exactly, given the precision checks below. A `Literal` is text."""

_INTEGER_RANGES: dict[str, tuple[int, int]] = {"TINYINT": (0, 255), "SMALLINT": (-(2**15), 2**15 - 1), "INT": (-(2**31), 2**31 - 1), "BIGINT": (-(2**63), 2**63 - 1)}
_SECONDS_ONLY = frozenset({"DATETIME", "SMALLDATETIME", "DATE"})
"""Datetime types that keep no fraction of a second: SQL Server's `datetime` rounds to 1/300 s, `smalldatetime` to the
minute, and Oracle's `DATE` to the second."""
_FLOAT32_TYPES = frozenset({"REAL", "BINARY_FLOAT"})
_FLOAT32_MAX = 3.4028235e38
_DATE_RANGES: dict[str, tuple[date, date]] = {"SMALLDATETIME": (date(1900, 1, 1), date(2079, 6, 6)), "DATETIME": (date(1753, 1, 1), date(9999, 12, 31))}
_DATETIME_RANGES: dict[str, tuple[datetime, datetime]] = {
    "SMALLDATETIME": (datetime(1900, 1, 1, 0, 0, 0, tzinfo=UTC), datetime(2079, 6, 6, 23, 59, 59, tzinfo=UTC)),
    "DATETIME": (datetime(1753, 1, 1, 0, 0, 0, tzinfo=UTC), datetime(9999, 12, 31, 23, 59, 59, 997000, tzinfo=UTC)),
}


def check_table(row: type[Row], spec: TableSpec) -> list[str]:
    """Why the table cannot take the row's columns, whatever their values."""
    reasons: list[str] = []
    declared = columns(row)
    for column in declared:
        found = spec.columns.get(column.name)
        if found is None:
            reasons.append(f"{column.name}: {spec.table} has no such column")
        elif found.generated:
            reasons.append(f"{column.name}: {spec.table} fills it itself (identity, computed or virtual): leave it out of the row")
        elif (problem := _type_problem(spec.dialect, column, found)) is not None:
            reasons.append(f"{column.name}: {problem}")
    names = {column.name for column in declared}
    reasons.extend(
        f"{found.name}: {spec.table} requires it, with no default, and the row leaves it out"
        for found in spec.columns.values()
        if found.name not in names and not found.nullable and not found.generated and not found.defaulted
    )
    return reasons


def _type_problem(dialect: Dialect, column: Column, found: DestColumn) -> str | None:  # noqa: PLR0911 -- one return per rule
    if dialect == "parquet":
        return None if found.type == str(column.arrow_type) else f"the file holds {found.type}, and the row declares {column.arrow_type}"
    kind: Kind = "str" if column.kind == "literal" else column.kind
    if found.type not in _TYPES[dialect][kind]:
        return f"a {found.type} column cannot hold a row's {kind} values exactly"
    match kind, found.type:
        case "int", "DECIMAL" | "NUMERIC" | "NUMBER" if found.scale not in {None, 0}:
            precision = "*" if found.precision is None else str(found.precision)
            return f"{found.type}({precision},{found.scale}) has a scale, which an int column does not need: use a scale of 0"
        case "float", "NUMBER" if found.precision is not None:
            return f"NUMBER({found.precision},{found.scale}) rounds a float: use BINARY_DOUBLE, or a Decimal column"
        case "decimal", _ if found.precision is not None and found.scale is not None and found.scale < column.arrow_type.scale:
            return f"{found.type}({found.precision},{found.scale}) keeps fewer decimal places than the row's {column.arrow_type.scale}"
        case "bool", "NUMBER" if (found.precision, found.scale) != (1, 0):
            return "a boolean in an Oracle NUMBER column is NUMBER(1)"
        case _:
            return None


def check_values(row: type[Row], spec: TableSpec, table: pa.Table) -> list[str]:
    """Why the rows about to be written, in `arrow_schema(row)`, do not fit the table."""
    reasons: list[str] = []
    for column in columns(row):
        found = spec.columns.get(column.name)
        if found is None or column.name not in table.column_names:
            continue
        reasons.extend(f"{column.name}: {problem}" for problem in _value_problems(column, found, table.column(column.name)))
    return reasons


def _value_problems(column: Column, found: DestColumn, values: pa.ChunkedArray) -> list[str]:
    problems: list[str] = []
    if not found.nullable and values.null_count:
        problems.append(f"{values.null_count} nulls, and {found.type} column {found.name} is NOT NULL")
    if values.null_count == len(values):
        return problems
    kind: Kind = "str" if column.kind == "literal" else column.kind
    match kind:
        case "str" if found.length is not None:
            problems.extend(_string_problems(found, values))
        case "int" | "float" | "decimal":
            problems.extend(_numeric_problems(kind, found, values))
        case "date" if found.type in _DATE_RANGES:
            problems.extend(_date_range_problems(found, values))
        case "datetime":
            problems.extend(_datetime_problems(found, values))
        case _:
            pass
    return problems


def _string_problems(found: DestColumn, values: pa.ChunkedArray) -> list[str]:
    text = _arrow.cast_to(values, pa.string())
    longest = _number(_arrow.max_of(_arrow.byte_length(text) if found.unit == "bytes" else _arrow.utf8_length(text)))
    if found.length is not None and longest > found.length:
        return [f"values up to {longest} {found.unit}, and the column holds {found.length}"]
    return []


def _numeric_problems(kind: Literal["int", "float", "decimal"], found: DestColumn, values: pa.ChunkedArray) -> list[str]:
    match kind:
        case "int":
            low, high = _INTEGER_RANGES.get(found.type, (-(10 ** (found.precision or 38)) + 1, 10 ** (found.precision or 38) - 1))
            minimum, maximum = _arrow.min_of(values), _arrow.max_of(values)
            if _number(minimum) < low or _number(maximum) > high:
                return [f"values from {minimum} to {maximum}, beyond {found.type}'s {low} to {high}"]
        case "float" if found.type in _FLOAT32_TYPES:
            largest = _arrow.max_of(_arrow.abs_of(values))
            if isinstance(largest, int | float) and (not math.isfinite(float(largest)) or abs(float(largest)) > _FLOAT32_MAX):
                return [f"values up to {largest}, beyond {found.type}'s 32-bit float range (±{_FLOAT32_MAX:g})"]
        case "decimal" if found.precision is not None:
            largest = _arrow.max_of(_arrow.abs_of(values))
            limit = Decimal(10) ** (found.precision - (found.scale or 0))
            if _number(largest) >= limit:
                return [f"values up to {largest}, and {found.type}({found.precision},{found.scale}) holds less than {limit}"]
        case _:
            pass
    return []


def _date_range_problems(found: DestColumn, values: pa.ChunkedArray) -> list[str]:
    low_d, high_d = _DATE_RANGES[found.type]
    minimum, maximum = _arrow.min_of(values), _arrow.max_of(values)
    if isinstance(minimum, date) and isinstance(maximum, date) and (minimum < low_d or maximum > high_d):
        return [f"values from {minimum.isoformat()} to {maximum.isoformat()}, beyond {found.type}'s {low_d.isoformat()} to {high_d.isoformat()}"]
    return []


def _datetime_problems(found: DestColumn, values: pa.ChunkedArray) -> list[str]:
    problems: list[str] = []
    if found.type in _SECONDS_ONLY:
        if _arrow.any_true(_arrow.fill_null(_arrow.not_equal(_arrow.floor_second(values), values), value=False)):
            problems.append(f"fractions of a second, which {found.type} does not keep")
        if found.type == "SMALLDATETIME" and _arrow.any_true(_arrow.fill_null(_arrow.not_equal(_arrow.second(values), 0), value=False)):
            problems.append("seconds, which SMALLDATETIME does not keep")
    if found.type in _DATETIME_RANGES:
        low_dt, high_dt = _DATETIME_RANGES[found.type]
        minimum, maximum = _arrow.min_of(values), _arrow.max_of(values)
        if isinstance(minimum, datetime) and isinstance(maximum, datetime):
            min_utc = minimum.astimezone(UTC) if minimum.tzinfo is not None else minimum.replace(tzinfo=UTC)
            max_utc = maximum.astimezone(UTC) if maximum.tzinfo is not None else maximum.replace(tzinfo=UTC)
            if min_utc < low_dt or max_utc > high_dt:
                problems.append(f"values from {min_utc.isoformat()} to {max_utc.isoformat()}, beyond {found.type}'s {low_dt.isoformat()} to {high_dt.isoformat()}")
    return problems


def _number(value: object) -> Decimal:
    match value:
        case bool():
            msg = f"{value!r} is not a number"
            raise TypeError(msg)
        case int() | float() | Decimal():
            return Decimal(value)
        case _:
            msg = f"{value!r} is not a number"
            raise TypeError(msg)


def _plain(values: pa.ChunkedArray) -> _arrow.Values:
    return _arrow.cast_to(values, values.type.value_type) if pa.types.is_dictionary(values.type) else values


def _matches(table: pa.Table, other: pa.Table, on: Sequence[str]) -> pa.ChunkedArray:
    """For each row of `table`, whether its `on` values equal those of a row of `other`; a null equals nothing."""
    names = list(on)
    numbered = pa.table({**{column: _plain(table[column]) for column in names}, "#": pa.array(np.arange(len(table)), pa.int64())})
    hits = numbered.join(pa.table({column: _plain(other[column]) for column in names}), keys=names, join_type="left semi")["#"]
    return pa.chunked_array([pa.array(np.isin(np.arange(len(table)), hits.to_numpy()))])


def delete_mask(table: pa.Table, *, within: Within | None = None, matching: pa.Table | None = None) -> _arrow.Values:
    """Rows selected by a half-open range and matching keys. A null matches nothing."""
    if within is None:
        if matching is not None:
            return _matches(table, matching, matching.column_names)
        return pa.array(np.ones(len(table), dtype=bool))
    values = table[within.column]
    after_start = _arrow.greater_equal(values, pa.scalar(within.start, values.type))
    before_end = _arrow.less(values, pa.scalar(within.end, values.type))
    mask = _arrow.fill_null(_arrow.and_(after_start, before_end), value=False)
    if matching is not None:
        mask = _arrow.and_(mask, _matches(table, matching, matching.column_names))
    return mask


def uncovered_rows(rows: pa.Table, *, within: Within | None = None, matching: pa.Table | None = None) -> pa.Table:
    """Inserted rows a second application of this delete would leave behind."""
    if not len(rows):
        return rows
    return rows.filter(_arrow.invert(delete_mask(rows, within=within, matching=matching)))
