"""Files: the `file` source, file writers, and `ParquetTable`, a table kept as one Parquet file.

**Reading.** A `file` dataset's query is a path or URL, relative to the source's `root` where it has one, and
`{as_of_date}` (or any bind) in it is filled from the run's binds, as `data/{as_of_date}/positions.csv`. A file dated
by one of `DATED_BINDS` that is not there is `NotReady` (exit 3): a feed that has not landed. `.parquet` reads as
written; `.csv` reads every value as text (an empty field is null), so `001234` stays a string where the row says so;
`.json` (a list of records) and `.jsonl` (a record per line) read numbers with a point as exact decimals, with a column
for every key any record has. Every file answers with every row, whatever a call binds. A root on Azure Data Lake signs in as `credential_kind` says (see `fi_core.storage`).

**Writing.** `write_file` writes a row's table as `.parquet`, `.csv`, `.json`, `.jsonl` or `.xlsx` (the `[excel]`
extra), by the target's suffix, atomically. `.xlsx` is a report for people: Excel keeps no zone, so a datetime is
written as the wall time of its column's `Zone` (UTC without one), and it stores every number as a float, so a
`Decimal` is rounded. Write CSV or Parquet where exact decimals and zones must survive.

**`ParquetTable`** is a dev stand-in for a SQL table (`kind = "parquet-table"`): the four operations of
`fi_core.data.table.Table` over one file that always has its row's schema. A `ParquetWriter` stages every write and
lands each file when it commits, in the order they were first written; a publish that touches several tables is not
atomic across them, so a framework writes its ledger last, and a crash re-applies rather than skips."""

import csv
import io
import json
import string
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
from pydantic import ConfigDict

from fi_core import _arrow
from fi_core.data._records import records_table
from fi_core.data.dataset import Http
from fi_core.data.row import Row, arrow_schema, columns
from fi_core.data.source import Bind, SourceConfig
from fi_core.data.table import DestColumn, TableSpec, Within
from fi_core.errors import InvalidData, NotReady
from fi_core.storage import Root, held

type CredentialKind = Literal["cli", "workload_identity"]
SUFFIXES = (".parquet", ".csv", ".json", ".jsonl")
"""What a file source reads."""
DATED_BINDS = frozenset({"as_of_date", "interval_start", "interval_end", "start", "end"})
"""Binds that date a path: a missing file whose path names one is a feed that has not landed (`NotReady`)."""
_ADLS_SCHEMES = ("abfs://", "abfss://")
_TABLE_LOCK_WAIT_S = 10.0

__all__ = ["DATED_BINDS", "SUFFIXES", "CredentialKind", "FileConfig", "FileSource", "ParquetDestination", "ParquetTable", "ParquetWriter", "read_file", "write_file"]


class FileConfig(SourceConfig):
    model_config = ConfigDict(extra="forbid")

    root: str | None = None
    """A folder or URL that relative queries are under; without it, the working directory."""
    credential_kind: CredentialKind | None = None
    """How a root on Azure Data Lake signs in: `cli`, as `az login` did, or `workload_identity` in an AKS pod."""


def _format_path(template: str, binds: Mapping[str, Bind]) -> str:
    """Fill `{bind}` (and `{bind:spec}`) safely without attribute traversal, tuple binds, or Windows-illegal colons."""
    out: list[str] = []
    for literal, name, spec, conversion in string.Formatter().parse(template):
        out.append(literal)
        if name is None:
            continue
        if conversion is not None or name not in binds:
            msg = f"{template} names {{{name}}}, and its binds are {sorted(binds) or 'none'}"
            raise LookupError(msg)
        value = binds[name]
        if isinstance(value, tuple):
            msg = f"{template}: {{{name}}} is a list, which cannot fill part of a file path"
            raise TypeError(msg)
        if spec is not None and spec != "":
            out.append(format(value, spec))
        elif isinstance(value, datetime):
            out.append(value.isoformat().replace(":", "-"))
        elif isinstance(value, date):
            out.append(value.isoformat())
        else:
            out.append(str(value))
    return "".join(out)


@dataclass(frozen=True)
class FileSource:
    root: str | None = None
    credential_kind: CredentialKind | None = None

    def fetch(self, query: str | Http, binds: Mapping[str, Bind], /) -> pa.Table:
        if isinstance(query, Http):
            msg = f"a file source reads a path, not {query!r}"
            raise TypeError(msg)
        file = self.locate(_format_path(query, binds) if "{" in query else query)
        try:
            return read_file(file)
        except OSError as error:
            dated = [name for _, name, _, _ in string.Formatter().parse(query) if name in DATED_BINDS]
            if not dated or not _missing(file, error):
                raise
            when = ", ".join(str(binds.get(name)) for name in dict.fromkeys(dated))
            msg = f"{file.location} has not landed: the file for {when} is not there yet"
            raise NotReady(msg) from error

    def locate(self, path: str) -> Root:
        """`path` under the source's root, with its sign-in."""
        if self.root is not None and "://" not in path and not Path(path).is_absolute():
            base, _, options = self.root.partition("?")
            path = f"{base.rstrip('/')}/{path}" + (f"?{options}" if options else "")
        if self.credential_kind is not None and path.lower().startswith(_ADLS_SCHEMES) and "credential_kind=" not in path:
            path += f"{'&' if '?' in path else '?'}credential_kind={self.credential_kind}"
        return Root.at(path)

    def read_only(self) -> nullcontext[FileSource]:
        return nullcontext(self)  # a file is one moment


def read_file(file: Root) -> pa.Table:
    """One file as Arrow, by its suffix."""
    name = file.name.lower()
    if name.endswith(".parquet"):
        return file.read_arrow_table()
    data = file.read_bytes()
    if name.endswith(".csv"):
        try:
            text = pd.read_csv(io.BytesIO(data), dtype="str", keep_default_na=False, na_values=[""], encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            msg = f"{file.location}: could not read CSV: {error}"
            raise InvalidData(msg) from error
        return pa.table({str(column): pa.array(text[column], type=pa.string(), from_pandas=True) for column in text.columns})
    if name.endswith(".jsonl"):
        try:
            decoded = data.decode("utf-8-sig")
            rows = [json.loads(line, parse_float=Decimal) for line in decoded.splitlines() if line.strip()]
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            msg = f"{file.location}: invalid JSONL: {error}"
            raise InvalidData(msg) from error
        return _records(rows, file)
    if name.endswith(".json"):
        try:
            decoded = data.decode("utf-8-sig")
            parsed = json.loads(decoded, parse_float=Decimal)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            msg = f"{file.location}: invalid JSON: {error}"
            raise InvalidData(msg) from error
        return _records(parsed, file)
    msg = f"{file.location}: a file source reads {', '.join(SUFFIXES)}"
    raise ValueError(msg)


def _records(found: object, file: Root) -> pa.Table:
    if not isinstance(found, list) or not all(isinstance(record, dict) for record in found):
        msg = f"{file.location} is not a list of records"
        raise InvalidData(msg)
    return records_table(cast("list[dict[str, object]]", found), what=file.location)


def _missing(file: Root, error: OSError) -> bool:
    """Whether a read failed because the file is not there: Azure's filesystem may say so with a plain `OSError`."""
    if isinstance(error, FileNotFoundError):
        return True
    try:
        return not file.exists()
    except OSError:
        return False


def write_file(target: Root, table: pa.Table, row: type[Row]) -> None:
    """`table`, in `arrow_schema(row)`, as the file `target` names by its suffix, atomically. `.xlsx` is for people to
    read, without zones and with every number a float; CSV and Parquet keep decimals and zones exactly."""
    name = target.name.lower()
    if name.endswith(".parquet"):
        target.write_arrow_table(table)
    elif name.endswith(".csv"):
        target.write_bytes(_csv(table))
    elif name.endswith(".jsonl"):
        target.write_bytes("".join(_json(record, target) + "\n" for record in _json_records(table)).encode())
    elif name.endswith(".json"):
        target.write_bytes((_json(_json_records(table), target, indent=2) + "\n").encode())
    elif name.endswith(".xlsx"):
        target.write_bytes(_xlsx(table, row))
    else:
        msg = f"{target.location}: a file is written as .parquet, .csv, .json, .jsonl or .xlsx"
        raise ValueError(msg)


def _text(value: object) -> str:
    match value:
        case None:
            return ""
        case bool():
            return "true" if value else "false"
        case datetime() | date():
            return value.isoformat()
        case _:
            return str(value)


def _csv(table: pa.Table) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(table.column_names)
    writer.writerows([_text(value) for value in record.values()] for record in table.to_pylist())
    return out.getvalue().encode()


def _json(value: object, target: Root, *, indent: int | None = None) -> str:
    try:
        return json.dumps(value, indent=indent, allow_nan=False)
    except ValueError as error:  # NaN or infinity, which JSON has no token for
        msg = f"{target.location}: a value JSON cannot carry: {error}"
        raise InvalidData(msg) from error


def _json_records(table: pa.Table) -> list[dict[str, object]]:
    """Decimals as text, so no reader rounds them; dates and datetimes as ISO 8601."""
    return [{column: str(value) if isinstance(value, Decimal) else value.isoformat() if isinstance(value, date) else value for column, value in record.items()} for record in table.to_pylist()]


def _xlsx(table: pa.Table, row: type[Row]) -> bytes:
    try:
        from openpyxl import Workbook  # noqa: PLC0415 -- the [excel] extra, imported only to write a workbook
    except ImportError as error:
        msg = "writing .xlsx needs the excel extra: install fi-core[excel]"
        raise ImportError(msg) from error
    zones = {column.name: ZoneInfo(column.zone or "UTC") for column in columns(row) if column.kind == "datetime"}
    workbook = Workbook()
    sheet = workbook.active
    if sheet is None:  # a new workbook always has one; openpyxl types it optional
        msg = "openpyxl made a workbook without a sheet"
        raise RuntimeError(msg)
    sheet.append(table.column_names)
    for record in table.to_pylist():
        sheet.append([_excel(value, zones.get(column)) for column, value in record.items()])
    data = io.BytesIO()
    workbook.save(data)
    return data.getvalue()


def _excel(value: object, zone: ZoneInfo | None) -> object:
    """A cell: an instant as the wall time of its column's zone, since Excel keeps none."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(zone or UTC).replace(tzinfo=None)
    return value


def _check_bound_tz(column: str, value: object, kind: pa.DataType) -> None:
    if pa.types.is_timestamp(kind) and kind.tz is not None and isinstance(value, datetime) and value.tzinfo is None:
        msg = f"{column}: {value} is naive, and a tz-aware timestamp ({kind.tz}) is needed: give it a zone"
        raise ValueError(msg)


def _align(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Reorder columns to match `schema` when the column set matches, then cast to `schema`."""
    if len(table.column_names) == len(schema.names) and set(table.column_names) == set(schema.names):
        table = table.select(schema.names)
    return table.cast(schema)


@dataclass(frozen=True)
class ParquetTable:
    """One table as one Parquet file that always has exactly `schema`: a dev stand-in for a SQL table. Rows are
    filtered by mask, not joined, so their order and the schema's not-null flags survive every operation."""

    file: Root
    schema: pa.Schema
    key: tuple[str, ...] = ()
    staged: dict[str, tuple[Root, pa.Table]] | None = field(default=None, repr=False)
    """A writer's pending files, by location, which `read` sees and `ParquetWriter.commit` lands; None: each write lands
    at once."""

    def describe(self) -> TableSpec | None:
        if not self._exists():
            return None
        stored = self._stored().schema
        found = {item.name: DestColumn(item.name, str(item.type), None, None, None, item.nullable, generated=False, defaulted=False) for item in stored}
        return TableSpec("parquet", self.file.location, found)

    def read(self) -> pa.Table:
        """The table, cast to its schema: the cast is the drift check, so a file that no longer matches its row fails
        here."""
        return _align(self._stored(), self.schema) if self._exists() else self.schema.empty_table()

    def locked(self, **equals: object) -> pa.Table:
        table = self.read()
        for column, value in equals.items():
            kind = _plain_type(self.schema.field(column).type)
            if value is None:
                mask = _arrow.is_null(table[column])
            else:
                _check_bound_tz(column, value, kind)
                mask = _arrow.fill_null(_arrow.equal(_plain(table[column]), pa.scalar(value, kind)), value=False)
            table = table.filter(mask)
        return table

    def delete(self, *, within: Within | None = None, matching: pa.Table | None = None) -> int:
        if within is not None:
            kind = self.schema.field(within.column).type
            _check_bound_tz(within.column, within.start, kind)
            _check_bound_tz(within.column, within.end, kind)
        if matching is not None and not len(matching):
            return 0
        if not self._exists():
            return 0
        table = self.read()
        if not len(table):
            return 0
        doomed: _arrow.Values = pa.chunked_array([pa.array(np.ones(len(table), dtype=bool))])
        if within is not None:
            kind = self.schema.field(within.column).type
            after_start = _arrow.greater_equal(table[within.column], pa.scalar(within.start, kind))
            doomed = _arrow.fill_null(_arrow.and_(after_start, _arrow.less(table[within.column], pa.scalar(within.end, kind))), value=False)
        if matching is not None:
            doomed = _arrow.and_(doomed, _matches(table, matching, matching.column_names))
        kept = table.filter(_arrow.invert(doomed))
        deleted = len(table) - len(kept)
        if deleted == 0:
            return 0
        self._write(kept)
        return deleted

    def upsert(self, rows: pa.Table) -> int:
        key = self._key("upsert")
        casted = _align(rows, self.schema)
        if not len(casted):
            return 0
        table = self.read()
        self._write(pa.concat_tables([table.filter(_arrow.invert(_matches(table, casted, key))), casted]))
        return len(casted)

    def insert_new(self, rows: pa.Table) -> int:
        key = self._key("insert_new")
        casted = _align(rows, self.schema)
        if not len(casted):
            return 0
        table = self.read()
        new = casted.filter(_arrow.invert(_matches(casted, table, key)))
        if not len(new):
            return 0
        self._write(pa.concat_tables([table, new]))
        return len(new)

    def insert(self, rows: pa.Table) -> int:
        casted = _align(rows, self.schema)
        if not len(casted):
            return 0
        self._write(pa.concat_tables([self.read(), casted]))
        return len(casted)

    def _key(self, operation: str) -> tuple[str, ...]:
        if not self.key:
            msg = f"{self.file.location}: {operation} matches rows by key, and the table has none"
            raise ValueError(msg)
        return self.key

    def _exists(self) -> bool:
        return (self.staged is not None and self.file.location in self.staged) or self.file.exists()

    def _stored(self) -> pa.Table:
        if self.staged is not None and self.file.location in self.staged:
            return self.staged[self.file.location][1]
        return self.file.read_arrow_table()

    def _write(self, table: pa.Table) -> None:
        if self.staged is not None:
            self.staged[self.file.location] = (self.file, table)
        else:
            self.file.write_arrow_table(table)


def _plain_type(kind: pa.DataType) -> pa.DataType:
    """A dictionary column's values' type: what a key is compared as."""
    return kind.value_type if pa.types.is_dictionary(kind) else kind


def _plain(values: pa.ChunkedArray) -> _arrow.Values:
    return _arrow.cast_to(values, values.type.value_type) if pa.types.is_dictionary(values.type) else values


def _matches(table: pa.Table, other: pa.Table, on: Sequence[str]) -> pa.ChunkedArray:
    """For each row of `table`, whether its `on` values equal those of a row of `other`; a null equals nothing."""
    names = list(on)
    numbered = pa.table({**{column: _plain(table[column]) for column in names}, "#": pa.array(np.arange(len(table)), pa.int64())})
    hits = numbered.join(pa.table({column: _plain(other[column]) for column in names}), keys=names, join_type="left semi")["#"]
    return pa.chunked_array([pa.array(np.isin(np.arange(len(table)), hits.to_numpy()))])


def _check_table_name(name: str) -> str:
    if not name or not name.strip() or "/" in name or "\\" in name or ".." in name or name in {".", ".."} or "\x00" in name:
        msg = f"parquet table name {name!r} must be a plain file name without path separators or '..'"
        raise ValueError(msg)
    return name


def _cleanup_empty_locks(folder: Root) -> None:
    if isinstance(folder.fs, pafs.LocalFileSystem):
        with suppress(OSError):
            Path((folder / ".locks").path).rmdir()


@dataclass
class ParquetWriter:
    """One write over a folder of `ParquetTable`s, `NAME.parquet`: nothing lands until `commit`."""

    folder: Root
    _staged: dict[str, tuple[Root, pa.Table]] = field(default_factory=dict)
    _locks: ExitStack | None = field(default=None, repr=False)
    _locked_names: set[str] = field(default_factory=set, repr=False)

    def table(self, name: str, row: type[Row], key: Sequence[str] = ()) -> ParquetTable:
        safe = _check_table_name(name)
        if self._locks is not None and safe not in self._locked_names:
            self._locks.enter_context(held(self.folder / ".locks" / f"{safe}.lock", wait_s=_TABLE_LOCK_WAIT_S))
            self._locked_names.add(safe)
        return ParquetTable(self.folder / f"{safe}.parquet", arrow_schema(row), tuple(key), staged=self._staged)

    def commit(self) -> None:
        if not self._staged:
            return
        if self._locks is not None:
            for file, table in self._staged.values():
                file.write_arrow_table(table)
            self._staged.clear()
            return
        pending = list(self._staged.values())
        names = sorted({file.name.removesuffix(".parquet") for file, _ in pending})
        try:
            with ExitStack() as stack:
                for name in names:
                    stack.enter_context(held(self.folder / ".locks" / f"{name}.lock", wait_s=_TABLE_LOCK_WAIT_S))
                for file, table in pending:
                    file.write_arrow_table(table)
            self._staged.clear()
        finally:
            _cleanup_empty_locks(self.folder)


@dataclass(frozen=True)
class ParquetDestination:
    """A folder of Parquet tables, as a destination. Never for production: a framework refuses it there."""

    folder: Root

    @contextmanager
    def writing(self) -> Generator[ParquetWriter]:
        try:
            with ExitStack() as stack:
                yield ParquetWriter(self.folder, _locks=stack)
        finally:
            _cleanup_empty_locks(self.folder)
