"""Files: the `file` source, file writers, and `ParquetTable`, a table kept as one Parquet file.

**Reading.** A `file` dataset's query is a path or URL, relative to the source's `root` where it has one, and
`{as_of_date}` (or any bind) in it is filled from the run's binds, as `data/{as_of_date}/positions.csv`. A file dated
by one of `DATED_BINDS` that is not there is `NotReady` (exit 3): a feed that has not landed. `.parquet` reads as
written; `.csv` reads every value as text (an empty field is null), so `001234` stays a string where the row says so;
`.json` (a list of records) and `.jsonl` (a record per line) read numbers with a point as exact decimals, with a column
for every key any record has; `.xlsx` (the `[excel]` extra) reads its first sheet as a CSV reads: the first row the
header, every cell as text (a number as Python writes it, a date or datetime in ISO 8601, a boolean `true` or
`false`), an empty cell null. A `fi_core.data.FileQuery` says the rest: a format the suffix does not, a CSV's
separator, encoding and rows before its header, or a workbook's sheet. Every file answers with every row, whatever a
call binds. A root on Azure Data Lake signs in as `credential_kind` says (see `fi_core.storage`).

**Writing.** `write_file` writes a row's table as `.parquet`, `.csv`, `.json` or `.jsonl`, by the target's suffix,
atomically. CSV and Parquet keep decimals and zones exactly.

**`ParquetTable`** is a dev stand-in for a SQL table (`kind = "parquet-table"`): the four operations of
`fi_core.data.table.Table` over one file that always has its row's schema. A `ParquetWriter` stages every write and
lands each file when it commits, in the order they were first written; a publish that touches several tables is not
atomic across them, and nothing guards against two processes writing one folder at once."""

import csv
import io
import json
import string
import zipfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from pydantic import ConfigDict

from fi_core import _arrow
from fi_core.data._records import records_table
from fi_core.data.dataset import FileFormat, FileQuery
from fi_core.data.row import Row, arrow_schema
from fi_core.data.source import Bind, SourceConfig
from fi_core.data.table import DestColumn, TableSpec, Within, delete_mask
from fi_core.errors import InvalidData, NotReady
from fi_core.storage import Root

type CredentialKind = Literal["cli", "workload_identity"]
SUFFIXES = (".parquet", ".csv", ".json", ".jsonl", ".xlsx")
"""What a file source reads."""
DATED_BINDS = frozenset({"as_of_date", "interval_start", "interval_end", "start", "end"})
"""Binds that date a path: a missing file whose path names one is a feed that has not landed (`NotReady`)."""
_ADLS_SCHEMES = ("abfs://", "abfss://")
_PLAIN_DECIMAL_SCALE = 6
"""The largest scale whose decimals `str(Decimal)` writes in plain notation, as Arrow does; above it, as `0E-7`."""

__all__ = ["DATED_BINDS", "SUFFIXES", "CredentialKind", "FileConfig", "FileSource", "ParquetDestination", "ParquetTable", "ParquetWriter", "read_file", "write_file"]


class FileConfig(SourceConfig):
    model_config = ConfigDict(extra="forbid")

    root: str | None = None
    """A folder or URL that relative queries are under; without it, the working directory."""
    windows_root: str | None = None
    """Optional Windows path or UNC share (`\\\\server\\share\\...`) used instead of `root` on Windows."""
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

    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table:
        path = query.path if isinstance(query, FileQuery) else query
        file = self.locate(_format_path(path, binds) if "{" in path else path)
        try:
            return read_file(file, query if isinstance(query, FileQuery) else None)
        except OSError as error:
            dated = [name for _, name, _, _ in string.Formatter().parse(path) if name in DATED_BINDS]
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


def read_file(file: Root, query: FileQuery | None = None) -> pa.Table:
    """One file as Arrow, in the format `query` names, else by its suffix, read as `query` says."""
    how = query if query is not None else FileQuery(file.path)
    match how.format if how.format is not None else _format_of(file):
        case "parquet":
            return file.read_arrow_table()
        case "csv":
            return _read_csv(file.read_bytes(), file, how)
        case "xlsx":
            return _read_xlsx(file.read_bytes(), file, how)
        case "jsonl":
            try:
                decoded = file.read_bytes().decode(how.encoding)
                rows = [json.loads(line, parse_float=Decimal) for line in decoded.splitlines() if line.strip()]
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                msg = f"{file.location}: invalid JSONL: {error}"
                raise InvalidData(msg) from error
            return _records(rows, file)
        case "json":
            try:
                parsed = json.loads(file.read_bytes().decode(how.encoding), parse_float=Decimal)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                msg = f"{file.location}: invalid JSON: {error}"
                raise InvalidData(msg) from error
            return _records(parsed, file)


def _format_of(file: Root) -> FileFormat:
    name = file.name.lower()
    if found := next((suffix for suffix in SUFFIXES if name.endswith(suffix)), None):
        return cast("FileFormat", found.removeprefix("."))
    msg = f"{file.location}: a file source reads {', '.join(SUFFIXES)}; a FileQuery names the format of any other file"
    raise ValueError(msg)


def _read_csv(data: bytes, file: Root, how: FileQuery) -> pa.Table:
    """Every value as text, an empty field null, after `how.skip_rows` lines."""
    try:
        text = pd.read_csv(io.BytesIO(data), dtype="str", keep_default_na=False, na_values=[""], encoding=how.encoding, sep=how.sep, skiprows=how.skip_rows or None)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        msg = f"{file.location}: could not read CSV: {error}"
        raise InvalidData(msg) from error
    return pa.table({str(column): pa.array(text[column], type=pa.string(), from_pandas=True) for column in text.columns})


def _read_xlsx(data: bytes, file: Root, how: FileQuery) -> pa.Table:
    """One sheet, after `how.skip_rows` rows: its first row the header, every cell as text, an empty cell null."""
    try:
        from openpyxl import load_workbook  # noqa: PLC0415 -- the [excel] extra, imported only to read a workbook
    except ImportError as error:
        msg = "reading .xlsx needs the excel extra: install fi-core[excel]"
        raise ImportError(msg) from error
    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        msg = f"{file.location}: could not read the workbook: {error}"
        raise InvalidData(msg) from error
    try:
        names = workbook.sheetnames
        if isinstance(how.sheet, int) and how.sheet >= len(names):
            msg = f"{file.location} has {len(names)} sheet(s), {names}, and no sheet {how.sheet}"
            raise InvalidData(msg)
        if isinstance(how.sheet, str) and how.sheet not in names:
            msg = f"{file.location} has no sheet {how.sheet!r}: its sheets are {names}"
            raise InvalidData(msg)
        sheet = workbook[names[how.sheet] if isinstance(how.sheet, int) else how.sheet]
        rows = [[_cell(value) for value in row] for row in sheet.iter_rows(min_row=how.skip_rows + 1, values_only=True)]
    finally:
        workbook.close()
    while rows and all(value is None for value in rows[-1]):
        rows.pop()  # a sheet's trailing blank rows are formatting, not records
    if not rows:
        msg = f"{file.location}: sheet {how.sheet!r} has no header row"
        raise InvalidData(msg)
    header, *body = rows
    width = max(len(row) for row in rows)
    while width and header[width - 1] is None and all(len(row) < width or row[width - 1] is None for row in body):
        width -= 1  # trailing blank columns, the same
    names_found = [name if name is not None else "" for name in header[:width]] + [""] * (width - len(header))
    if blank := [index for index, name in enumerate(names_found) if not name]:
        msg = f"{file.location}: sheet {how.sheet!r} has columns without a header, at positions {blank}"
        raise InvalidData(msg)
    if repeated := sorted({name for name in names_found if names_found.count(name) > 1}):
        msg = f"{file.location}: sheet {how.sheet!r} names more than one column {repeated}"
        raise InvalidData(msg)
    return pa.table({name: pa.array([row[index] if index < len(row) else None for row in body], pa.string()) for index, name in enumerate(names_found)})


def _cell(value: object) -> str | None:
    """A cell as text, as a CSV holds it: an empty cell or empty text is null."""
    match value:
        case None | "":
            return None
        case datetime() if value.time() == time() and value.tzinfo is None:
            return value.date().isoformat()  # a date cell: Excel keeps a date as a datetime at midnight
        case _:
            return _text(value)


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


def write_file(target: Root, table: pa.Table) -> None:
    """`table`, as a row's `arrow_schema` gives it, as the file `target` names by its suffix, atomically."""
    name = target.name.lower()
    if name.endswith(".parquet"):
        target.write_arrow_table(table)
    elif name.endswith(".csv"):
        target.write_bytes(_csv(table))
    elif name.endswith(".jsonl"):
        target.write_bytes("".join(_json(record, target) + "\n" for record in _json_records(table)).encode())
    elif name.endswith(".json"):
        target.write_bytes((_json(_json_records(table), target, indent=2) + "\n").encode())
    else:
        msg = f"{target.location}: a file is written as .parquet, .csv, .json or .jsonl"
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
    """`table` as CSV, built column by column in Arrow: each value as `_text` writes it and quoted as `csv.writer`
    quotes it (a delimiter, quote or line break; a lone empty field), so the bytes are the ones a row-by-row writer
    makes, without a Python object per cell."""
    header = io.StringIO()
    csv.writer(header, lineterminator="\n").writerow(table.column_names)
    if not table.num_rows:
        return header.getvalue().encode()
    lone = table.num_columns == 1
    cells = [_csv_quoted(_csv_cells(table.column(index)), lone=lone) for index in range(table.num_columns)]
    lines = _arrow.join_element_wise(*cells, separator=",") if len(cells) > 1 else cells[0]
    rows = _arrow.join_element_wise(lines, pa.scalar("", pa.large_string()), separator="\n")
    return header.getvalue().encode() + _string_bytes(rows)


def _csv_cells(values: pa.ChunkedArray) -> _arrow.Values:
    """`values` as `_text` writes each, a null as an empty field, as `large_string`."""
    kind = values.type
    if pa.types.is_dictionary(kind):
        return _csv_cells(cast("pa.ChunkedArray", _arrow.cast_to(values, kind.value_type)))
    text: _arrow.Values
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        text = values
    elif pa.types.is_boolean(kind):
        text = _arrow.if_else(values, pa.scalar("true"), pa.scalar("false"))
    elif pa.types.is_integer(kind) or pa.types.is_date(kind) or (pa.types.is_decimal(kind) and 0 <= cast("pa.Decimal128Type", kind).scale <= _PLAIN_DECIMAL_SCALE):
        text = _arrow.cast_to(values, pa.string())
    elif pa.types.is_timestamp(kind) and cast("pa.TimestampType", kind).unit == "us" and cast("pa.TimestampType", kind).tz in {None, "UTC"}:
        # "2026-01-02 03:04:05.000000Z" as `isoformat` writes it: "2026-01-02T03:04:05+00:00"
        text = _arrow.replace_substring(_arrow.cast_to(values, pa.string()), " ", "T")
        text = _arrow.replace_substring(_arrow.replace_substring(text, ".000000", ""), "Z", "+00:00")
    else:  # a float (Python's shortest repr, which Arrow's differs from), or a rarer type: as `_text` writes it
        text = pa.array([_text(value) for value in values.to_pylist()], pa.string())
    return _arrow.fill_null(_arrow.cast_to(text, pa.large_string()), "")


def _csv_quoted(cells: _arrow.Values, *, lone: bool) -> _arrow.Values:
    """`cells` quoted where `csv.writer` quotes them: one holding a delimiter, a quote or a line break, and the empty
    field of a single-column row, which would otherwise read as a blank line."""
    needs = _arrow.matches(cells, '[,"\r\n]' if not lone else '^$|[,"\r\n]')
    if not _arrow.any_true(needs):
        return cells
    quoted = _arrow.join_element_wise(pa.scalar("", pa.large_string()), _arrow.replace_substring(cells, '"', '""'), pa.scalar("", pa.large_string()), separator='"')
    return _arrow.if_else(needs, quoted, cells)


def _string_bytes(values: _arrow.Values) -> bytes:
    """The UTF-8 of every string in `values`, back to back, read from Arrow's buffers rather than one string a row."""
    array = values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values
    _, offsets, data = array.buffers()
    if offsets is None or data is None:
        return b""
    bounds = np.frombuffer(offsets, dtype=np.int64)
    start, end = int(bounds[array.offset]), int(bounds[array.offset + len(array)])
    return bytes(memoryview(data)[start:end])


def _json(value: object, target: Root, *, indent: int | None = None) -> str:
    try:
        return json.dumps(value, indent=indent, allow_nan=False)
    except ValueError as error:  # NaN or infinity, which JSON has no token for
        msg = f"{target.location}: a value JSON cannot carry: {error}"
        raise InvalidData(msg) from error


def _json_records(table: pa.Table) -> list[dict[str, object]]:
    """Decimals as text, so no reader rounds them; dates and datetimes as ISO 8601."""
    return [{column: str(value) if isinstance(value, Decimal) else value.isoformat() if isinstance(value, date) else value for column, value in record.items()} for record in table.to_pylist()]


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
        doomed = delete_mask(table, within=within, matching=matching)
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
        self._write(pa.concat_tables([table.filter(_arrow.invert(delete_mask(table, matching=casted.select(key)))), casted]))
        return len(casted)

    def insert_new(self, rows: pa.Table) -> int:
        key = self._key("insert_new")
        casted = _align(rows, self.schema)
        if not len(casted):
            return 0
        table = self.read()
        new = casted.filter(_arrow.invert(delete_mask(casted, matching=table.select(key))))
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


def _check_table_name(name: str) -> str:
    if not name or not name.strip() or "/" in name or "\\" in name or ".." in name or name in {".", ".."} or "\x00" in name:
        msg = f"parquet table name {name!r} must be a plain file name without path separators or '..'"
        raise ValueError(msg)
    return name


@dataclass
class ParquetWriter:
    """One write over a folder of `ParquetTable`s, `NAME.parquet`: nothing lands until `commit`."""

    folder: Root
    _staged: dict[str, tuple[Root, pa.Table]] = field(default_factory=dict)

    def table(self, name: str, row: type[Row], key: Sequence[str] = ()) -> ParquetTable:
        return ParquetTable(self.folder / f"{_check_table_name(name)}.parquet", arrow_schema(row), tuple(key), staged=self._staged)

    def commit(self) -> None:
        for file, table in self._staged.values():
            file.write_arrow_table(table)
        self._staged.clear()


@dataclass(frozen=True)
class ParquetDestination:
    """A folder of Parquet tables, as a destination. Never for production: a framework refuses it there."""

    folder: Root

    @contextmanager
    def writing(self) -> Generator[ParquetWriter]:
        yield ParquetWriter(self.folder)
