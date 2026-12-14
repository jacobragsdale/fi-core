"""Layers and patches: where a run's datasets come from when not from their sources, and the small changes laid over
them. Each dataset is answered by the first layer that has it, else by its source:

- `FolderLayer`, a folder of files, one per dataset, `NAME.parquet`, `NAME.csv`, `NAME.jsonl` or `NAME.json`, such as
  a fixture, with its date in `fixture.json`;
- `SnapshotLayer`, a saved run, whose `inputs/NAME.parquet` holds each dataset as it loaded, read through the row as it
  is now (a field the row gained since, with a default, is filled).

A layer answers a dataset whole; its needs are not computed. On top, `Patches` change rows by key as each dataset
lands, so what depends on it sees it patched: `NAME.csv` or `NAME.parquet` upserts (a matching row takes the file's
columns and keeps its others; a new key is appended, null where the file has no column), and `NAME.delete.csv` or
`NAME.delete.parquet` lists keys to delete. Patched values are validated strictly (always as `fail`), and `empty_rule`
and `check` are re-checked once patches land."""

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Protocol, cast

import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
from pydantic import BaseModel, ConfigDict

from fi_core import _arrow
from fi_core.data.dataset import Dataset, Part, TablePart
from fi_core.data.row import columns, convert_column, empty_table, frame, table_from_conformed, table_from_records
from fi_core.data.source import Bind, TooManyRowsError
from fi_core.errors import InvalidData
from fi_core.files import read_file
from fi_core.storage import Root

__all__ = ["FOLDER_SUFFIXES", "Fetch", "FolderLayer", "Layer", "Patched", "Patches", "SnapshotLayer", "TableFetch", "answering", "first_date", "select_portfolios"]

type Fetch = Callable[[Dataset], Part]
"""Reads a dataset from a file through the run's loader, so it is validated and recorded as any load is."""
type TableFetch = Callable[[Dataset], TablePart]
"""Arrow-native `Fetch` used by `Loader.load_arrow` and `load_all`."""
FOLDER_SUFFIXES = (".parquet", ".csv", ".jsonl", ".json")


def _no_drops() -> pd.DataFrame:
    return pd.DataFrame({"reason": pd.Series([], dtype="str")})


def select_portfolios(table: pa.Table, dataset: Dataset, portfolios: Bind | None) -> pa.Table:
    if dataset.per is None or not isinstance(portfolios, tuple):
        return table
    if not portfolios:
        return table.slice(0, 0)
    wanted = convert_column(dataset.row, dataset.per, pa.array(list(portfolios)), name=dataset.name)
    col: _arrow.Values = table.column(dataset.per)
    if pa.types.is_dictionary(col.type) or pa.types.is_dictionary(wanted.type):
        col = _arrow.cast_to(col, pa.string())
        wanted = cast("pa.Array", _arrow.cast_to(wanted, pa.string()))
    return table.filter(_arrow.fill_null(_arrow.is_in(col, wanted), value=False))


class Layer(Protocol):
    @property
    def name(self) -> str:
        """How a run's record names it: `folder:PATH` or `run:RUN_ID`."""
        ...

    def answers(self, dataset: Dataset) -> bool: ...

    def read(self, dataset: Dataset, fetch: Fetch, *, portfolios: Sequence[str] | None = None) -> Part: ...

    def as_of_date(self) -> date | None:
        """The date its data is of, which a run takes unless it is given one; None where it does not say."""
        ...


def _read_remote(file: Root, dataset: Dataset) -> pa.Table:
    raw = read_file(file)
    if dataset.max_rows is not None and raw.num_rows > dataset.max_rows:
        raise TooManyRowsError(file.location, dataset.max_rows)
    while any(pa.types.is_struct(item.type) for item in raw.schema):
        raw = raw.flatten()
    return raw


def _date_in(file: Root) -> date:
    found: object = json.loads(file.read_bytes())
    value = found.get("as_of_date") if isinstance(found, dict) else None
    if not isinstance(value, str):
        msg = f"{file.location} has no as_of_date"
        raise ValueError(msg)  # noqa: TRY004 -- a malformed file is bad data, not a bad argument
    return date.fromisoformat(value)


def _one_day(interval: object, file: Root) -> date | None:
    """`start..end`, as dates or UTC datetimes: the day when it is `[day 00:00Z, day+1 00:00Z)`, else None."""
    if interval is None:
        return None
    if not isinstance(interval, str) or interval.count("..") != 1:
        msg = f"{file.location}: its interval {interval!r} is not START..END"
        raise ValueError(msg)
    bounds = [_utc_instant(part.strip(), file) for part in interval.split("..")]
    start, end = bounds
    if start is None or end is None or start.time() != time() or end - start != timedelta(days=1):
        return None
    return start.date()


def _utc_instant(text: str, file: Root) -> datetime | None:
    """A bound of an interval as a UTC instant: a date is its UTC midnight; a naive datetime, in no zone, is None."""
    try:
        if len(text) == len("YYYY-MM-DD"):
            return datetime.combine(date.fromisoformat(text), time(), tzinfo=UTC)
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        msg = f"{file.location}: {text!r} in its interval is not an ISO 8601 date or datetime"
        raise ValueError(msg) from error
    if moment.tzinfo is None or moment.utcoffset() is None:
        return None
    return moment.astimezone(UTC)


@dataclass(frozen=True)
class FolderLayer:
    root: Root

    @property
    def name(self) -> str:
        return f"folder:{self.root.location}"

    def file(self, dataset: Dataset) -> Root | None:
        return next((file for suffix in FOLDER_SUFFIXES if (file := self.root / f"{dataset.name}{suffix}").exists()), None)

    def answers(self, dataset: Dataset) -> bool:
        return self.file(dataset) is not None

    def read_table(self, dataset: Dataset, fetch: TableFetch, *, portfolios: Sequence[str] | None = None, as_of_date: date | None = None) -> TablePart:  # noqa: ARG002 -- folder files are validated whole before slicing
        file = self.file(dataset)
        if file is None:
            msg = f"{self.root.location} has no file for {dataset.name}"
            raise FileNotFoundError(msg)
        if not isinstance(file.fs, pafs.LocalFileSystem):
            raw = _read_remote(file, dataset)
            resolved_date = as_of_date if as_of_date is not None else self.as_of_date()
            return dataset.finish_table([dataset.validate_table(raw)], resolved_date)
        return fetch(dataset.file(Path(file.location)))

    def read(self, dataset: Dataset, fetch: Fetch, *, portfolios: Sequence[str] | None = None) -> Part:  # noqa: ARG002 -- folder files are validated whole before slicing
        file = self.file(dataset)
        if file is None:
            msg = f"{self.root.location} has no file for {dataset.name}"
            raise FileNotFoundError(msg)
        if not isinstance(file.fs, pafs.LocalFileSystem):
            table, dropped = dataset.finish_table([dataset.validate_table(_read_remote(file, dataset))], self.as_of_date())
            return frame(table), dropped
        return fetch(dataset.file(Path(file.location)))

    def as_of_date(self) -> date | None:
        file = self.root / "fixture.json"
        return _date_in(file) if file.exists() else None


@dataclass(frozen=True)
class SnapshotLayer:
    root: Root

    @property
    def name(self) -> str:
        return f"run:{self.root.name}"

    def answers(self, dataset: Dataset) -> bool:
        return (self.root / "inputs" / f"{dataset.name}.parquet").exists()

    def read_table(self, dataset: Dataset, fetch: TableFetch, *, portfolios: Sequence[str] | None = None, as_of_date: date | None = None) -> TablePart:  # noqa: ARG002 -- a snapshot is read as saved, not fetched
        file = self.root / "inputs" / f"{dataset.name}.parquet"
        filters: list[tuple[str, str, object]] | None = None
        if dataset.per is not None and portfolios is not None:
            if not portfolios:
                return empty_table(dataset.row), _no_drops()
            coerced = convert_column(dataset.row, dataset.per, pa.array(list(portfolios)), name=f"{file.location}: {dataset.name}").to_pylist()
            filters = [(dataset.per, "in", coerced)]
        try:
            table = dataset.saved_table(file.read_arrow_table(filters=filters))
        except ValueError as error:
            error.add_note(f"while reading {file.location}")
            raise
        return table, _no_drops()

    def read(self, dataset: Dataset, fetch: Fetch, *, portfolios: Sequence[str] | None = None) -> Part:  # noqa: ARG002 -- a snapshot is read as saved, not fetched
        table, dropped = self.read_table(dataset, lambda d: (empty_table(d.row), _no_drops()), portfolios=portfolios)
        return frame(table), dropped

    def as_of_date(self) -> date | None:
        """The run's `as_of_date`; else the day its `interval` covers, when that is exactly one whole UTC day. A run
        over several days, or over none, has no single date: None."""
        file = self.root / "run.json"
        found: object = json.loads(file.read_bytes())
        record = cast("Mapping[str, object]", found) if isinstance(found, dict) else {}
        if record.get("as_of_date") is None and "interval" in record:
            return _one_day(record["interval"], file)
        return _date_in(file)


class Patched(BaseModel):
    """One patch file applied, as a run's record lists it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    folder: str
    dataset: str
    upserted: int = 0
    deleted: int = 0


@dataclass(frozen=True)
class Patches:
    """Patch folders, applied in order as each dataset lands. Thread-safe across concurrent dataset loads."""

    folders: Sequence[Root]
    applied: list[Patched] = field(default_factory=list)
    """What applied, filled as datasets land."""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check(self, names: Sequence[str]) -> None:
        """Refuse a patch file that names no dataset the run reads: a misspelled file would otherwise patch nothing."""
        for folder in self.folders:
            if not folder.is_dir():
                msg = f"patches {folder.location} is not a folder"
                raise FileNotFoundError(msg)
            for file in folder.children():
                stem = file.name.removesuffix(".csv").removesuffix(".parquet").removesuffix(".delete")
                if file.name.endswith((".csv", ".parquet")) and stem not in names:
                    msg = f"patch {file.location} names no dataset the run reads: they are {sorted(names)}"
                    raise LookupError(msg)

    def _folder_files(self, dataset: Dataset) -> list[tuple[Root, Root | None, Root | None]]:
        found: list[tuple[Root, Root | None, Root | None]] = []
        for folder in self.folders:
            upserts = next((file for suffix in (".parquet", ".csv") if (file := folder / f"{dataset.name}{suffix}").exists()), None)
            deletes = next((file for suffix in (".delete.parquet", ".delete.csv") if (file := folder / f"{dataset.name}{suffix}").exists()), None)
            if upserts is not None or deletes is not None:
                found.append((folder, upserts, deletes))
        return found

    def apply_table(self, dataset: Dataset, table: pa.Table, *, as_of_date: date | None = None, portfolios: tuple[str, ...] | None = None) -> pa.Table:
        """Arrow-native patch application: validates patch columns (including key rules) without re-running
        `AfterValidator` on untouched rows, then re-checks `dataset.empty_rule` and `dataset.check`."""
        matches = self._folder_files(dataset)
        if not matches:
            return table
        records = select_portfolios(table, dataset, portfolios).to_pylist()
        entries: list[Patched] = []
        for folder, upserts, deletes in matches:
            upserted = deleted = 0
            try:
                if upserts is not None:
                    records, upserted = _upsert(dataset, records, read_file(upserts), where=upserts.location, portfolios=portfolios)
                if deletes is not None:
                    records, deleted = _delete(dataset, records, read_file(deletes), where=deletes.location)
            except InvalidData as error:
                error.add_note(f"while patching {dataset.name} from {folder.location}")
                raise
            entries.append(Patched(folder=folder.location, dataset=dataset.name, upserted=upserted, deleted=deleted))
        patched = table_from_records(records, dataset.row)
        dataset.check_table_rules(patched, as_of_date)
        with self._lock:
            self.applied.extend(entries)
        return patched

    def apply(self, dataset: Dataset, rows: pd.DataFrame, *, as_of_date: date | None = None, portfolios: tuple[str, ...] | None = None) -> pd.DataFrame:
        """`rows` with every patch of `dataset` applied, in folder order, validated strictly, and `empty_rule`/`check`
        re-checked."""
        if not self._folder_files(dataset):
            return rows
        table = table_from_conformed(rows, dataset.row, name=dataset.name)
        return frame(self.apply_table(dataset, table, as_of_date=as_of_date, portfolios=portfolios))


def _typed(dataset: Dataset, patch: pa.Table, *, where: str) -> dict[str, list[object]]:
    """A patch's columns, typed and validated by the row (including rules on keys and values), rejecting null keys."""
    if unknown := sorted(set(patch.column_names) - set(dataset.row.model_fields)):
        msg = f"{where}: {dataset.name} has no columns {unknown}: a patch sets columns of its row alone"
        raise InvalidData(msg)
    if missing := [column for column in dataset.key if column not in patch.column_names]:
        msg = f"{where}: a patch of {dataset.name} needs its key columns, and {missing} is missing"
        raise InvalidData(msg)
    typed: dict[str, list[object]] = {
        str(column): list(convert_column(dataset.row, column, patch.column(column), name=f"{where}: {dataset.name}", check_rules=True).to_pylist()) for column in patch.column_names
    }
    for key_column in dataset.key:
        if any(value is None for value in typed[key_column]):
            msg = f"{where}: patch for {dataset.name} has null in key column {key_column!r}"
            raise InvalidData(msg)
    return typed


def _key(record: Mapping[str, object], dataset: Dataset) -> tuple[object, ...]:
    return tuple(record[column] for column in dataset.key)


def _upsert(dataset: Dataset, records: list[dict[str, object]], patch: pa.Table, *, where: str, portfolios: tuple[str, ...] | None) -> tuple[list[dict[str, object]], int]:
    if not dataset.key:
        msg = f"{where}: {dataset.name} has no key, so a patch cannot match its rows"
        raise InvalidData(msg)
    values = _typed(dataset, patch, where=where)
    missing_non_null = [col.name for col in columns(dataset.row) if not col.nullable and col.name not in values]
    selected = None
    if dataset.per is not None and portfolios is not None:
        selected = set(convert_column(dataset.row, dataset.per, pa.array(list(portfolios), type=pa.string()), name=dataset.name).to_pylist())
    upserted = 0
    position = {_key(record, dataset): i for i, record in enumerate(records)}
    for j in range(patch.num_rows):
        change = {column: found[j] for column, found in values.items()}
        key_val = _key(change, dataset)
        i = position.get(key_val)
        if selected is not None and dataset.per is not None:
            portfolio = change.get(dataset.per, records[i][dataset.per] if i is not None else None)
            if portfolio not in selected:
                continue
        upserted += 1
        if i is not None:
            records[i] = records[i] | change
        else:
            if missing_non_null:
                msg = f"{where}: new row for {dataset.name} at key {key_val!r} is missing non-nullable columns {missing_non_null}"
                raise InvalidData(msg)
            position[key_val] = len(records)
            records.append(dict.fromkeys(dataset.row.model_fields) | change)
    return records, upserted


def _delete(dataset: Dataset, records: list[dict[str, object]], patch: pa.Table, *, where: str) -> tuple[list[dict[str, object]], int]:
    if not dataset.key:
        msg = f"{where}: {dataset.name} has no key, so a patch cannot match its rows"
        raise InvalidData(msg)
    values = _typed(dataset, patch.select([column for column in dataset.key if column in patch.column_names]), where=where)
    doomed = {tuple(values[column][j] for column in dataset.key) for j in range(patch.num_rows)}
    kept = [record for record in records if _key(record, dataset) not in doomed]
    return kept, len(records) - len(kept)


def first_date(layers: Sequence[Layer]) -> date | None:
    """The date of the first layer that says one."""
    return next((found for layer in layers if (found := layer.as_of_date()) is not None), None)


def answering(layers: Sequence[Layer], datasets: Mapping[str, Dataset]) -> dict[str, Layer]:
    """The layer that answers each dataset one does, by the dataset's name: the first that has it."""
    found: dict[str, Layer] = {}
    for dataset in datasets.values():
        if (layer := next((layer for layer in layers if layer.answers(dataset)), None)) is not None:
            found[dataset.name] = layer
    return found
