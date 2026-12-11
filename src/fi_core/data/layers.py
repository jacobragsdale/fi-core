"""Layers and patches: where a run's datasets come from when not from their sources, and the small changes laid over
them. Each dataset is answered by the first layer that has it, else by its source:

- `FolderLayer`, a folder of files, one per dataset, `NAME.parquet`, `NAME.csv`, `NAME.jsonl` or `NAME.json`, such as
  a fixture, with its date in `fixture.json`;
- `SnapshotLayer`, a saved run, whose `inputs/NAME.parquet` holds each dataset as it loaded, read through the row as it
  is now (a field the row gained since, with a default, is filled).

A layer answers a dataset whole; its needs are not computed. On top, `Patches` change rows by key as each dataset
lands, so what depends on it sees it patched: `NAME.csv` or `NAME.parquet` upserts (a matching row takes the file's
columns and keeps its others; a new key is appended, null where the file has no column), and `NAME.delete.csv` lists
keys to delete. A patched frame is validated again, always as `fail`."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from fi_core.data.dataset import Dataset, Part
from fi_core.data.row import arrow_schema, conform, convert_column, frame
from fi_core.errors import InvalidData
from fi_core.files import read_file
from fi_core.storage import Root

type Fetch = Callable[[Dataset], Part]
"""Reads a dataset from a file through the run's loader, so it is validated and recorded as any load is."""
FOLDER_SUFFIXES = (".parquet", ".csv", ".jsonl", ".json")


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


def _date_in(file: Root) -> date:
    found: object = json.loads(file.read_bytes())
    value = found.get("as_of_date") if isinstance(found, dict) else None
    if not isinstance(value, str):
        msg = f"{file.location} has no as_of_date"
        raise ValueError(msg)  # noqa: TRY004 -- a malformed file is bad data, not a bad argument
    return date.fromisoformat(value)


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

    def read(self, dataset: Dataset, fetch: Fetch, *, portfolios: Sequence[str] | None = None) -> Part:  # noqa: ARG002 -- folder files are validated whole before slicing
        file = self.file(dataset)
        if file is None:
            msg = f"{self.root.location} has no file for {dataset.name}"
            raise FileNotFoundError(msg)
        return fetch(dataset.file(file.location if "://" in file.location else Path(file.location)))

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

    def read(self, dataset: Dataset, fetch: Fetch, *, portfolios: Sequence[str] | None = None) -> Part:  # noqa: ARG002 -- a snapshot is read as saved, not fetched
        file = self.root / "inputs" / f"{dataset.name}.parquet"
        filters: list[tuple[str, str, object]] | None = None
        if dataset.per is not None and portfolios is not None:
            if not portfolios:
                return dataset.saved(pa.Table.from_arrays([pa.array([], field.type) for field in arrow_schema(dataset.row)], schema=arrow_schema(dataset.row))), pd.DataFrame(
                    {"reason": pd.Series([], dtype="str")}
                )
            filters = [(dataset.per, "in", list(portfolios))]
        try:
            rows = dataset.saved(file.read_arrow_table(filters=filters))
        except ValueError as error:
            error.add_note(f"while reading {file.location}")
            raise
        return rows, pd.DataFrame({"reason": pd.Series([], dtype="str")})

    def as_of_date(self) -> date | None:
        return _date_in(self.root / "run.json")


class Patched(BaseModel):
    """One patch file applied, as a run's record lists it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    folder: str
    dataset: str
    upserted: int = 0
    deleted: int = 0


@dataclass(frozen=True)
class Patches:
    """Patch folders, applied in order as each dataset lands."""

    folders: Sequence[Root]
    applied: list[Patched] = field(default_factory=list)
    """What applied, filled as datasets land."""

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

    def apply(self, dataset: Dataset, rows: pd.DataFrame) -> pd.DataFrame:
        """`rows` with every patch of `dataset` applied, in folder order, and validated again, always as `fail`."""
        for folder in self.folders:
            upserts = next((file for suffix in (".parquet", ".csv") if (file := folder / f"{dataset.name}{suffix}").exists()), None)
            deletes = folder / f"{dataset.name}.delete.csv"
            if upserts is None and not deletes.exists():
                continue
            records = conform(rows, dataset.row, name=dataset.name)[0].to_pylist()
            upserted = deleted = 0
            if upserts is not None:
                records, upserted = _upsert(dataset, records, read_file(upserts), where=upserts.location)
            if deletes.exists():
                records, deleted = _delete(dataset, records, read_file(deletes), where=deletes.location)
            loose = pa.schema([item.with_nullable(nullable=True) for item in arrow_schema(dataset.row)])
            try:
                rows = frame(conform(pa.Table.from_pylist(records, schema=loose), dataset.row, name=dataset.name, key=dataset.key)[0])
            except InvalidData as error:
                error.add_note(f"while patching {dataset.name} from {folder.location}")
                raise
            self.applied.append(Patched(folder=folder.location, dataset=dataset.name, upserted=upserted, deleted=deleted))
        return rows


def _typed(dataset: Dataset, patch: pa.Table, *, where: str) -> dict[str, list[object]]:
    """A patch's columns, typed by the row, so its `"5"` matches a frame's `5`."""
    if unknown := sorted(set(patch.column_names) - set(dataset.row.model_fields)):
        msg = f"{where}: {dataset.name} has no columns {unknown}: a patch sets columns of its row alone"
        raise InvalidData(msg)
    if missing := [column for column in dataset.key if column not in patch.column_names]:
        msg = f"{where}: a patch of {dataset.name} needs its key columns, and {missing} is missing"
        raise InvalidData(msg)
    return {column: convert_column(dataset.row, column, patch.column(column), name=f"{where}: {dataset.name}").to_pylist() for column in patch.column_names}


def _key(record: Mapping[str, object], dataset: Dataset) -> tuple[object, ...]:
    return tuple(record[column] for column in dataset.key)


def _upsert(dataset: Dataset, records: list[dict[str, object]], patch: pa.Table, *, where: str) -> tuple[list[dict[str, object]], int]:
    if not dataset.key:
        msg = f"{where}: {dataset.name} has no key, so a patch cannot match its rows"
        raise InvalidData(msg)
    values = _typed(dataset, patch, where=where)
    position = {_key(record, dataset): i for i, record in enumerate(records)}
    for j in range(patch.num_rows):
        change = {column: found[j] for column, found in values.items()}
        if (i := position.get(_key(change, dataset))) is not None:
            records[i] = records[i] | change
        else:
            position[_key(change, dataset)] = len(records)
            records.append(dict.fromkeys(dataset.row.model_fields) | change)
    return records, int(patch.num_rows)


def _delete(dataset: Dataset, records: list[dict[str, object]], patch: pa.Table, *, where: str) -> tuple[list[dict[str, object]], int]:
    values = _typed(dataset, patch.select([column for column in dataset.key if column in patch.column_names]) if dataset.key else patch, where=where)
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
