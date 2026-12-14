"""`Dataset` and `Provider`: one table declared once, beside its row: what it is, where it comes from, what its query
takes, and the rules its rows meet. A declaration only: importing one opens nothing. The `Loader` fetches it.

| Question | Fields |
|---|---|
| What | `name`, `row`, `key` |
| Where from | `source` + `query`, or `providers` + `default_provider` |
| With what | `needs`, `fills` (`.given`), `per`, `batch_on` |
| Held to what | `empty`, `extra_columns`, `on_invalid`, `max_invalid`, `check` |
| Tuning | `batch_size`, `timeout`, `max_rows`, `cacheable` |

`(source, query)` asks `source` for `query`. For a SQL source a `Path`, or a `str` ending in `.sql`, is a file and any
other `str` inline SQL; for `file`, a path or URL, and a `FileQuery` is a path with how to read it (its format, a CSV's
separator, encoding and leading rows, a workbook's sheet); an adapter source reads whichever of them it knows.

On a model's or job's class of datasets, a dataset is a descriptor: the class attribute is the `Dataset`, and the
instance attribute its frame. Its `name`, left empty, is the attribute it is declared under."""

import codecs
import hashlib
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Protocol, Self, cast, overload, override

import pandas as pd
import pyarrow as pa

from fi_core import _arrow
from fi_core.data.graph import RESERVED, Column, Fill, fits, is_list, need_type
from fi_core.data.row import OnInvalid, Row, arrow_schema, columns, conform, empty, empty_table, frame
from fi_core.errors import InvalidData, NotReady, SchemaError

__all__ = ["Check", "Dataset", "Empty", "FileFormat", "FileQuery", "Part", "Provider", "Query", "TablePart", "describe", "sql_binds"]

type Empty = Literal["not_ready", "error", "allow"]
"""What a load of no rows means: `not_ready`, the data has not landed (exit 3); `error`, a bug (exit 5); `allow`, fine."""
type Check = Callable[[pd.DataFrame], Sequence[str] | None] | Callable[[pd.DataFrame, date], Sequence[str] | None]
"""Rules across rows: raises (`ValueError`, `NotReady`, `InvalidData`) or returns the reasons rows disagree, none when
they agree. A check returns `None` or a sequence of `str`."""
type Part = tuple[pd.DataFrame, pd.DataFrame]
"""Rows that passed, as the dataset's frame, and those dropped, as text with their `reason`."""
type TablePart = tuple[pa.Table, pd.DataFrame]
"""Rows that passed, as the dataset's canonical Arrow table, and those dropped, as text with their `reason`."""

type FileFormat = Literal["parquet", "csv", "json", "jsonl", "xlsx"]
"""How a `file` source reads a file: by its suffix, unless a `FileQuery` names its format."""

_FILE_FORMATS = frozenset({"parquet", "csv", "json", "jsonl", "xlsx"})


def _check_positive_int(value: int | None, field_name: str, where: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        msg = f"{where}: {field_name} must be a positive int, got {value!r}"
        raise ValueError(msg)


def _check_positive_float(value: float | None, field_name: str, where: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0):
        msg = f"{where}: {field_name} must be a positive finite number, got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class FileQuery:
    """A query for a `file` source that is more than a path. `path` may name binds, as a `str` query does, and is
    read as `format` says, else as its suffix says. `sep`, `skip_rows` and `encoding` say how to read a CSV (rows
    skipped come before its header; `encoding` reads JSON and JSONL too), `sheet` and `skip_rows` a workbook (`.xlsx`,
    the `[excel]` extra): the sheet's name, or its position from 0. Every CSV or workbook cell reads as text, so the row
    types it, as a CSV's does."""

    path: str
    _: KW_ONLY
    format: FileFormat | None = None
    sep: str = ","
    encoding: str = "utf-8-sig"
    skip_rows: int = 0
    sheet: str | int = 0

    def __post_init__(self) -> None:
        where = f"FileQuery({self.path!r})"
        if not isinstance(self.path, str) or not self.path.strip():
            msg = f"{where}: path must be a non-empty str"
            raise ValueError(msg)
        if self.format is not None and self.format not in _FILE_FORMATS:
            msg = f"{where}: format must be one of {sorted(_FILE_FORMATS)}, got {self.format!r}"
            raise ValueError(msg)
        if not isinstance(self.sep, str) or len(self.sep) != 1 or self.sep in {'"', "\r", "\n"}:
            msg = f"{where}: sep must be one character, not a quote or a line break, got {self.sep!r}"
            raise ValueError(msg)
        try:
            codecs.lookup(self.encoding)
        except (LookupError, TypeError) as error:
            msg = f"{where}: encoding {self.encoding!r} is not one Python knows"
            raise ValueError(msg) from error
        if isinstance(self.skip_rows, bool) or not isinstance(self.skip_rows, int) or self.skip_rows < 0:
            msg = f"{where}: skip_rows must be an int of at least 0, got {self.skip_rows!r}"
            raise ValueError(msg)
        if isinstance(self.sheet, bool) or not isinstance(self.sheet, str | int) or (isinstance(self.sheet, int) and self.sheet < 0) or self.sheet == "":
            msg = f"{where}: sheet must be a sheet's name, or its position from 0, got {self.sheet!r}"
            raise ValueError(msg)


type Query = str | Path | FileQuery


@dataclass(frozen=True)
class Provider:
    """One backend of a dataset: its source and query, and what makes its columns the row's."""

    source: str
    """The name of a source the environment defines; `file` always exists."""
    query: Query
    rename: Mapping[str, str] = field(default_factory=dict)
    """`{source column: row field}`, applied before validation. A nested JSON field is named by its dot-path, as
    `{"quote.close": "price"}`."""
    transform: Callable[[pa.Table], pa.Table] | None = None
    """A pure function applied after `rename` and before validation, for what a backend does not produce directly."""
    batch_size: int | None = None
    timeout: float | None = None
    max_rows: int | None = None

    def __post_init__(self) -> None:
        where = f"provider ({self.source}, {self.query})"
        _check_positive_int(self.batch_size, "batch_size", where)
        _check_positive_float(self.timeout, "timeout", where)
        _check_positive_int(self.max_rows, "max_rows", where)
        targets = list(self.rename.values())
        if len(set(targets)) != len(targets):
            msg = f"{where}: rename maps more than one column to the same field: {dict(self.rename)}"
            raise ValueError(msg)

    def prepare(self, table: pa.Table, *, name: str) -> pa.Table:
        """`rename`, then `transform`."""
        if self.rename:
            names = [self.rename.get(column, column) for column in table.column_names]
            if repeated := sorted({column for column in names if names.count(column) > 1}):
                msg = f"{name}: after its provider's rename, more than one column is named {repeated}"
                raise SchemaError(msg, reasons=(msg,))
            table = table.rename_columns(names)
        return self.transform(table) if self.transform is not None else table


class _Frames(Protocol):
    @property
    def frames(self) -> Mapping[str, pd.DataFrame]: ...


@dataclass(frozen=True, eq=False)  # by identity: a declaration, and its mappings do not hash
class Dataset:
    name: str
    """Names its frame and its snapshot file. Empty: the attribute it is declared under."""
    row: type[Row]
    _: KW_ONLY
    key: tuple[str, ...] = ()
    """Columns whose values no two rows share."""
    source: str | None = None
    query: Query | None = None
    providers: Mapping[str, Provider] = field(default_factory=dict)
    """Named backends, chosen by the environment without changing consumers. Excludes `source` and `query`."""
    default_provider: str | None = None
    """None: the first declared."""
    pinned: bool = False
    """True when `.using(name)` pinned this dataset to a single provider; environment overrides do not displace it."""
    needs: Mapping[str, object] = field(default_factory=dict)
    """The values its query takes beyond the run's scope, by name and type: `str`, `int`, `float`, `date`,
    `datetime`, or `list[...]` of one, as `{"item_ids": list[str]}`. Filled with `.given(...)`."""
    fills: Mapping[str, Fill] = field(default_factory=dict)
    per: str | None = None
    """The column that slices it per portfolio: read in batches of the run's portfolios. None reads it whole."""
    batch_on: str | None = None
    """The list sent in batches: `portfolios` with `per`, else its only list need. With two list needs, name one."""
    empty: Empty | None = None
    """None: `allow` with `per`, `not_ready` without."""
    extra_columns: Literal["ignore", "forbid"] = "ignore"
    """A source column the row does not declare: ignored, as from a wide view, or refused."""
    on_invalid: OnInvalid = "fail"
    max_invalid: float = 0.01
    """Under `drop`, the most of its rows that may be dropped before the load fails, as a fraction."""
    check: Check | None = None
    """Rules across rows, called with `(frame)` or `(frame, as_of_date)`: raises `ValueError` on rows that disagree,
    or `NotReady` when the data has not landed; or returns the reasons rows disagree, as a list of `str` (empty: they
    agree), which fails the load as `InvalidData`."""
    batch_size: int | None = None
    timeout: float | None = None
    max_rows: int | None = None
    cacheable: bool = False
    """Whether a loader's cache may answer it, by `cache_key`."""

    def __post_init__(self) -> None:
        columns(self.row)
        self._check_providers()
        fields = self.row.model_fields
        if missing := [column for column in self.key if column not in fields]:
            msg = f"dataset {self.name}: its key names {missing}, which are not fields of {self.row.__name__}"
            raise TypeError(msg)
        if self.per is not None and self.per not in fields:
            msg = f"dataset {self.name}: per={self.per!r} is not a field of {self.row.__name__}: name the column that holds each row's portfolio id"
            raise TypeError(msg)
        self._check_needs()
        where = f"dataset {self.name}"
        _check_positive_int(self.batch_size, "batch_size", where)
        _check_positive_float(self.timeout, "timeout", where)
        _check_positive_int(self.max_rows, "max_rows", where)
        if isinstance(self.max_invalid, bool) or not isinstance(self.max_invalid, int | float) or not math.isfinite(self.max_invalid) or not 0 <= self.max_invalid <= 1:
            msg = f"dataset {self.name}: max_invalid is a fraction of its rows, from 0 to 1, not {self.max_invalid!r}"
            raise ValueError(msg)

    def __set_name__(self, owner: type, name: str) -> None:
        if not self.name:
            object.__setattr__(self, "name", name)

    def _check_providers(self) -> None:
        if self.providers:
            if self.source is not None or self.query is not None:
                msg = f"dataset {self.name}: give either source and query, or providers, not both"
                raise TypeError(msg)
            if self.default_provider is None:
                object.__setattr__(self, "default_provider", next(iter(self.providers)))
            elif self.default_provider not in self.providers:
                msg = f"dataset {self.name}: default_provider={self.default_provider!r} is not one of its providers, {sorted(self.providers)}"
                raise ValueError(msg)
        elif self.default_provider is not None:
            msg = f"dataset {self.name}: default_provider={self.default_provider!r} requires providers"
            raise ValueError(msg)
        elif self.source is None or self.query is None:
            msg = f"dataset {self.name}: give both source and query, or providers"
            raise TypeError(msg)

    def _check_needs(self) -> None:
        for name, annotation in self.needs.items():
            need_type(name, annotation, dataset=self.name)
        if reserved := sorted(set(self.needs) & set(RESERVED)):
            msg = f"dataset {self.name}: {reserved} are binds the run's scope gives, not needs: name the need otherwise"
            raise TypeError(msg)
        lists = [name for name, annotation in self.needs.items() if is_list(annotation)]
        if self.batch_on is None:
            if self.per is None and len(lists) > 1:
                msg = f"dataset {self.name}: it has two list needs, {lists}, and no per: say which is sent in batches, with batch_on"
                raise TypeError(msg)
            object.__setattr__(self, "batch_on", "portfolios" if self.per is not None else lists[0] if lists else None)
        elif self.batch_on == "portfolios" and self.per is None:
            msg = f"dataset {self.name}: batch_on='portfolios' needs per, the column that holds each row's portfolio id"
            raise TypeError(msg)
        elif self.batch_on != "portfolios" and self.batch_on not in lists:
            msg = f"dataset {self.name}: batch_on={self.batch_on!r} is not one of its list needs, {lists}{', nor portfolios' if self.per is not None else ''}"
            raise TypeError(msg)
        if unknown := sorted(set(self.fills) - set(self.needs)):
            msg = f"dataset {self.name}: it has no need named {unknown}; its needs are {sorted(self.needs) or 'none'}"
            raise TypeError(msg)
        for name, fill in self.fills.items():
            if not fits(self.needs[name], fill):
                msg = f"dataset {self.name}: need {name} is {self.needs[name]!r}, which {fill!r} cannot fill: a column fills a list of its values' type"
                raise TypeError(msg)

    def provider(self, name: str | None = None) -> Provider:
        """The named provider, else the default, or the single `(source, query)` as a `Provider`."""
        if self.providers:
            chosen = self.default_provider if name is None else name
            if chosen is None or chosen not in self.providers:
                msg = f"dataset {self.name}: no provider {chosen!r}; its providers are {sorted(self.providers)}"
                raise LookupError(msg)
            return self.providers[chosen]
        if name is not None:
            msg = f"dataset {self.name}: no provider {name!r}; it declares a single source ({self.source}) and no named providers"
            raise LookupError(msg)
        return Provider(source=cast("str", self.source), query=cast("Query", self.query))

    def all_providers(self) -> dict[str | None, Provider]:
        """Every provider by name; `None` names a single-source dataset's."""
        return dict(self.providers.items()) if self.providers else {None: self.provider()}

    def using(self, name: str) -> Dataset:
        """This dataset pinned to one of its providers."""
        return replace(self, providers={name: self.provider(name)}, default_provider=name, pinned=True)

    def given(self, **fills: Fill) -> Dataset:
        """This dataset with its needs filled: `SCORES.given(item_ids=positions["item_id"])`."""
        return replace(self, fills={**self.fills, **fills})

    def file(self, path: str | Path | FileQuery) -> Dataset:
        """The same dataset read from a file, for a what-if or a test."""
        return replace(self, source="file", query=path, providers={}, default_provider=None, pinned=False)

    def __getitem__(self, column: str) -> Column:
        """One of its columns, as the values that fill another dataset's list need: `positions["item_id"]`."""
        if column not in self.row.model_fields:
            msg = f"dataset {self.name} has no column {column!r}: its columns are {list(self.row.model_fields)}"
            raise KeyError(msg)
        return Column(self.name, column, self.row.model_fields[column].annotation, _ref=self)

    def depends_on(self) -> tuple[str, ...]:
        """The names of the datasets its fills read, which load before it."""
        return tuple(dict.fromkeys(name for fill in self.fills.values() for name in fill.datasets()))

    @overload
    def __get__(self, instance: None, owner: type) -> Self: ...
    @overload
    def __get__(self, instance: _Frames, owner: type) -> pd.DataFrame: ...
    def __get__(self, instance: _Frames | None, owner: type) -> Self | pd.DataFrame:
        return self if instance is None else instance.frames[self.name]

    @property
    def empty_rule(self) -> Empty:
        if self.empty is not None:
            return self.empty
        return "allow" if self.per is not None else "not_ready"

    def arrow_schema(self) -> pa.Schema:
        return arrow_schema(self.row)

    @override
    def __repr__(self) -> str:
        name = self.name or self.row.__name__
        parts = [f"Dataset({name!r}", f"row={self.row.__name__}"]
        if self.key:
            parts.append(f"key={self.key!r}")
        if self.per is not None:
            parts.append(f"per={self.per!r}")
        if self.providers:
            parts.append(f"providers={sorted(self.providers)!r}")
        elif self.source is not None:
            parts.append(f"source={self.source!r}")
        if self.needs:
            parts.append(f"needs={sorted(self.needs)!r}")
        return ", ".join(parts) + ")"

    def _repr_markdown_(self) -> str:
        info = describe(self)
        lines = [f"### Dataset `{info['name']}` (`{info['row']}`)"]
        meta_parts: list[str] = []
        if info["key"]:
            meta_parts.append(f"key={info['key']}")
        if info["per"] is not None:
            meta_parts.append(f"per=`{info['per']}`")
        meta_parts.append(f"empty=`{info['empty']}`")
        if info["needs"]:
            meta_parts.append(f"needs={list(cast('Mapping[str, object]', info['needs']))}")
        lines.append(" · ".join(meta_parts))
        lines.append("")
        lines.append("| column | type | nullable | format | agg | description |")
        lines.append("|---|---|---|---|---|---|")
        for col in cast("list[dict[str, object]]", info["columns"]):
            fmt = col.get("format")
            agg = col.get("agg")
            fmt_cell = f"`{json.dumps(fmt, sort_keys=True)}`" if fmt is not None else ""
            agg_cell = f"`{json.dumps(agg, sort_keys=True)}`" if agg is not None else ""
            desc = str(col.get("description") or "").replace("|", r"\|").replace("\r\n", " ").replace("\n", " ")
            lines.append(f"| `{col['name']}` | `{col['type']}` | {col['nullable']} | {fmt_cell} | {agg_cell} | {desc} |")
        return "\n".join(lines)

    def cache_key(self, provider: str | None, binds: Mapping[str, object], *, environment: str | None = None, query_hash: str | None = None) -> str:
        """A SHA-256 hex digest naming one load: environment, dataset name, provider, query hash, structural row schema
        and validation rules (excluding titles, descriptions and display markers), and sorted binds."""
        fields = [[item.name, str(item.type), item.nullable, col.zone, col.max_length] for item, col in zip(self.arrow_schema(), columns(self.row), strict=True)]
        rules = _strip_prose(self.row.model_json_schema(mode="validation"))
        schema = {"arrow": fields, "rules": rules, "key": list(self.key), "on_invalid": self.on_invalid, "extra_columns": self.extra_columns}
        canonical = {name: _canonical(value, dataset=self.name, bind=name) for name, value in sorted(binds.items())}
        text = json.dumps([environment, self.name, provider, query_hash, schema, canonical], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def validate_table(self, data: pa.Table | pd.DataFrame) -> TablePart:
        """One fetch's rows as a canonical Arrow table, held to the row: naive datetimes are wall times in their `Zone`."""
        return conform(data, self.row, name=self.name, key=self.key, on_invalid=self.on_invalid, extra=self.extra_columns, naive="in_zone")

    def validate(self, data: pa.Table | pd.DataFrame) -> Part:
        """One fetch's rows, held to the row: naive datetimes are wall times in their `Zone`, as sources give them."""
        table, dropped = self.validate_table(data)
        return frame(table), dropped

    def saved_table(self, data: pa.Table | pd.DataFrame) -> pa.Table:
        """Restore canonical values. Recheck keys and declarative constraints, skip function validators on
        stored fields (they may convert input units), and validate new fields filled from defaults."""
        table, _ = conform(data, self.row, name=self.name, key=self.key, extra="ignore", missing="default", naive="in_zone", stored=True)
        return table

    def saved(self, data: pa.Table | pd.DataFrame) -> pd.DataFrame:
        """Rows a snapshot, layer or patch saved, before the row may have gained a field: a field with a default is
        filled, one the row dropped is ignored, and every row must pass."""
        return frame(self.saved_table(data))

    def check_table_rules(self, table: pa.Table, as_of_date: date | None = None) -> None:
        """Enforce `empty_rule` and `check` on a finished or patched table (projecting to pandas only when `check` is set)."""
        self._check_empty(table.num_rows, as_of_date)
        if self.check is not None:
            self._check_frame(frame(table), as_of_date)

    def _check_empty(self, row_count: int, as_of_date: date | None) -> None:
        if row_count == 0 and self.empty_rule != "allow":
            when = f" for {as_of_date}" if as_of_date is not None else ""
            if self.empty_rule == "not_ready":
                msg = f"{self.name}: no rows{when}: has its data landed? Declare empty='allow' if none is acceptable"
                raise NotReady(msg)
            msg = f"{self.name}: no rows{when}, and it declares empty='error'"
            raise InvalidData(msg)

    def _check_frame(self, data: pd.DataFrame, as_of_date: date | None) -> None:
        if self.check is None:
            return
        try:
            _run_check(self.check, data, as_of_date, name=self.name)
        except NotReady, InvalidData:
            raise
        except ValueError as error:
            msg = f"{self.name}: its check failed: {error}"
            raise InvalidData(msg) from error

    def finish_table(self, parts: Sequence[TablePart], as_of_date: date | None = None) -> TablePart:
        """Arrow-native `finish`: concatenates batch tables without pandas round-trip, checks cross-batch duplicate
        keys in Arrow, enforces `max_invalid` and `empty_rule`, and projects to pandas only when `self.check` is set."""
        tables = [part for part, _ in parts if part.num_rows]
        whole = tables[0] if len(tables) == 1 else (pa.concat_tables(tables) if tables else empty_table(self.row))
        drops = [dropped for _, dropped in parts if len(dropped)]
        dropped = drops[0] if len(drops) == 1 else (pd.concat(drops, ignore_index=True) if drops else pd.DataFrame({"reason": pd.Series([], dtype="str")}))
        if len(tables) > 1 and self.key:
            shared = _duplicate_key_mask(whole, self.key)
            if shared is not None:
                dup_table = whole.filter(pa.array(shared))
                examples = [{column: str(value) for column, value in record.items()} for record in dup_table.select(list(self.key)).slice(0, 3).to_pylist()]
                reason = f"{', '.join(self.key)} returned by more than one batch"
                dup_text = _table_as_text(dup_table, reason)
                if self.on_invalid == "fail":
                    msg = f"{self.name}: duplicate {self.key} across batches, e.g. {examples}: does the query filter on its batch's ids?"
                    raise InvalidData(msg, failures=dup_text)
                dropped = pd.concat([dropped, dup_text], ignore_index=True)
                whole = whole.filter(pa.array(~shared))
        if (rows := whole.num_rows + len(dropped)) and len(dropped) / rows > self.max_invalid:
            msg = f"{self.name}: {len(dropped)} of {rows} rows fail validation, more than its max_invalid of {self.max_invalid:.2%}"
            raise InvalidData(msg, failures=dropped)
        self.check_table_rules(whole, as_of_date)
        return whole, dropped

    def finish(self, parts: Sequence[Part], as_of_date: date | None = None) -> Part:
        """Every fetch of one load as one frame, held to the rules across fetches: a key two fetches share fails under
        `fail` and drops every row of it under `drop`; more than `max_invalid` dropped fails; no rows is as `empty`
        says; then `check`. Raises `InvalidData` or `NotReady`."""
        frames = [part for part, _ in parts if len(part)]
        whole = frames[0] if len(frames) == 1 else (pd.concat(frames, ignore_index=True) if frames else empty(self.row))
        drops = [dropped for _, dropped in parts if len(dropped)]
        dropped = drops[0] if len(drops) == 1 else (pd.concat(drops, ignore_index=True) if drops else pd.DataFrame({"reason": pd.Series([], dtype="str")}))
        if len(frames) > 1 and self.key and (shared := whole.duplicated(list(self.key), keep=False)).any():
            examples = whole.loc[shared, list(self.key)].head(3).astype("str").to_dict("records")
            reason = f"{', '.join(self.key)} returned by more than one batch"
            if self.on_invalid == "fail":
                msg = f"{self.name}: duplicate {self.key} across batches, e.g. {examples}: does the query filter on its batch's ids?"
                raise InvalidData(msg, failures=_as_text(whole.loc[shared], reason))
            dropped = pd.concat([dropped, _as_text(whole.loc[shared], reason)], ignore_index=True)
            whole = whole.loc[~shared].reset_index(drop=True)
        if (rows := len(whole) + len(dropped)) and len(dropped) / rows > self.max_invalid:
            msg = f"{self.name}: {len(dropped)} of {rows} rows fail validation, more than its max_invalid of {self.max_invalid:.2%}"
            raise InvalidData(msg, failures=dropped)
        self._check_empty(len(whole), as_of_date)
        self._check_frame(whole, as_of_date)
        return whole, dropped


def _normalized_key_array(values: pa.Array) -> pa.Array:
    if not pa.types.is_floating(values.type):
        return values
    zeros = pa.array([0.0] * len(values), pa.float64())
    is_zero = cast("pa.Array", _arrow.fill_null(_arrow.equal(values, 0.0), value=False))
    return cast("pa.Array", _arrow.if_else(is_zero, zeros, values))


def _duplicate_key_mask(table: pa.Table, key: Sequence[str]) -> pd.Series | None:
    """Return a boolean mask of rows with duplicated keys, or `None` when every key is unique (Arrow fast path)."""
    normalized = {column: _normalized_key_array(table.column(column).combine_chunks()) for column in key}
    if len(key) == 1:
        if len(_arrow.unique(normalized[key[0]])) == table.num_rows:
            return None
    elif pa.table(normalized).group_by(list(key)).aggregate([]).num_rows == table.num_rows:
        return None
    key_frame = frame(pa.table(normalized))
    shared = key_frame.duplicated(list(key), keep=False)
    return shared if shared.any() else None


def _run_check(check: Check, data: pd.DataFrame, as_of_date: date | None, *, name: str) -> None:
    """Call `check` with `(frame)` when it takes one argument, else with `(frame, as_of_date)`. Reasons it returns
    raise `InvalidData`; a return that is neither `None` nor a sequence of `str` is a bug in the check, `TypeError`."""
    parameters = inspect.signature(check).parameters.values()
    positional = [p for p in parameters if p.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}]
    returned: object
    if len(positional) == 1 and not any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        returned = cast("Callable[[pd.DataFrame], object]", check)(data)
    elif as_of_date is None:
        msg = f"{name}: its check takes as_of_date, and the run's scope gives none"
        raise TypeError(msg)
    else:
        returned = cast("Callable[[pd.DataFrame, date], object]", check)(data, as_of_date)
    if returned is None:
        return
    if isinstance(returned, str | bytes) or not isinstance(returned, Sequence) or not all(isinstance(reason, str) for reason in returned):
        msg = f"{name}: its check returned {type(returned).__name__} {returned!r:.200}; a check returns None, or the reasons rows disagree as a list of str"
        raise TypeError(msg)
    reasons = tuple(cast("Sequence[str]", returned))
    if reasons:
        msg = f"{name}: its check failed: " + "; ".join(reasons)
        raise InvalidData(msg, reasons=reasons)


def _canonical(value: object, *, dataset: str, bind: str) -> object:
    match value:
        case None | bool() | int() | float() | str():
            return value
        case datetime():
            return {"$datetime": value.isoformat()}
        case date():
            return {"$date": value.isoformat()}
        case tuple() | list():
            return [_canonical(item, dataset=dataset, bind=bind) for item in cast("Sequence[object]", value)]
        case _:
            msg = f"dataset {dataset}: bind {bind}={value!r} is a {type(value).__name__}, which no cache key holds: a bind is a str, int, float, date, datetime, or a list of one"
            raise TypeError(msg)


def _safe_reason_target(column: str, existing: set[str], assigned: dict[str, pd.Series]) -> str:
    if column != "reason":
        return column
    target = "_reason"
    while target in existing or target in assigned:
        target = f"_{target}"
    return target


def _as_text(rows: pd.DataFrame, reason: str) -> pd.DataFrame:
    """Typed rows as dropped rows are kept: each value as text, null as null, with their `reason`."""
    existing = {str(column) for column in rows.columns}
    text: dict[str, pd.Series] = {}
    for column in rows.columns:
        target = _safe_reason_target(str(column), existing, text)
        text[target] = pd.Series([None if pd.isna(value) else str(value) for value in rows[column].tolist()], dtype="str")
    text["reason"] = pd.Series([reason] * len(rows), dtype="str")
    return pd.DataFrame(text)


def _table_as_text(table: pa.Table, reason: str) -> pd.DataFrame:
    """Arrow table rows as dropped rows are kept: each value as text, null as null, with their `reason`."""
    existing = set(table.column_names)
    text: dict[str, pd.Series] = {}
    for column in table.column_names:
        target = _safe_reason_target(column, existing, text)
        text[target] = pd.Series([None if value is None else str(value) for value in table.column(column).to_pylist()], dtype="str")
    text["reason"] = pd.Series([reason] * table.num_rows, dtype="str")
    return pd.DataFrame(text)


_PROSE_KEYS: frozenset[str] = frozenset({"title", "description", "x-basis-format", "x-basis-agg"})
_SCHEMA_MAPS: frozenset[str] = frozenset({"properties", "$defs", "dependentSchemas", "patternProperties"})


def _strip_prose(node: object, *, is_map: bool = False) -> object:
    if isinstance(node, dict):
        if is_map:
            return {key: _strip_prose(value, is_map=False) for key, value in node.items()}
        return {key: _strip_prose(value, is_map=key in _SCHEMA_MAPS) for key, value in node.items() if key not in _PROSE_KEYS}
    if isinstance(node, list):
        return [_strip_prose(item, is_map=False) for item in node]
    return node


_SQL_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'", re.DOTALL)
_SQL_BINDS = re.compile(r"%\((\w+)\)s|(?<![:\w]):([A-Za-z_]\w*)")


def sql_binds(sql: str) -> set[str]:
    """The bind names a SQL string references, as `%(name)s` (SQL Server) or `:name` (Oracle), outside comments and strings."""
    return {name for found in _SQL_BINDS.finditer(_SQL_COMMENTS.sub(" ", sql)) for name in found.groups() if name}


def _query_label(query: Query) -> str:
    match query:
        case Path():
            return query.name
        case str():
            return Path(query).name if query.endswith(".sql") else "<inline>"
        case FileQuery():
            return Path(query.path).name


def describe(dataset: Dataset) -> dict[str, object]:
    """Structured description of `dataset`: its metadata, providers, needs, and typed columns with display markers."""
    cols: list[dict[str, object]] = []
    for col in columns(dataset.row):
        info = dataset.row.model_fields[col.name]
        entry: dict[str, object] = {"name": col.name, "type": str(col.arrow_type), "nullable": col.nullable, "required": col.required}
        if info.title is not None:
            entry["title"] = info.title
        if info.description is not None:
            entry["description"] = info.description
        if col.format is not None:
            entry["format"] = col.format.to_wire()
        if col.agg is not None:
            entry["agg"] = col.agg.to_wire()
        cols.append(entry)
    providers = {(name if name is not None else "default"): {"source": spec.source, "query": _query_label(spec.query)} for name, spec in dataset.all_providers().items()}
    return {
        "name": dataset.name or dataset.row.__name__,
        "row": dataset.row.__name__,
        "key": list(dataset.key),
        "per": dataset.per,
        "empty": dataset.empty_rule,
        "needs": {name: str(annotation) for name, annotation in dataset.needs.items()},
        "fills": {name: repr(fill) for name, fill in dataset.fills.items()},
        "default_provider": dataset.default_provider,
        "providers": providers,
        "columns": cols,
    }
