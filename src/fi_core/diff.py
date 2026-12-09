"""How two frames of one table differ: rows added, removed and changed, by key. Shadow reconciliation, replay, diff and
regress all compare with it. Pure.

Both frames must be typed by the same row (or come from tables cast to one schema), so a column has one dtype on both
sides. With a key, rows are matched by it, vectorized with one merge, and a matched row that differs in any column is
changed, by column; floats (and decimals) may differ by a tolerance, absolute or relative, whichever is larger. Without
a key, rows are compared as a multiset: a row repeated once more is one added."""

import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

type Tolerance = float | Mapping[str, float]
type Kind = Literal["added", "removed", "changed"]

DIFF_COLUMNS = ("key", "kind", "column", "before", "after")
"""Columns of `FrameDiff.diffs`: the row's `key` as JSON, its `kind`, the `column` that changed (null for a row added
or removed), and the values `before` and `after` as JSON (a whole row's, for one added or removed)."""


@dataclass(frozen=True)
class FrameDiff:
    before_rows: int
    after_rows: int
    matched: int
    """Rows on both sides, equal in every column within tolerance."""
    added: int
    removed: int
    changed: int
    """Rows on both sides that differ in at least one column."""
    columns: dict[str, int] = field(default_factory=dict)
    """Changed rows, by the column that changed."""
    diffs: pd.DataFrame = field(default_factory=lambda: _diffs([]), repr=False)
    """One row per added or removed row, and per changed value, with `DIFF_COLUMNS`, ready to save as Parquet."""

    @property
    def same(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def summary(self, *, sample: int = 5) -> str:
        """For a person: the counts, then the first `sample` differences."""
        head = f"{self.before_rows} rows before, {self.after_rows} after: {self.matched} matched, {self.added} added, {self.removed} removed, {self.changed} changed"
        if self.columns:
            head += " (" + ", ".join(f"{column}: {count}" for column, count in sorted(self.columns.items())) + ")"
        lines = [f"  {_line(row)}" for row in self.diffs.head(sample).to_dict("records")]
        more = [f"  and {len(self.diffs) - sample} more differences"] if len(self.diffs) > sample else []
        return "\n".join([head, *lines, *more])


def _line(row: Mapping[Hashable, object]) -> str:
    """One difference: a changed value by key and column, or a row added or removed, by key, or whole where the frames
    have no key."""
    kind, key = row["kind"], row["key"]
    if kind == "changed":
        return f"changed {key} {row['column']}: {row['before']} -> {row['after']}"
    return f"{kind} {row['after'] if kind == 'added' else row['before']}" if pd.isna(key) else f"{kind} {key}"


def diff_frames(before: pd.DataFrame, after: pd.DataFrame, *, key: Sequence[str], tolerance: Tolerance = 0.0) -> FrameDiff:
    """How `after` differs from `before`. A key repeated on either side raises `ValueError`."""
    if sorted(map(str, before.columns)) != sorted(map(str, after.columns)):
        msg = f"the frames have different columns: {sorted(map(str, before.columns))} and {sorted(map(str, after.columns))}"
        raise ValueError(msg)
    if not key:
        return _multiset(before, after)
    on = list(key)
    for side, frame in (("before", before), ("after", after)):
        if (repeated := frame.duplicated(on, keep=False)).any():
            msg = f"{side} repeats keys ({', '.join(on)}), e.g. {_json(_record(frame.loc[repeated, on].iloc[0]))}"
            raise ValueError(msg)
    merged = _comparable(before).merge(_comparable(after), on=on, how="outer", suffixes=("", "\x00after"), indicator=True, validate="one_to_one")
    removed, added, both = merged[merged["_merge"] == "left_only"], merged[merged["_merge"] == "right_only"], merged[merged["_merge"] == "both"]
    values = [str(column) for column in before.columns if column not in on]
    records: list[dict[str, object]] = []
    records += [{"key": _key(row, on), "kind": "removed", "column": None, "before": _json({c: row[c] for c in values}), "after": None} for row in removed.to_dict("records")]
    records += [{"key": _key(row, on), "kind": "added", "column": None, "before": None, "after": _json({c: row[f"{c}\x00after"] for c in values})} for row in added.to_dict("records")]
    changed_columns: dict[str, int] = {}
    any_change = np.zeros(len(both), dtype=bool)
    for column in values:
        left, right = both[column], both[f"{column}\x00after"]
        differs = ~_same(left, right, _tolerance(tolerance, column))
        if count := int(differs.sum()):
            changed_columns[column] = count
            any_change |= differs
            records += [
                {"key": _key(row, on), "kind": "changed", "column": column, "before": _json(row[column]), "after": _json(row[f"{column}\x00after"])} for row in both[differs].to_dict("records")
            ]
    changed = int(any_change.sum())
    return FrameDiff(len(before), len(after), len(both) - changed, len(added), len(removed), changed, changed_columns, _diffs(records))


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    """Categoricals as their values, so two frames whose categories differ still compare; ints and bools nullable, so
    an outer merge's missing side is NA, not a float NaN that would turn 20 into 20.0 and round past 2**53."""
    return frame.reset_index(drop=True).astype({column: _nullable(frame[column].dtype) for column in frame.columns})


def _nullable(dtype: ExtensionDtype | np.dtype) -> str | ExtensionDtype | np.dtype:
    if isinstance(dtype, pd.CategoricalDtype):
        return "str"
    if isinstance(dtype, np.dtype) and dtype.kind in "biu":
        return {"b": pd.BooleanDtype(), "i": pd.Int64Dtype(), "u": pd.UInt64Dtype()}[dtype.kind]
    return dtype


def _tolerance(tolerance: Tolerance, column: str) -> float:
    return float(tolerance) if isinstance(tolerance, int | float) else float(tolerance.get(column, 0.0))


def _same(left: pd.Series, right: pd.Series, tolerance: float) -> np.ndarray:
    both_null = (left.isna() & right.isna()).to_numpy(dtype=bool)
    numeric = pd.api.types.is_float_dtype(left.dtype) or (isinstance(left.dtype, pd.ArrowDtype) and left.dtype.kind == "f")
    if tolerance and (numeric or _is_decimal(left)):
        a, b = left.astype("float64").to_numpy(), right.astype("float64").to_numpy()
        with np.errstate(invalid="ignore"):
            close = np.abs(a - b) <= np.maximum(tolerance, tolerance * np.maximum(np.abs(a), np.abs(b)))
        return both_null | np.nan_to_num(close, nan=0).astype(bool)
    equal = (left == right).fillna(value=False).to_numpy(dtype=bool)
    return both_null | equal


def _is_decimal(series: pd.Series) -> bool:
    return isinstance(series.dtype, pd.ArrowDtype) and str(series.dtype.pyarrow_dtype).startswith("decimal")


def _multiset(before: pd.DataFrame, after: pd.DataFrame) -> FrameDiff:
    columns = [str(column) for column in before.columns]
    counts = _comparable(before).value_counts(dropna=False).rename("before").to_frame().join(_comparable(after)[columns].value_counts(dropna=False).rename("after").to_frame(), how="outer").fillna(0)
    records: list[dict[str, object]] = []
    added = removed = 0
    for values, old, new in zip(counts.index, counts["before"], counts["after"], strict=True):
        delta = int(new) - int(old)
        record = _json(dict(zip(columns, values if isinstance(values, tuple) else (values,), strict=True)))
        if delta > 0:
            added += delta
            records += [{"key": None, "kind": "added", "column": None, "before": None, "after": record}] * delta
        elif delta < 0:
            removed -= delta
            records += [{"key": None, "kind": "removed", "column": None, "before": record, "after": None}] * -delta
    return FrameDiff(len(before), len(after), len(before) - removed, added, removed, 0, {}, _diffs(records))


def _diffs(records: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series([record[column] for record in records], dtype="str") for column in DIFF_COLUMNS})


def _key(row: Mapping[Hashable, object], on: Sequence[str]) -> str | None:
    return _json({column: row[column] for column in on})


def _record(row: pd.Series) -> dict[str, object]:
    return {str(column): value for column, value in row.items()}


def _json(value: object) -> str | None:
    if value is None:
        return None
    plain = {str(k): _plain(v) for k, v in value.items()} if isinstance(value, dict) else _plain(value)
    return json.dumps(plain, default=str)


def _plain(value: object) -> object:  # noqa: PLR0911 -- one return per kind of scalar
    """A frame's scalar as JSON holds it: null for every kind of missing, text for dates and decimals."""
    match value:
        case None | bool() | int() | str():
            return value
        case float():
            return None if np.isnan(value) else value
        case _ if value is pd.NaT or value is pd.NA:
            return None
        case pd.Timestamp() | datetime() | date():
            return value.isoformat()
        case Decimal():
            return None if value.is_nan() else str(value)
        case np.generic():
            return _plain(value.item())
        case _:
            return str(value)
