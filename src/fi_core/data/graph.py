"""The loading graph: how a dataset's needs, the values its query takes beyond the as-of date, are filled from other
datasets of the same `Data`. A model's `Data` class is the whole graph, read top to bottom:

    class Data(Datasets):
        positions = POSITIONS
        scores = SCORES.given(item_ids=positions["item_id"])
        prices = PRICES.given(item_ids=positions["item_id"] | members["item_id"])
        ratings = RATINGS.given(issuers=compute(issuers_of, positions, scores))

A need is filled by a column of another dataset, `positions["item_id"]`, whose value is its distinct values, nulls
dropped, in first-seen order; by a union of columns, `a["x"] | b["y"]`, the distinct values across all of them; or by a
pure function, `compute(fn, *inputs)`, whose value is what `fn` returns from its inputs' frames, and the as-of
date where `AS_OF` is an input. Fills name datasets by their `name`, so a dataset replaced with `.given(...)` or
`.file(...)` still resolves. Pure: model code builds the graph, and the loader walks it."""

import functools
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from types import NoneType, UnionType
from typing import Annotated, Literal, Protocol, TypeAliasType, cast, get_args, get_origin, override

import numpy as np
import pandas as pd
from pydantic import TypeAdapter, ValidationError

SCALARS: tuple[type, ...] = (str, int, float, date, datetime)
"""The types a need may take, alone or as `list[...]` of one of them."""
RESERVED = ("as_of_date", "portfolios")
"""Binds every query may take without declaring them: the as-of date, and for a dataset with `per`, the batch's
portfolio ids."""


class _Named(Protocol):
    @property
    def name(self) -> str: ...


@dataclass(frozen=True)
class AsOf:
    """The as-of date, as an input of `compute`."""

    @override
    def __repr__(self) -> str:
        return "AS_OF"


AS_OF = AsOf()
"""The as-of date, as an input of `compute`: the function receives it as a `date`, where it sits among the
inputs."""


@dataclass(frozen=True)
class Column:
    """One column of a dataset, as the values that fill a list need: `DATASET["column"]`."""

    dataset: str
    """The dataset's name."""
    column: str
    annotation: object
    """The column's field annotation, which says what its values are."""

    def __or__(self, other: Column | Union) -> Union:
        return Union((self, *(other.columns if isinstance(other, Union) else (other,))))

    def datasets(self) -> tuple[str, ...]:
        return (self.dataset,)

    def value(self, frames: Mapping[str, pd.DataFrame], as_of_date: date | None = None) -> list[object]:  # noqa: ARG002 -- every fill's signature
        return distinct([frames[self.dataset][self.column]])

    @override
    def __repr__(self) -> str:
        return f'{self.dataset}["{self.column}"]'


@dataclass(frozen=True)
class Union:
    """Columns of datasets, as the distinct values across all of them: `a["x"] | b["y"]`."""

    columns: tuple[Column, ...]

    def __or__(self, other: Column | Union) -> Union:
        return Union((*self.columns, *(other.columns if isinstance(other, Union) else (other,))))

    def datasets(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(column.dataset for column in self.columns))

    def value(self, frames: Mapping[str, pd.DataFrame], as_of_date: date | None = None) -> list[object]:  # noqa: ARG002 -- every fill's signature
        return distinct([frames[column.dataset][column.column] for column in self.columns])

    @override
    def __repr__(self) -> str:
        return " | ".join(map(repr, self.columns))


@dataclass(frozen=True)
class Compute:
    """A pure function of datasets' frames, and the as-of date where `AS_OF` is an input, as the value of a need."""

    fn: Callable[..., object]
    inputs: tuple[str | AsOf, ...]
    """Each input's dataset name, or `AS_OF`, in the order `fn` receives them."""

    def datasets(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for name in self.inputs if isinstance(name, str)))

    def value(self, frames: Mapping[str, pd.DataFrame], as_of_date: date | None = None) -> object:
        if any(isinstance(name, AsOf) for name in self.inputs) and as_of_date is None:
            msg = f"{self!r} takes AS_OF, which needs an as_of_date"
            raise TypeError(msg)
        arguments = [as_of_date if isinstance(name, AsOf) else frames[name] for name in self.inputs]
        returned = self.fn(*arguments)
        return distinct([returned]) if isinstance(returned, pd.Series | pd.Index | np.ndarray | list | tuple | set | frozenset) else _plain(returned)

    @override
    def __repr__(self) -> str:
        return f"compute({getattr(self.fn, '__qualname__', repr(self.fn))}, {', '.join(map(str, self.inputs))})"


type Fill = Column | Union | Compute


def compute(fn: Callable[..., object], *inputs: _Named | AsOf) -> Compute:
    """A need's value, as what `fn` returns from `inputs`: datasets of the same `Data`, whose frames `fn` receives, and
    `AS_OF`, the as-of date, positionally. `fn` returns a list of plain values, or one value. It is model code: it runs
    in the parent process as the load reaches it, and its failure fails the load."""
    names = tuple(item if isinstance(item, AsOf) else item.name for item in inputs)
    return Compute(fn, names)


def distinct(columns: Sequence[Iterable[object]]) -> list[object]:
    """The distinct values across `columns`, nulls dropped, first seen first, as plain Python values."""
    seen: dict[object, None] = {}
    for values in columns:
        items: Iterable[object] = values.dropna().drop_duplicates().tolist() if isinstance(values, pd.Series | pd.Index) else values
        for value in items:
            if value is None or (isinstance(value, float) and value != value) or value is pd.NaT or value is pd.NA:  # noqa: PLR0124 -- NaN is the value unequal to itself
                continue
            seen.setdefault(_plain(value), None)
    return list(seen)


def _plain(value: object) -> object:
    """A numpy or pandas scalar as the Python value it holds."""
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value.item() if isinstance(value, np.generic) else value


def need_type(name: str, annotation: object, *, dataset: str) -> object:
    """A need's declared type, checked: one of `SCALARS`, or `list[...]` of one."""
    element = _element(annotation)
    if (element if element is not None else annotation) not in SCALARS:
        msg = f"dataset {dataset}: need {name} is {annotation!r}; a need is one of str, int, float, date and datetime, or list[...] of one"
        raise TypeError(msg)
    return annotation


def _element(annotation: object) -> object | None:
    """The element type of `list[X]`; None for anything else."""
    return get_args(annotation)[0] if get_origin(annotation) is list and len(get_args(annotation)) == 1 else None


def is_list(annotation: object) -> bool:
    return _element(annotation) is not None


def field_type(annotation: object) -> object:
    """A row field's type as a need sees it: its base, without `None` or constraints; a `Literal`'s values' type."""
    if isinstance(annotation, TypeAliasType):
        annotation = annotation.__value__
    if get_origin(annotation) in (typing.Union, UnionType) or isinstance(annotation, UnionType):
        options = [arg for arg in get_args(annotation) if arg is not NoneType]
        annotation = options[0] if len(options) == 1 else annotation
    if get_origin(annotation) is Annotated:
        return field_type(get_args(annotation)[0])
    if get_origin(annotation) is Literal:
        return type(get_args(annotation)[0])
    return annotation


def fits(need: object, fill: Fill) -> bool:
    """Whether a fill can fill a need of that type, as far as is known before the data loads: a column or a union fills
    a list of its values' type, an int column a list of floats too; a function's value is checked when it returns."""
    if isinstance(fill, Compute):
        return True
    element = _element(need)
    if element is None:
        return False
    columns = fill.columns if isinstance(fill, Union) else (fill,)
    return all(field_type(column.annotation) is element or (element is float and field_type(column.annotation) is int) for column in columns)


@functools.cache
def _need_adapter(need: object) -> TypeAdapter[object]:
    return TypeAdapter(cast("type[object]", need))


def checked(name: str, need: object, value: object, *, dataset: str) -> object:
    """A fill's value, validated as the need's type, as a value a query binds: a list as a tuple."""
    try:
        validated = _need_adapter(need).validate_python(value)
    except ValidationError as error:
        msg = f"dataset {dataset}: need {name} is {need!r}, and what fills it gave {value!r:.200}: {error.errors()[0]['msg']}"
        raise TypeError(msg) from None
    return tuple(validated) if isinstance(validated, list) else validated
