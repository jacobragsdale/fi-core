"""Markers a row's field annotations carry, and the field types rows share. Pure: no pandas, no pyarrow.

class Position(Row):
    account_id: Annotated[str, MaxLength(20)]
    quantity: Annotated[Decimal, Precision(18, 4)]
    updated_at: Annotated[datetime, Zone("America/New_York")] | None
"""

import re
from dataclasses import KW_ONLY, dataclass
from datetime import datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import GetJsonSchemaHandler, StringConstraints
from pydantic.json_schema import CoreSchema, JsonSchemaValue

__all__ = ["Agg", "Aggregate", "Format", "FormatKind", "Id", "MaxLength", "Precision", "RunId", "Step", "UtcDatetime", "Zone"]

type FormatKind = Literal["number", "money", "pct", "bps", "price", "price32"]
type Step = Literal["32nd", "half", "quarter", "eighth"]
type Aggregate = Literal["sum", "mean", "weighted_mean", "min", "max"]

_FORMAT_KINDS: frozenset[str] = frozenset({"number", "money", "pct", "bps", "price", "price32"})
_STEPS: frozenset[str] = frozenset({"32nd", "half", "quarter", "eighth"})
_AGGREGATES: frozenset[str] = frozenset({"sum", "mean", "weighted_mean", "min", "max"})
_CURRENCY_RE = re.compile(r"\A[A-Z]{3}\Z")
_MAX_DECIMALS = 15
_MAX_PRECISION = 38


@dataclass(frozen=True, slots=True)
class Format:
    """How a number column is displayed (`basis.format`). Rates and spreads (`pct`, `bps`) are fractions: 0.0045 is 45 bp."""

    kind: FormatKind
    decimals: int | None = None
    _: KW_ONLY
    currency: str | None = None
    step: Step | None = None

    def __post_init__(self) -> None:
        if self.kind not in _FORMAT_KINDS:
            msg = f"Format kind {self.kind!r} must be one of {sorted(_FORMAT_KINDS)}"
            raise ValueError(msg)
        if self.decimals is not None and (isinstance(self.decimals, bool) or not isinstance(self.decimals, int) or not 0 <= self.decimals <= _MAX_DECIMALS):
            msg = f"Format decimals must be an int from 0 to {_MAX_DECIMALS}, got {self.decimals!r}"
            raise ValueError(msg)
        if self.kind == "money":
            if self.currency is None or not _CURRENCY_RE.match(self.currency):
                msg = f"Format(kind='money') requires an ISO 4217 currency code such as 'USD', got {self.currency!r}"
                raise ValueError(msg)
        elif self.currency is not None:
            msg = f"Format(kind={self.kind!r}) does not accept currency={self.currency!r}; currency is for 'money' only"
            raise ValueError(msg)
        if self.step is not None:
            if self.kind != "price32":
                msg = f"Format(kind={self.kind!r}) does not accept step={self.step!r}; step is for 'price32' only"
                raise ValueError(msg)
            if self.step not in _STEPS:
                msg = f"Format step {self.step!r} must be one of {sorted(_STEPS)}"
                raise ValueError(msg)

    def to_wire(self) -> dict[str, object]:
        """The `basis.format` JSON object, with keys sorted and omitted `None` fields."""
        payload: dict[str, object] = {"kind": self.kind}
        if self.currency is not None:
            payload["currency"] = self.currency
        if self.decimals is not None:
            payload["decimals"] = self.decimals
        if self.step is not None:
            payload["step"] = self.step
        return dict(sorted(payload.items()))

    def __get_pydantic_json_schema__(self, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        schema = handler(core_schema)
        resolved = handler.resolve_ref_schema(schema)
        resolved["x-basis-format"] = self.to_wire()
        return schema


@dataclass(frozen=True, slots=True)
class Agg:
    """Default rollup measure for a numeric column (`basis.agg`), matching `@basis/parallax`'s `LayoutMeasure`."""

    how: Aggregate
    weight: str | None = None

    def __post_init__(self) -> None:
        if self.how not in _AGGREGATES:
            msg = f"Agg how {self.how!r} must be one of {sorted(_AGGREGATES)}"
            raise ValueError(msg)
        if self.how == "weighted_mean":
            if not isinstance(self.weight, str) or not self.weight.strip():
                msg = "Agg('weighted_mean') requires a weight column name on the same row"
                raise ValueError(msg)
        elif self.weight is not None:
            msg = f"Agg({self.how!r}) does not accept weight={self.weight!r}; weight is for 'weighted_mean' only"
            raise ValueError(msg)

    def to_wire(self) -> dict[str, object]:
        payload: dict[str, object] = {"how": self.how}
        if self.weight is not None:
            payload["weight"] = self.weight
        return payload

    def __get_pydantic_json_schema__(self, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        schema = handler(core_schema)
        resolved = handler.resolve_ref_schema(schema)
        resolved["x-basis-agg"] = self.to_wire()
        return schema


@dataclass(frozen=True, slots=True)
class Precision:
    """A `Decimal` column's digits in all, and after the point, as SQL's `DECIMAL(precision, scale)`."""

    precision: int
    scale: int

    def __post_init__(self) -> None:
        if isinstance(self.precision, bool) or not isinstance(self.precision, int) or not 1 <= self.precision <= _MAX_PRECISION:
            msg = f"Precision precision must be an int from 1 to {_MAX_PRECISION}, got {self.precision!r}"
            raise ValueError(msg)
        if isinstance(self.scale, bool) or not isinstance(self.scale, int) or not 0 <= self.scale <= self.precision:
            msg = f"Precision scale must be an int from 0 to {self.precision}, got {self.scale!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class MaxLength:
    """The most characters a `str` column holds."""

    chars: int

    def __post_init__(self) -> None:
        if isinstance(self.chars, bool) or not isinstance(self.chars, int) or self.chars < 1:
            msg = f"MaxLength chars must be a positive int, got {self.chars!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Zone:
    """The IANA zone a `datetime` column's naive values are in, in its sources and destinations. In a frame a datetime
    is always UTC. Without one, a naive value is refused: the moment it names would be a guess."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.name.strip():
            msg = f"Zone name must be a non-empty IANA time zone, got {self.name!r}"
            raise ValueError(msg)
        try:
            ZoneInfo(self.name)
        except (ZoneInfoNotFoundError, ValueError) as error:
            msg = f"{self.name!r} is not an IANA time zone, such as 'UTC' or 'America/New_York'"
            raise ValueError(msg) from error


UtcDatetime = Annotated[datetime, Zone("UTC")]
"""A datetime whose naive source values are UTC."""
Id = Annotated[str, StringConstraints(min_length=1, max_length=64)]
"""A key from a source system, such as a portfolio's id."""
RunId = Annotated[str, StringConstraints(pattern=r"^[0-9A-Za-z][0-9A-Za-z._-]{0,127}$")]
"""Names a run, and the snapshot folder it saves."""
