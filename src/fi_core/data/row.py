"""Rows: a table's columns declared once, as a pydantic model, and the one boundary every table crosses.

    class Position(Row):
        as_of: date
        account_id: Annotated[str, MaxLength(20)]
        quantity: Annotated[Decimal, Precision(18, 4)] = Field(gt=0)
        side: Literal["buy", "sell"]
        updated_at: Annotated[datetime, Zone("America/New_York")] | None

A column is a `str`, `int`, `float`, `bool`, `Decimal` (with its `Precision`), `date`, `datetime` or `Literal` of
strings, and `| None` where it may be null. The contract is `arrow_schema(row)`, the same for every consumer; a pandas
frame is a view of an Arrow table with one fixed mapping, `frame(table)`: the pandas-native dtype where one holds the
type exactly, Arrow-backed where none does, and never `object`.

| Annotation | Arrow | pandas |
|---|---|---|
| `float` | `float64` | `float64` (null is NaN) |
| `int`, `int \\| None` | `int64` | `int64`, `Int64` |
| `bool`, `bool \\| None` | `bool` | `bool`, `boolean` |
| `str` | `string` | `str` |
| `date` | `date32` | `datetime64[ms]` |
| `datetime` | `timestamp[us, UTC]` | `datetime64[us, UTC]` |
| `Literal[...]` | `dictionary<int32, string, ordered>` | ordered `CategoricalDtype` |
| `Decimal` with `Precision(p, s)` | `decimal128(p, s)` | `ArrowDtype(decimal128(p, s))` |

`conform` is the boundary. Arrow converts types, in one matrix that converts only where nothing is lost; vectorized
masks check nulls, `MaxLength`, `Literal` membership, compiled bounds, lengths and regex patterns, and keys; and
pydantic checks any remaining rules (`AfterValidator`, transforming constraints), its output becoming the column. A row
whose values fail is found by mask extraction or by bisecting the same conversion that failed, so the slow path cannot
disagree with the fast one.

Field validators (`@field_validator`, `@model_validator`) are refused: put rules in the annotation. `Row`'s own surface
is `of` alone, so a column may be named `columns` or `empty`; pydantic still reserves `schema`, `copy`, `json`, `dict`,
`validate`, `construct` and `from_orm`, which a source renames, as `rename={"schema": "schema_name"}`."""

import functools
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal
from types import NoneType, UnionType
from typing import Annotated, Literal, TypeAliasType, Union, assert_never, cast, get_args, get_origin, overload, override
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pyarrow as pa
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, PlainValidator, StringConstraints, TypeAdapter, ValidationError, WrapValidator
from pydantic.fields import FieldInfo

from fi_core import _arrow
from fi_core.data.schema import Agg, Format, MaxLength, Precision, Zone
from fi_core.errors import InvalidData, SchemaError

__all__ = [
    "FAILURES_SHOWN",
    "MAX_PRECISION",
    "SAFE_INT",
    "Column",
    "Extra",
    "Kind",
    "Missing",
    "Naive",
    "OnInvalid",
    "Row",
    "RowError",
    "arrow_schema",
    "columns",
    "conform",
    "convert_column",
    "decimal",
    "empty",
    "empty_table",
    "frame",
    "schema_key",
    "schema_with_key",
    "to_models",
]

type Kind = Literal["str", "int", "float", "bool", "decimal", "date", "datetime", "literal"]
type OnInvalid = Literal["fail", "drop"]
type Extra = Literal["forbid", "ignore"]
type Missing = Literal["fail", "default"]
type Naive = Literal["in_zone", "reject"]
"""What a naive datetime means: `in_zone`, a wall time in its column's `Zone`, as a source gives it; `reject`, a
mistake, as in what a job or model returns, where every datetime is aware."""

FAILURES_SHOWN = 20
"""How many failing rows an `InvalidData` message lists; its `failures` holds them all."""
MAX_PRECISION = 38
"""The most digits a decimal holds, in SQL Server and Oracle alike."""
SAFE_INT = 2**53
"""The largest integer a float holds exactly: a float converts to an `int` only within it."""
_MIN_INT64 = -(2**63)
_MAX_INT64 = 2**63 - 1
_OFFSET = r"[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"
_UNICODE_SHORTHAND = re.compile(r"(?<!\\)(?:\\\\)*\\[wWdDsS]")
_MARKERS = (Precision, MaxLength, Zone)
_DISPLAY_MARKERS = (Format, Agg)
_NUMERIC_KINDS: frozenset[Kind] = frozenset({"int", "float", "decimal"})
type _BoundOp = Literal["gt", "ge", "lt", "le"]
_BOUND_OPS: dict[str, tuple[_BoundOp, str]] = {"Gt": ("gt", "gt"), "Ge": ("ge", "ge"), "Lt": ("lt", "lt"), "Le": ("le", "le")}
_INT64_MAPPER = {pa.int64(): pd.Int64Dtype()}.get
_BOOL_MAPPER = {pa.bool_(): pd.BooleanDtype()}.get


@dataclass(frozen=True)
class _Bound:
    op: _BoundOp
    limit: object
    scalar: pa.Scalar


@dataclass(frozen=True)
class _Length:
    minimum: int | None = None
    maximum: int | None = None


@dataclass(frozen=True)
class _Pattern:
    pattern: str


type _Check = _Bound | _Length | _Pattern


class RowError(TypeError):
    """A row class whose fields a table cannot hold. Raised at its class statement."""


class Row(BaseModel):
    """Base of a table's row. Subclass it and annotate one field per column; a field's docstring describes its column."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True, revalidate_instances="always", allow_inf_nan=False, use_attribute_docstrings=True)

    @classmethod
    @override
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        columns(cls)

    @overload
    @classmethod
    def of(cls, data: pa.Table) -> pa.Table: ...

    @overload
    @classmethod
    def of(cls, data: pd.DataFrame) -> pd.DataFrame: ...

    @classmethod
    def of(cls, data: pa.Table | pd.DataFrame) -> pa.Table | pd.DataFrame:
        """`data` projected to this row's columns, in order, conformed strictly: what a model or job returns. Columns it
        does not declare are left out; a naive datetime is refused."""
        table, _ = conform(data, cls, name=cls.__name__, extra="ignore")
        return table if isinstance(data, pa.Table) else frame(table)


@functools.cache
def _zone_exists(name: str) -> bool:
    try:
        ZoneInfo(name)
    except ZoneInfoNotFoundError, ValueError:
        return False
    return True


@dataclass(frozen=True)
class Column:
    name: str
    kind: Kind
    nullable: bool
    arrow_type: pa.DataType
    required: bool
    """No default: a snapshot or result that lacks it fails even under `missing="default"`."""
    max_length: int | None = None
    zone: str | None = None
    """The zone of the column's naive values; None: a naive value is refused."""
    categories: tuple[str, ...] = ()
    """A `Literal`'s values, in declared order, which is their order."""
    checks: tuple[_Check, ...] = ()
    """Declarative constraints compiled to Arrow compute, checked alongside `MaxLength`."""
    rules: bool = False
    """The field carries pydantic rules that Arrow does not compile, checked via `TypeAdapter`."""
    format: Format | None = None
    """Optional `basis.format` display metadata for UIs and Arrow exports."""
    agg: Agg | None = None
    """Optional `basis.agg` default rollup measure."""
    _explicit_max_length: bool = field(default=False, repr=False, compare=False)


@functools.cache
def columns(row: type[Row]) -> tuple[Column, ...]:
    """`row`'s columns, in order. Raises `RowError`, naming `Row.field`, for a field a table cannot hold."""
    decorators = row.__pydantic_decorators__
    if decorators.field_validators or decorators.model_validators:
        msg = f"{row.__name__}: rows are validated column by column, so put validators in the annotation, as Annotated[float, AfterValidator(fn)]"
        raise RowError(msg)
    found = tuple(_column(row, name, info) for name, info in row.model_fields.items())
    if not found:
        msg = f"{row.__name__} declares no columns: annotate one field per column"
        raise RowError(msg)
    _check_agg_weights(row, found)
    return found


def _check_agg_weights(row: type[Row], found: tuple[Column, ...]) -> None:
    by_name = {column.name: column for column in found}
    for column in found:
        if column.agg is None or column.agg.weight is None:
            continue
        where = f"{row.__name__}.{column.name}"
        weight_name = column.agg.weight
        if weight_name == column.name:
            msg = f"{where}: weighted_mean weight cannot name the field itself ({weight_name!r})"
            raise RowError(msg)
        target = by_name.get(weight_name)
        if target is None:
            msg = f"{where}: weighted_mean weight {weight_name!r} is not a field of {row.__name__}"
            raise RowError(msg)
        if target.kind not in _NUMERIC_KINDS:
            msg = f"{where}: weighted_mean weight {weight_name!r} must be numeric (int, float or Decimal), not {target.kind}"
            raise RowError(msg)
        if target.nullable:
            msg = f"{where}: weighted_mean weight {weight_name!r} must not be nullable"
            raise RowError(msg)


def _unwrap(annotation: object, where: str) -> tuple[object, bool, list[object]]:
    """An annotation's base type, whether it may be null, and the metadata of every `Annotated` around it."""
    nullable, metadata = False, list[object]()
    while True:
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif get_origin(annotation) is Annotated:
            annotation, *extra = get_args(annotation)
            metadata.extend(extra)
        elif get_origin(annotation) in {Union, UnionType}:
            args = get_args(annotation)
            members = [member for member in args if member is not NoneType]
            if len(members) != 1 or NoneType not in args:
                msg = f"{where}: a column is one type, or one type | None, not {annotation}"
                raise RowError(msg)
            nullable, annotation = True, members[0]
        else:
            return cast("object", annotation), nullable, metadata


_KINDS: dict[object, Kind] = {str: "str", int: "int", float: "float", bool: "bool", Decimal: "decimal", date: "date", datetime: "datetime"}
_ARROW: dict[Kind, pa.DataType] = {"str": pa.string(), "int": pa.int64(), "float": pa.float64(), "bool": pa.bool_(), "date": pa.date32(), "datetime": pa.timestamp("us", tz="UTC")}


def _inferred_max_length(extra_rules: Sequence[object]) -> int | None:
    """Smallest declared positive max length from `MaxLen` / `StringConstraints.max_length`, when `MaxLength` is absent."""
    candidates: list[int] = []
    for item in extra_rules:
        if isinstance(item, StringConstraints):
            if type(item.max_length) is int and item.max_length >= 1:
                candidates.append(item.max_length)
        elif type(item).__module__ == "annotated_types" and type(item).__name__ == "MaxLen":
            maximum = getattr(item, "max_length", None)
            if type(maximum) is int and maximum >= 1:
                candidates.append(maximum)
    return min(candidates) if candidates else None


def _column(row: type[Row], name: str, info: FieldInfo) -> Column:  # noqa: PLR0912 -- validates every marker and compiles checks
    where = f"{row.__name__}.{name}"
    base, nullable, inner = _unwrap(info.annotation, where)
    metadata = [*inner, *info.metadata]
    extra_rules = _rule_metadata(metadata)
    required = info.is_required()
    if get_origin(base) is Literal:
        values = get_args(base)
        if not all(isinstance(value, str) for value in values):
            msg = f"{where}: a Literal column's values are strings, not {values}"
            raise RowError(msg)
        if markers := [item for item in metadata if isinstance(item, _MARKERS + _DISPLAY_MARKERS)]:
            msg = f"{where}: {markers[0]!r} does not apply to a Literal column"
            raise RowError(msg)
        return Column(name, "literal", nullable, pa.dictionary(pa.int32(), pa.string(), ordered=True), required, categories=cast("tuple[str, ...]", values), rules=bool(extra_rules))
    kind = _KINDS.get(base)
    if kind is None:
        hint = ": use datetime, and Zone for naive values" if "Datetime" in getattr(base, "__name__", "") else ""
        msg = f"{where}: {base!r} is not a column type; use str, int, float, bool, Decimal, date, datetime or a Literal of strings{hint}"
        raise RowError(msg)
    for marker_type in _MARKERS:
        if sum(1 for item in metadata if isinstance(item, marker_type)) > 1:
            msg = f"{where}: at most one {marker_type.__name__} marker is allowed per field"
            raise RowError(msg)
    arrow_type, max_length, zone, explicit_max_length = _ARROW.get(kind), None, None, False
    for item in metadata:
        match item:
            case MaxLength(chars=chars) if kind == "str" and type(chars) is int and chars >= 1:
                max_length, explicit_max_length = chars, True
            case Precision(precision=p, scale=s) if kind == "decimal" and type(p) is int and type(s) is int and 1 <= p <= MAX_PRECISION and 0 <= s <= p:
                arrow_type = pa.decimal128(p, s)
            case Zone(name=zone_name) if kind == "datetime":
                if not _zone_exists(zone_name):
                    msg = f"{where}: {zone_name!r} is not an IANA time zone, such as 'UTC' or 'America/New_York'"
                    raise RowError(msg)
                zone = zone_name
            case MaxLength() | Precision() | Zone():
                msg = f"{where}: {item!r} does not apply to a {kind} column, or is out of range"
                raise RowError(msg)
            case _:
                pass
    if arrow_type is None:
        msg = f"{where}: a Decimal column names its precision and scale, as Annotated[Decimal, Precision(18, 4)]"
        raise RowError(msg)
    if max_length is None and kind == "str":
        max_length = _inferred_max_length(extra_rules)
    display_format, display_agg = _display_markers(metadata, kind=kind, arrow_type=arrow_type, extra_rules=extra_rules, where=where)
    compiled = _compile_checks(kind, arrow_type, extra_rules)
    checks, rules = ((), True) if compiled is None else (compiled, False)
    return Column(
        name, kind, nullable, arrow_type, required, max_length=max_length, zone=zone, checks=checks, rules=rules, format=display_format, agg=display_agg, _explicit_max_length=explicit_max_length
    )


def _display_markers(metadata: Sequence[object], *, kind: Kind, arrow_type: pa.DataType, extra_rules: Sequence[object], where: str) -> tuple[Format | None, Agg | None]:
    formats = [item for item in metadata if isinstance(item, Format)]
    aggs = [item for item in metadata if isinstance(item, Agg)]
    if len(formats) > 1:
        msg = f"{where}: at most one Format marker is allowed per field"
        raise RowError(msg)
    if len(aggs) > 1:
        msg = f"{where}: at most one Agg marker is allowed per field"
        raise RowError(msg)
    fmt = formats[0] if formats else None
    agg = aggs[0] if aggs else None
    if (fmt is not None or agg is not None) and kind not in _NUMERIC_KINDS:
        marker = fmt if fmt is not None else agg
        msg = f"{where}: {marker!r} applies only to numeric columns (int, float or Decimal), not {kind}"
        raise RowError(msg)
    if fmt is not None:
        if fmt.kind in {"pct", "bps"} and kind == "int":
            msg = f"{where}: Format(kind={fmt.kind!r}) does not apply to an int column; rates and spreads are fractions"
            raise RowError(msg)
        if kind == "decimal" and fmt.decimals is not None and fmt.decimals > cast("pa.Decimal128Type", arrow_type).scale:
            scale = cast("pa.Decimal128Type", arrow_type).scale
            msg = f"{where}: Format decimals={fmt.decimals} exceeds Decimal scale {scale}"
            raise RowError(msg)
        if fmt.kind in {"pct", "bps"} and not _has_lower_and_upper_bounds(extra_rules):
            msg = f"{where}: Format(kind={fmt.kind!r}) requires both a lower and an upper bound (such as Field(ge=-0.5, le=0.5)) so unit mistakes fail on load"
            raise RowError(msg)
    return fmt, agg


def _has_lower_and_upper_bounds(rules: Sequence[object]) -> bool:
    has_lower = has_upper = False
    for item in rules:
        if type(item).__module__ != "annotated_types":
            continue
        name = type(item).__name__
        if name in {"Gt", "Ge"}:
            has_lower = True
        elif name in {"Lt", "Le"}:
            has_upper = True
    return has_lower and has_upper


def _rule_metadata(metadata: Sequence[object]) -> list[object]:
    """Every non-marker metadata item on a field, unpacking nested `FieldInfo` from `Annotated[..., Field(...)] | None`."""
    found: list[object] = []
    for item in metadata:
        if isinstance(item, _MARKERS + _DISPLAY_MARKERS):
            continue
        if isinstance(item, FieldInfo):
            found.extend(_rule_metadata(item.metadata))
        else:
            found.append(item)
    return found


def _compile_checks(kind: Kind, arrow_type: pa.DataType, items: Sequence[object]) -> tuple[_Check, ...] | None:
    """Compile declarative pydantic constraints to Arrow checks; returns None when any item needs pydantic."""
    if not items:
        return ()
    compiled: list[_Check] = []
    for item in items:
        added = _compile_item(kind, arrow_type, item)
        if added is None:
            return None
        compiled.extend(added)
    return tuple(compiled)


def _compile_item(kind: Kind, arrow_type: pa.DataType, item: object) -> tuple[_Check, ...] | None:  # noqa: PLR0911 -- one return per metadata shape
    if isinstance(item, StringConstraints):
        return _compile_string_constraints(kind, item)
    module, type_name = type(item).__module__, type(item).__name__
    if module == "annotated_types":
        if (found := _BOUND_OPS.get(type_name)) is not None:
            op, attr = found
            limit = getattr(item, attr)
            scalar = _bound_scalar(limit, kind, arrow_type)
            return (_Bound(op, limit, scalar),) if scalar is not None else None
        if type_name == "MinLen" and kind == "str" and type(minimum := getattr(item, "min_length", None)) is int:
            return (_Length(minimum=minimum),)
        if type_name == "MaxLen" and kind == "str" and type(maximum := getattr(item, "max_length", None)) is int:
            return (_Length(maximum=maximum),)
        return None
    if module.startswith("pydantic.") and type_name == "_PydanticGeneralMetadata" and kind == "str":
        attrs = vars(item)
        if attrs.keys() == {"pattern"}:
            compiled = _compile_pattern(attrs["pattern"])
            return (compiled,) if compiled is not None else None
    return None


def _compile_string_constraints(kind: Kind, item: StringConstraints) -> tuple[_Check, ...] | None:
    if kind != "str" or any((item.strip_whitespace, item.to_upper, item.to_lower, item.strict, item.ascii_only)):
        return None
    checks: list[_Check] = []
    if item.min_length is not None or item.max_length is not None:
        checks.append(_Length(item.min_length, item.max_length))
    if item.pattern is not None:
        compiled = _compile_pattern(item.pattern)
        if compiled is None:
            return None
        checks.append(compiled)
    return tuple(checks)


def _compile_pattern(pattern: object) -> _Pattern | None:
    if isinstance(pattern, re.Pattern):
        if pattern.flags & ~re.UNICODE or not isinstance(pattern.pattern, str):
            return None
        text = pattern.pattern
    elif isinstance(pattern, str):
        text = pattern
    else:
        return None
    if _UNICODE_SHORTHAND.search(text):
        return None  # RE2 treats \w/\d/\s as ASCII-only; fall back to pydantic for Python Unicode semantics
    try:
        _arrow.matches(pa.array([""], pa.string()), text)
    except pa.ArrowInvalid:
        return None  # syntax RE2 refuses (e.g. lookarounds): fall back to pydantic
    return _Pattern(text)


def _bound_scalar(limit: object, kind: Kind, arrow_type: pa.DataType) -> pa.Scalar | None:
    match kind:
        case "int" if type(limit) is int and _MIN_INT64 <= limit <= _MAX_INT64:
            return pa.scalar(limit, pa.int64())
        case "float" if (type(limit) is int and abs(limit) <= SAFE_INT) or (type(limit) is float and math.isfinite(limit)):
            return pa.scalar(float(limit), pa.float64())
        case "decimal" if type(limit) is int or (isinstance(limit, Decimal) and limit.is_finite()):
            return _decimal_scalar(limit if isinstance(limit, Decimal) else Decimal(limit), cast("pa.Decimal128Type", arrow_type))
        case "date" if type(limit) is date:
            return pa.scalar(limit, pa.date32())
        case "datetime" if isinstance(limit, datetime) and limit.tzinfo is not None:
            return pa.scalar(limit.astimezone(UTC), pa.timestamp("us", tz="UTC"))
        case _:
            return None


def _decimal_scalar(value: Decimal, column_type: pa.Decimal128Type) -> pa.Scalar | None:
    normalized = value.normalize(Context(prec=max(MAX_PRECISION, len(value.as_tuple().digits))))
    _, digits, exponent = normalized.as_tuple()
    if not isinstance(exponent, int):  # pragma: no cover -- caller checked is_finite()
        return None
    scale = max(0, -exponent)
    int_digits = max(0, len(digits) + exponent)
    precision = max(1, int_digits + scale)
    common_scale = max(column_type.scale, scale)
    common_precision = max(column_type.precision - column_type.scale, int_digits) + common_scale
    if precision > MAX_PRECISION or common_precision > MAX_PRECISION:
        return None
    return pa.scalar(normalized, pa.decimal128(precision, scale))


@functools.cache
def arrow_schema(row: type[Row]) -> pa.Schema:
    """The row's canonical schema: exact types, nullability from `| None`, and display/description metadata."""
    fields = []
    for column in columns(row):
        info = row.model_fields[column.name]
        meta: dict[str, str] = {}
        if info.description is not None:
            meta["description"] = info.description
        if info.title is not None:
            meta["basis.title"] = info.title
        if column.format is not None:
            meta["basis.format"] = json.dumps(column.format.to_wire(), sort_keys=True, separators=(",", ":"))
        if column.agg is not None:
            meta["basis.agg"] = json.dumps(column.agg.to_wire(), sort_keys=True, separators=(",", ":"))
        fields.append(pa.field(column.name, column.arrow_type, nullable=column.nullable, metadata=meta or None))
    return pa.schema(fields)


def schema_key(schema: pa.Schema) -> tuple[str, ...] | None:
    """The ordered key saved by schema_with_key, or None if the file has no key metadata."""
    raw = (schema.metadata or {}).get(b"fi.key")
    if raw is None:
        return None
    parsed: object = json.loads(raw)
    if isinstance(parsed, list) and all(isinstance(col, str) for col in parsed):
        return tuple(str(col) for col in parsed)
    msg = "fi.key metadata must be a list of column names"
    raise ValueError(msg)


def schema_with_key(schema: pa.Schema, key: Sequence[str]) -> pa.Schema:
    """`schema` with `fi.key` stamped in schema-level metadata when `key` is non-empty."""
    if not key:
        return schema
    existing = dict(schema.metadata or {})
    existing[b"fi.key"] = json.dumps(list(key), separators=(",", ":")).encode("utf-8")
    return schema.with_metadata(existing)


def _null_literal(length: int, categories: tuple[str, ...]) -> pa.Array:
    return pa.DictionaryArray.from_arrays(pa.nulls(length, pa.int32()), pa.array(categories, pa.string()), ordered=True)


def empty(row: type[Row]) -> pd.DataFrame:
    return frame(empty_table(row))


def empty_table(row: type[Row]) -> pa.Table:
    """No rows, in `arrow_schema(row)`, a `Literal` column's dictionary holding its values, so its frame's categories do."""
    arrays = [_null_literal(0, column.categories) if column.kind == "literal" else pa.array([], column.arrow_type) for column in columns(row)]
    return pa.Table.from_arrays(arrays, schema=arrow_schema(row))


def frame(table: pa.Table) -> pd.DataFrame:
    """The table as pandas, by the one mapping of this module's table: a function of the Arrow schema alone, so a
    Parquet file reads back to the same frame with no row in hand."""
    if not table.num_columns:
        return pd.DataFrame(index=pd.RangeIndex(table.num_rows))
    return pd.DataFrame({field.name: _series(table.column(field.name), field) for field in table.schema})


def _series(values: pa.ChunkedArray, field: pa.Field) -> pd.Series:  # noqa: PLR0911 -- one return per type family
    kind = field.type
    if pa.types.is_floating(kind):
        return pd.Series(_arrow.cast_to(values, pa.float64()).to_numpy(), dtype="float64")
    if pa.types.is_integer(kind):
        as_int = _arrow.cast_to(values, pa.int64())
        if field.nullable or values.null_count:
            return cast("pd.Series", as_int.to_pandas(types_mapper=_INT64_MAPPER))
        return pd.Series(as_int.to_numpy(), dtype="int64")
    if pa.types.is_boolean(kind):
        if field.nullable or values.null_count:
            return cast("pd.Series", values.to_pandas(types_mapper=_BOOL_MAPPER))
        return pd.Series(values.to_numpy(), dtype="bool")
    if pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_string_view(kind):
        return pd.Series(values.to_pandas(), dtype="str")
    if pa.types.is_date(kind):
        return pd.Series(_arrow.cast_to(values, pa.timestamp("ms")).to_pandas())
    if pa.types.is_timestamp(kind) and kind.tz is not None:
        return pd.Series(_arrow.cast_to(values, pa.timestamp(kind.unit, tz="UTC")).to_pandas())
    if pa.types.is_dictionary(kind) and (pa.types.is_string(kind.value_type) or pa.types.is_large_string(kind.value_type)):
        return pd.Series(values.to_pandas())
    return pd.Series(pd.arrays.ArrowExtensionArray(values))


def to_models[R: Row](row: type[R], data: pa.Table | pd.DataFrame) -> list[R]:
    """A table or frame's rows as models, for a few rows you want typed attributes on."""
    table, _ = conform(data, row, name=row.__name__, extra="ignore")
    return [row.model_construct(**record) for record in table.to_pylist()]


def decimal(series: pd.Series, scale: int) -> pd.Series:
    """`series` as decimals of `scale` places, rounded half to even from each float's shortest repr (`0.1` is
    `0.10`, `2.675` is `2.68`): the explicit float to `Decimal` conversion that `conform` will not make for you."""
    if isinstance(scale, bool) or not isinstance(scale, int) or not 0 <= scale <= MAX_PRECISION:
        msg = f"scale must be an int from 0 to {MAX_PRECISION}, got {scale!r}"
        raise ValueError(msg)
    quantum = Decimal(1).scaleb(-scale)
    ctx = Context(prec=MAX_PRECISION, rounding=ROUND_HALF_EVEN)

    def exact(value: object) -> Decimal | None:
        if isinstance(value, bool | np.bool_):
            msg = f"{value!r} is a bool, not a finite number"
            raise TypeError(msg)
        if value is None or pd.isna(cast("float", value)):
            return None
        number = value if isinstance(value, Decimal) else Decimal(repr(float(cast("float", value)))) if isinstance(value, float) else Decimal(cast("int", value))
        if not number.is_finite():
            msg = f"{value!r} is not a finite number"
            raise ValueError(msg)
        return number.quantize(quantum, rounding=ROUND_HALF_EVEN, context=ctx)

    values = pa.array([exact(value) for value in series.tolist()], type=pa.decimal128(MAX_PRECISION, scale))
    return pd.Series(pd.arrays.ArrowExtensionArray(values), index=series.index, name=series.name)


class _Refused(Exception):  # noqa: N818 -- internal: a column whose type family cannot become its row's
    pass


class _MaskedInvalid(Exception):  # noqa: N818 -- internal: vectorized mask of invalid rows, avoiding bisection
    def __init__(self, mask: _arrow.Values, format_error: Callable[[object], str]) -> None:
        super().__init__()
        self.mask = mask
        self.format_error = format_error


def conform(  # noqa: PLR0912 -- the pipeline's steps, in order
    data: pa.Table | pd.DataFrame,
    row: type[Row],
    *,
    name: str,
    key: Sequence[str] = (),
    on_invalid: OnInvalid = "fail",
    extra: Extra = "forbid",
    missing: Missing = "fail",
    naive: Naive = "reject",
    stored: bool = False,
) -> tuple[pa.Table, pd.DataFrame]:
    """`data` as a table in `arrow_schema(row)`, and the rows it dropped, as text with their `reason`.

    The shape fails at once, whatever `on_invalid` says, with `SchemaError` naming every problem: a missing column
    (under `missing="default"`, a field with a default is filled with it instead: a snapshot or result written before
    the row gained the field), a column the row does not declare (under `extra="forbid"`), or a type that cannot
    convert. A row fails for a value that will not convert without loss, a null where the field may not be one, a
    string over its `MaxLength`, a rule, a null in `key`, or a key another row shares. Under `fail`, any failing row
    raises `InvalidData`, listing the first rows and carrying all of them; under `drop`, they are left out. Messages
    name `name`, the column, and the row by its key."""
    if on_invalid not in ("fail", "drop"):
        msg = f"{name}: on_invalid must be 'fail' or 'drop', got {on_invalid!r}"
        raise ValueError(msg)
    declared = columns(row)
    declared_names = frozenset(column.name for column in declared)
    if unknown_key := [column for column in key if column not in declared_names]:
        msg = f"{name}: key names {unknown_key}, which are not fields of {row.__name__}"
        raise SchemaError(msg, reasons=(msg,))
    empty_input = (not data.num_columns and not data.num_rows) if isinstance(data, pa.Table) else (not len(data.columns) and not len(data))
    if empty_input:  # an empty JSON response carries no column names
        return empty_table(row), _failed(pa.table({}), [], {})
    rows = data.num_rows if isinstance(data, pa.Table) else len(data)
    source, problems = _as_table(data, keep=declared_names if extra == "ignore" else None)
    if extra == "forbid" and (unknown := [column for column in source.column_names if column not in declared_names]):
        problems.append(f"columns {row.__name__} does not declare: {', '.join(unknown)}")
    failures: dict[int, list[str]] = {}
    failed_cells: set[tuple[int, str]] = set()
    converted: dict[str, pa.Array] = {}
    for column in declared:
        if column.name in source.column_names:
            values = source.column(column.name).combine_chunks()
        elif missing == "default" and not column.required:
            default = row.model_fields[column.name].get_default(call_default_factory=True)
            values = pa.array([default] * rows) if default is not None else pa.nulls(rows)
        else:
            problems.append(f"{column.name}: missing, and {row.__name__} has no default for it")
            continue
        try:
            converted[column.name] = _converted(values, column, naive, lambda i, why, c=column.name: _fail(failures, failed_cells, i, c, why))
        except _Refused as refused:
            problems.append(f"{column.name}: {refused}")
    if problems:
        msg = f"{name} does not match {row.__name__}:\n" + "\n".join(f"  - {problem}" for problem in problems)
        raise SchemaError(msg, reasons=tuple(problems))
    _check_limits(declared, converted, key, lambda i, c, why: _fail(failures, failed_cells, i, c, why))
    for column in declared:
        if column.rules:
            converted[column.name] = _apply_rules(
                row,
                column,
                converted[column.name],
                lambda i, why, c=column.name: _fail(failures, failed_cells, i, c, why),
                in_key=column.name in key,
                stored=stored and column.name in source.column_names,
            )
    if key:
        _check_key(converted, key, failures)
    table = pa.Table.from_arrays([converted[column.name] for column in declared], schema=arrow_schema(row))
    if not failures:
        return table, _failed(source, [], {})
    which = _describer(source, key)
    reasons = {i: [f"{name}{'.' + c if c else ''} at {which(i)}: {why}" for c, why in found] for i, found in ((i, _split(failures[i])) for i in sorted(failures))}
    dropped = _failed(source, sorted(reasons), reasons)
    if on_invalid == "fail":
        shown = ["; ".join(reasons[i]) for i in sorted(reasons)[:FAILURES_SHOWN]]
        more = f"\nand {len(reasons) - len(shown)} more rows: InvalidData.failures holds them all" if len(reasons) > len(shown) else ""
        msg = f"{name}: {len(reasons)} of {rows} rows fail validation\n" + "\n".join(shown) + more
        raise InvalidData(msg, failures=dropped, reasons=tuple(reason for i in sorted(reasons) for reason in reasons[i]))
    keep = np.ones(rows, dtype=bool)
    keep[sorted(failures)] = False
    return table.filter(pa.array(keep)), dropped


def convert_column(row: type[Row], column: str, values: pa.Array | pa.ChunkedArray, *, name: str, check_rules: bool = False) -> pa.Array:
    """One column's values as its field's type, as keys to match on: a patch's `"5"` matches a frame's `5`. When
    `check_rules=True`, also enforces nullability, `MaxLength`, compiled constraints and pydantic rules. A value that
    does not convert raises `InvalidData`; a type that never does, `SchemaError`; an unknown column, `LookupError`."""
    found = next((item for item in columns(row) if item.name == column), None)
    if found is None:
        msg = f"{name}: {row.__name__} has no column {column!r}; its columns are {[item.name for item in columns(row)]}"
        raise LookupError(msg)
    failures: dict[int, list[str]] = {}
    failed_cells: set[tuple[int, str]] = set()
    flat = values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values
    try:
        converted = _converted(flat, found, "in_zone", lambda i, why: _fail(failures, failed_cells, i, column, why))
    except _Refused as refused:
        msg = f"{name}.{column}: {refused}"
        raise SchemaError(msg, reasons=(str(refused),)) from None
    if check_rules:
        _check_limits((found,), {column: converted}, (), lambda i, c, why: _fail(failures, failed_cells, i, c, why))
        if found.rules:
            converted = _apply_rules(row, found, converted, lambda i, why: _fail(failures, failed_cells, i, column, why))
    if failures:
        bad = [f"row {i}: {why}" for i in sorted(failures) for _, why in _split(failures[i])]
        msg = f"{name}.{column}: " + "; ".join(bad[:FAILURES_SHOWN])
        raise InvalidData(msg, reasons=tuple(bad))
    return converted


def table_from_conformed(data: pd.DataFrame, row: type[Row], *, name: str) -> pa.Table:
    """Convert an already-conformed DataFrame (e.g. from cache or `loaded`) back to `arrow_schema(row)` via Arrow casts
    without re-running `AfterValidator` rules."""
    declared = columns(row)
    declared_names = frozenset(column.name for column in declared)
    if not len(data) and not len(data.columns):
        return empty_table(row)
    source, problems = _as_table(data, keep=declared_names)
    converted: dict[str, pa.Array] = {}
    failures: dict[int, list[str]] = {}
    failed_cells: set[tuple[int, str]] = set()
    for column in declared:
        if column.name not in source.column_names:
            problems.append(f"{column.name}: missing, and {row.__name__} has no default for it")
            continue
        try:
            converted[column.name] = _converted(source.column(column.name).combine_chunks(), column, "in_zone", lambda i, why, c=column.name: _fail(failures, failed_cells, i, c, why))
        except _Refused as refused:
            problems.append(f"{column.name}: {refused}")
    if problems:
        msg = f"{name} does not match {row.__name__}:\n" + "\n".join(f"  - {problem}" for problem in problems)
        raise SchemaError(msg, reasons=tuple(problems))
    if failures:
        reasons = tuple(f"{name}.{c} at row {i}: {why}" for i in sorted(failures) for c, why in _split(failures[i]))
        msg = f"{name}: {len(failures)} rows fail conversion\n" + "\n".join(reasons[:FAILURES_SHOWN])
        raise InvalidData(msg, reasons=reasons)
    return pa.Table.from_arrays([converted[column.name] for column in declared], schema=arrow_schema(row))


def table_from_records(records: Sequence[Mapping[str, object]], row: type[Row]) -> pa.Table:
    """Build a canonical `arrow_schema(row)` table from already-validated Python record mappings without re-running rules."""
    if not records:
        return empty_table(row)
    arrays: list[pa.Array] = []
    for column in columns(row):
        vals = [record.get(column.name) for record in records]
        if column.kind == "literal":
            if all(v is None for v in vals):
                arrays.append(_null_literal(len(vals), column.categories))
            else:
                arrays.append(_convert(pa.array(vals, pa.string()), column, "reject"))
        else:
            arrays.append(pa.array(vals, type=column.arrow_type))
    return pa.Table.from_arrays(arrays, schema=arrow_schema(row))


_SEP = "\x1f"


def _fail(failures: dict[int, list[str]], cells: set[tuple[int, str]], i: int, column: str, why: str) -> None:
    if (i, column) in cells:
        return  # one reason per cell: a value that did not convert is not also null
    cells.add((i, column))
    failures.setdefault(i, []).append(f"{column}{_SEP}{why}")


def _split(found: list[str]) -> list[tuple[str, str]]:
    return [cast("tuple[str, str]", tuple(item.split(_SEP, 1))) for item in found]


def _as_table(data: pa.Table | pd.DataFrame, *, keep: frozenset[str] | None = None) -> tuple[pa.Table, list[str]]:
    """Everything becomes Arrow first: a frame column by column, so one that will not names itself. When `keep` is
    given (extra columns ignored), undeclared columns are skipped without converting them."""
    if isinstance(data, pa.Table):
        names = [column for column in data.column_names if keep is None or column in keep]
        if repeated := sorted({column for column in names if names.count(column) > 1}):
            return pa.table({}), [f"columns repeated: {', '.join(repeated)}"]
        if keep is not None:
            indices = [i for i, column in enumerate(data.column_names) if column in keep]
            return data.select(indices), []
        return data, []
    selected = [(column, str(column)) for column in data.columns if keep is None or str(column) in keep]
    names = [label for _, label in selected]
    if repeated := sorted({column for column in names if names.count(column) > 1}):
        return pa.table({}), [f"columns repeated: {', '.join(repeated)}"]
    arrays, problems = {}, []
    for column, label in selected:
        try:
            arrays[label] = pa.array(data[column], from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            problems.append(f"{label}: {_first_line(error)}")
    return pa.table(arrays), problems


def _literal_dictionary(values: pa.Array, column: Column) -> pa.Array | None:
    """When a dictionary column already carries a `Literal`'s exact categories in order, keep its indices without
    decoding strings and re-indexing."""
    if not isinstance(values, pa.DictionaryArray) or not _is_text(values.type.value_type):
        return None
    expected = pa.array(column.categories, pa.string())
    if not _cast(values.dictionary, pa.string()).equals(expected):
        return None
    if values.type == column.arrow_type:
        return values
    return pa.DictionaryArray.from_arrays(_cast(values.indices, pa.int32()), expected, ordered=True)


def _converted(values: pa.Array, column: Column, naive: Naive, fail: Callable[[int, str], None]) -> pa.Array:
    """One column as its type. A value that will not convert fails its row; the rest convert."""
    if column.kind == "literal" and (ready := _literal_dictionary(values, column)) is not None:
        return ready
    if pa.types.is_dictionary(values.type):
        values = values.dictionary_decode()

    def convert(part: pa.Array) -> pa.Array:
        try:
            return _convert(part, column, naive)
        except pa.ArrowNotImplementedError as error:
            msg = f"a {part.type} column cannot become {column.kind}: {_first_line(error)}"
            raise _Refused(msg) from None

    masked_out = np.zeros(len(values), dtype=bool)
    current = values
    while True:
        try:
            return convert(current)
        except _MaskedInvalid as masked:
            indices = np.flatnonzero(_mask(masked.mask))
            bad = [(int(i), masked.format_error(values[int(i)].as_py())) for i in indices if not masked_out[int(i)]]
            if not bad:
                msg = "column failed conversion"
                raise _Refused(msg) from None
        except pa.ArrowInvalid as error:
            if not len(current):
                bad = []
            elif len(current) == 1:
                bad = [(0, _first_line(error))] if not masked_out[0] else []
            else:
                mid = len(current) // 2
                bad = [item for item in _failing(current.slice(0, mid), convert, 0) + _failing(current.slice(mid), convert, mid) if not masked_out[item[0]]]
            if not bad:
                raise _Refused(_first_line(error)) from None
        for idx, why in bad:
            fail(idx, why)
            masked_out[idx] = True
        current = _arrow_if_else(pa.array(masked_out), pa.nulls(len(values), values.type), values)


def _arrow_if_else(mask: pa.Array, left: pa.Array, right: pa.Array) -> pa.Array:
    return cast("pa.Array", _arrow.if_else(mask, left, right))


def _failing(values: pa.Array, convert: Callable[[pa.Array], pa.Array], lo: int = 0) -> list[tuple[int, str]]:
    """The values `convert` refuses, with why, found by mask extraction or by bisecting it: the happy path pays nothing."""
    if not len(values):
        return []
    try:
        convert(values)
    except _MaskedInvalid as masked:
        return [(lo + int(i), masked.format_error(values[int(i)].as_py())) for i in np.flatnonzero(_mask(masked.mask))]
    except pa.ArrowInvalid as error:
        if len(values) == 1:
            return [(lo, _first_line(error))]
        mid = len(values) // 2
        return _failing(values.slice(0, mid), convert, lo) + _failing(values.slice(mid), convert, lo + mid)
    return []


def _is_text(kind: pa.DataType) -> bool:
    return bool(pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_string_view(kind))


def _convert(values: pa.Array, column: Column, naive: Naive) -> pa.Array:  # noqa: C901, PLR0911, PLR0912 -- the conversion matrix, one branch per (source family, target kind)
    """The matrix: raises `_MaskedInvalid` or `pa.ArrowInvalid` for a value that will not convert without loss,
    `_Refused` for a type family that never does."""
    kind, target = values.type, column.arrow_type
    if pa.types.is_null(kind):
        return _null_literal(len(values), column.categories) if column.kind == "literal" else pa.nulls(len(values), target)
    text, integer, floating, decimal_ = _is_text(kind), pa.types.is_integer(kind), pa.types.is_floating(kind), pa.types.is_decimal(kind)
    match column.kind:
        case "str" if text:
            return _cast(values, target)
        case "int" if integer or decimal_ or text:
            return _cast(values, target)
        case "int" if floating:
            _check_whole(values)
            return _cast(values, target, safe=False)
        case "float" if floating or integer or decimal_ or text:
            converted = _cast(values, target)
            bad = _arrow.invert(_arrow.fill_null(_arrow.is_finite(converted), value=True))
            if _arrow.any_true(bad):
                raise _MaskedInvalid(bad, lambda v: f"{v!r} is not a finite number")
            return converted
        case "decimal" if decimal_ or text:
            return _cast(values, target)
        case "decimal" if integer:
            return _cast(_cast(values, pa.decimal128(MAX_PRECISION, 0)), target)
        case "decimal" if floating:
            msg = f"a float column does not convert to {target} exactly: round it explicitly, as fi_core.data.decimal(series, {target.scale})"
            raise _Refused(msg)
        case "bool" if pa.types.is_boolean(kind) or text:
            return _cast(values, target)
        case "bool" if integer:
            if _arrow.any_true(bad := _arrow.and_(_arrow.is_valid(values), _arrow.invert(_arrow.is_in(values, pa.array([0, 1], kind))))):
                raise _MaskedInvalid(bad, lambda v: f"{v!r} is not a boolean: only 0 and 1 are")
            return _cast(values, target)
        case "bool" if decimal_ and kind.scale == 0:
            # Oracle NUMBER(1) arrives from oracledb Arrow fetches as decimal128(1, 0).
            if _arrow.any_true(bad := _arrow.and_(_arrow.is_valid(values), _arrow.invert(_arrow.is_in(values, pa.array([Decimal(0), Decimal(1)], kind))))):
                raise _MaskedInvalid(bad, lambda v: f"{v!r} is not a boolean: only 0 and 1 are")
            return _cast(_cast(values, pa.int64()), target)
        case "date" if pa.types.is_date(kind) or text:
            return _cast(values, target)
        case "date" if pa.types.is_timestamp(kind) and kind.tz is None:
            dates = _cast(values, target, safe=False)
            if _arrow.any_true(bad := _arrow.fill_null(_arrow.not_equal(_cast(dates, kind), values), value=False)):
                raise _MaskedInvalid(bad, lambda v: f"{v} has a time of day, so it is not a date")
            return dates
        case "datetime" if pa.types.is_timestamp(kind) and kind.tz is not None:
            return _microseconds(values, target)
        case "datetime" if pa.types.is_timestamp(kind):
            if naive == "reject" or column.zone is None:
                raise _Refused(_naive_refusal(column, naive))
            return _localized(values, column.zone)
        case "datetime" if text:
            return _parsed_datetimes(values, column, naive)
        case "literal" if text:
            index = _arrow.index_in(values, pa.array(column.categories, pa.string()))
            if _arrow.any_true(bad := _arrow.and_(_arrow.is_valid(values), _arrow.is_null(index))):
                categories = list(column.categories)
                raise _MaskedInvalid(bad, lambda v: f"{v!r} is not one of {categories}")
            return pa.DictionaryArray.from_arrays(_cast(index, pa.int32()), pa.array(column.categories, pa.string()), ordered=True)
        case _:
            pass
    msg = f"a {kind} column cannot become {column.kind}" + (f" ({list(column.categories)})" if column.kind == "literal" else "")
    raise _Refused(msg)


def _cast(values: pa.Array, target: pa.DataType, *, safe: bool = True) -> pa.Array:
    return cast("pa.Array", _arrow.cast_to(values, target, safe=safe))


def _check_whole(values: pa.Array) -> None:
    """A float becomes an int only if it is whole and within `SAFE_INT`: past it, a float has already lost digits."""
    as_float = _cast(values, pa.float64())
    finite = _arrow.fill_null(_arrow.is_finite(as_float), value=True)
    whole = _arrow.and_(finite, _arrow.equal(_arrow.floor(as_float), as_float))
    small = _arrow.invert(_arrow.greater(_arrow.abs_of(as_float), float(SAFE_INT)))
    bad = _arrow.fill_null(_arrow.invert(_arrow.and_(whole, small)), value=False)
    if _arrow.any_true(bad):
        raise _MaskedInvalid(bad, lambda v: f"{v!r} is not a whole number within ±2**53, so it is not an int without loss")


def _microseconds(values: pa.Array, target: pa.DataType) -> pa.Array:
    try:
        return _cast(values, target)
    except pa.ArrowInvalid as error:
        msg = f"{_first_line(error)}: a datetime keeps microseconds, and a value finer than that (as datetime2(7)'s seventh digit) does not fit"
        raise pa.ArrowInvalid(msg) from None


def _localized(values: pa.Array, zone: str) -> pa.Array:
    """Naive wall times in `zone` as UTC instants; an ambiguous or nonexistent wall time (DST) raises."""
    wall = _microseconds(values, pa.timestamp("us"))
    return _cast(_arrow.assume_timezone(wall, zone), pa.timestamp("us", tz="UTC"))


def _naive_refusal(column: Column, naive: Naive) -> str:
    if column.zone is None:
        return f"naive datetimes, and {column.name} names no Zone: give the values a zone, or annotate the field Annotated[datetime, Zone(...)]"
    return f"naive datetimes where aware ones are expected: give them a zone, as .dt.tz_localize({column.zone!r}), or convert them to UTC" if naive == "reject" else ""


def _parsed_datetimes(values: pa.Array, column: Column, naive: Naive) -> pa.Array:
    """ISO 8601 text: with an offset, an instant; without one, a wall time in the column's zone, where that is allowed."""
    aware = _arrow.fill_null(_arrow.matches(values, _OFFSET), value=True)
    if not _arrow.any_true(missing_offset := _arrow.invert(aware)):
        return _cast(values, column.arrow_type)
    if naive == "reject" or column.zone is None:
        suffix = _naive_refusal(column, naive)
        raise _MaskedInvalid(missing_offset, lambda v: f"{v!r} has no offset: {suffix}")
    nulls = pa.nulls(len(values), values.type)
    instants = _cast(_arrow_if_else(cast("pa.Array", aware), values, nulls), column.arrow_type)
    walls = _localized(_cast(_arrow_if_else(cast("pa.Array", aware), nulls, values), pa.timestamp("us")), column.zone)
    return _arrow_if_else(cast("pa.Array", aware), instants, walls)


_BOUND_FAIL: dict[_BoundOp, tuple[Callable[[_arrow.Values, object], _arrow.Values], str]] = {
    "gt": (_arrow.less_equal, "greater than"),
    "ge": (_arrow.less, "greater than or equal to"),
    "lt": (_arrow.greater_equal, "less than"),
    "le": (_arrow.greater, "less than or equal to"),
}


def _check_limits(declared: Sequence[Column], converted: dict[str, pa.Array], key: Sequence[str], fail: Callable[[int, str, str], None]) -> None:
    for column in declared:
        values = converted[column.name]
        if (not column.nullable or column.name in key) and values.null_count:
            why = "is null, and the key may have no null" if column.name in key else "is null, and the field may not be"
            for i in np.flatnonzero(_mask(_arrow.is_null(values))):
                fail(int(i), column.name, why)
        if not len(values):
            continue
        check_explicit_max = column._explicit_max_length and column.max_length is not None  # noqa: SLF001 -- internal column metadata
        lengths = _arrow.utf8_length(values) if check_explicit_max or any(isinstance(check, _Length) for check in column.checks) else None
        if column._explicit_max_length and column.max_length is not None and lengths is not None:  # noqa: SLF001 -- internal column metadata
            bad = _arrow.fill_null(_arrow.greater(lengths, column.max_length), value=False)
            if _arrow.any_true(bad):
                for i in np.flatnonzero(_mask(bad)):
                    fail(int(i), column.name, f"{values[int(i)].as_py()!r} is {lengths[int(i)].as_py()} characters, more than its MaxLength({column.max_length})")
        for check in column.checks:
            _run_check(column.name, values, lengths, check, fail)


def _report_bad(bad: _arrow.Values, name: str, values: pa.Array, message: Callable[[object], str], fail: Callable[[int, str, str], None]) -> None:
    if _arrow.any_true(bad):
        for i in np.flatnonzero(_mask(bad)):
            fail(int(i), name, message(values[int(i)].as_py()))


def _run_check(name: str, values: pa.Array, lengths: _arrow.Values | None, check: _Check, fail: Callable[[int, str, str], None]) -> None:
    match check:
        case _Bound(op=op, limit=limit, scalar=scalar):
            compare, phrase = _BOUND_FAIL[op]
            label = _format_limit(limit)
            _report_bad(_arrow.fill_null(compare(values, scalar), value=False), name, values, lambda got: f"Input should be {phrase} {label} (got {got!r})", fail)
        case _Length(minimum=minimum, maximum=maximum):
            if lengths is not None:
                if minimum is not None:
                    unit = "character" if minimum == 1 else "characters"
                    _report_bad(_arrow.fill_null(_arrow.less(lengths, minimum), value=False), name, values, lambda got: f"String should have at least {minimum} {unit} (got {got!r})", fail)
                if maximum is not None:
                    unit = "character" if maximum == 1 else "characters"
                    _report_bad(_arrow.fill_null(_arrow.greater(lengths, maximum), value=False), name, values, lambda got: f"String should have at most {maximum} {unit} (got {got!r})", fail)
        case _Pattern(pattern=pattern):
            _report_bad(_arrow.fill_null(_arrow.invert(_arrow.matches(values, pattern)), value=False), name, values, lambda got: f"String should match pattern {pattern!r} (got {got!r})", fail)
        case _:  # pragma: no cover -- exhaustive over `_Check`
            assert_never(check)


def _format_limit(limit: object) -> str:
    if isinstance(limit, datetime):
        return limit.isoformat().replace("+00:00", "Z")
    return str(limit)


def _mask(values: _arrow.Values) -> np.ndarray:
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=bool)


@functools.cache
def _adapter(row: type[Row], name: str, *, stored: bool) -> TypeAdapter[list[object]]:
    info = row.model_fields[name]
    base, metadata, nullable = info.annotation, list(info.metadata), False
    if stored:
        # Saved values have already passed input converters, including those inside optional fields.
        base, nullable, inner = _unwrap(base, f"{row.__name__}.{name}")
        metadata = [rule for rule in (*inner, *metadata) if not isinstance(rule, AfterValidator | BeforeValidator | PlainValidator | WrapValidator)]
    annotation = Annotated[base, *metadata] if metadata else base  # ty: ignore[invalid-type-form] -- built from the row's field at runtime
    if nullable:
        annotation = cast("type", annotation) | None
    return TypeAdapter(list[annotation], config=ConfigDict(allow_inf_nan=False))  # ty: ignore[invalid-type-form] -- built from the row's field at runtime


def _check_post_rule_value(column: Column, value: object, *, in_key: bool = False) -> str | None:  # noqa: PLR0911 -- one check per kind
    if value is None:
        return "is null, and the key may have no null" if in_key else (None if column.nullable else "is null, and the field may not be")
    match column.kind:
        case "int" if isinstance(value, bool) or not isinstance(value, int | np.integer):
            return f"{value!r} is not an int"
        case "date" if not isinstance(value, date) or isinstance(value, datetime):
            return f"{value!r} is not a date"
        case "float" if isinstance(value, float | np.floating) and not math.isfinite(float(value)):
            return f"{value!r} is not a finite number"
        case "decimal" if isinstance(value, Decimal) and not value.is_finite():
            return f"{value!r} is not a finite number"
        case "datetime" if isinstance(value, datetime) and value.tzinfo is None:
            return f"{value!r} is a naive datetime: aware datetime required"
        case "str" if column.max_length is not None and isinstance(value, str) and len(value) > column.max_length:
            return _post_rule_length_error(column, value)
        case "literal" if not isinstance(value, str) or value not in column.categories:
            return f"{value!r} is not one of {list(column.categories)}"
        case _:
            return None


def _post_rule_length_error(column: Column, value: str) -> str:
    if column._explicit_max_length:  # noqa: SLF001 -- internal column metadata
        return f"{value!r} is {len(value)} characters, more than its MaxLength({column.max_length})"
    unit = "character" if column.max_length == 1 else "characters"
    return f"String should have at most {column.max_length} {unit} (got {value!r})"


def _apply_rules(row: type[Row], column: Column, values: pa.Array, fail: Callable[[int, str], None], *, in_key: bool = False, stored: bool = False) -> pa.Array:
    """The field's pydantic rules over the column: a value that breaks one fails its row, and the validated values are
    the column, so a validator that transforms keeps working. Re-checks post-validator invariants (`is_finite`, aware
    datetime, `MaxLength`, Arrow type compatibility) so an `AfterValidator` cannot violate the Arrow contract."""
    adapter = _adapter(row, column.name, stored=stored)
    python = values.to_pylist()
    try:
        validated: list[object] = list(adapter.validate_python(python))
    except ValidationError as error:
        bad: set[int] = set()
        for found in error.errors():
            i = int(found["loc"][0])
            bad.add(i)
            fail(i, f"{found['msg']} (got {found['input']!r})")
        good = [i for i in range(len(python)) if i not in bad]
        kept = iter(adapter.validate_python([python[i] for i in good]))
        validated = [next(kept) if i not in bad else None for i in range(len(python))]
    for i, value in enumerate(validated):
        if (problem := _check_post_rule_value(column, value, in_key=in_key)) is not None:
            fail(i, problem)
            validated[i] = None
    return _rebuild_arrow(column, validated, fail)


def _rebuild_arrow(column: Column, validated: list[object], fail: Callable[[int, str], None]) -> pa.Array:
    target = pa.string() if column.kind == "literal" else column.arrow_type
    try:
        rebuilt = pa.array(validated, type=target)
    except pa.ArrowInvalid, pa.ArrowTypeError, OverflowError:
        for i, value in enumerate(validated):
            if value is None:
                continue
            try:
                pa.array([value], type=target)
            except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError) as error:
                fail(i, f"{_first_line(error)} (got {value!r})")
                validated[i] = None
        rebuilt = pa.array(validated, type=target)
    if column.kind == "literal":
        if all(value is None for value in validated):
            return _null_literal(len(validated), column.categories)
        return _convert(rebuilt, column, "reject")
    return rebuilt


def _normalized_key(values: pa.Array) -> pa.Array:
    """Normalize IEEE `-0.0` to `+0.0` so Arrow unique and pandas groupby agree on float keys."""
    if not pa.types.is_floating(values.type):
        return values
    zeros = pa.array([0.0] * len(values), pa.float64())
    is_zero = cast("pa.Array", _arrow.fill_null(_arrow.equal(values, 0.0), value=False))
    return _arrow_if_else(is_zero, zeros, values)


def _check_key(converted: dict[str, pa.Array], key: Sequence[str], failures: dict[int, list[str]]) -> None:
    """Rows that pass all else and share their key with another such row: every one of them fails."""
    rows = len(converted[key[0]])
    if not rows:
        return
    normalized = {column: _normalized_key(converted[column]) for column in key}
    if len(key) == 1 and not failures and len(_arrow.unique(normalized[key[0]])) == rows:
        return
    passing = np.ones(rows, dtype=bool)
    if failures:
        passing[list(failures)] = False
    keys = frame(pa.table(normalized))
    if failures:
        keys = keys[passing]
    sizes = keys.assign(_rows=1).groupby(list(key), dropna=False, observed=True, sort=False)["_rows"].transform("size").to_numpy()
    if not len(dups := np.flatnonzero(sizes > 1)):
        return
    positions = np.flatnonzero(passing) if failures else None
    for pos in dups:
        i = int(positions[pos]) if positions is not None else int(pos)
        failures.setdefault(i, []).append(f"{_SEP}{int(sizes[pos])} rows share its key ({', '.join(key)})")


def _describer(source: pa.Table, key: Sequence[str]) -> Callable[[int], str]:
    present = [column for column in key if column in source.column_names]

    def which(i: int) -> str:
        return ", ".join(f"{column} {source.column(column)[i].as_py()!r}" for column in present) or f"row {i}"

    return which


def _failed(source: pa.Table, rows: Sequence[int], reasons: dict[int, list[str]]) -> pd.DataFrame:
    """The failing rows, each value as text, null as null, with their `reason`, a row's joined by `; `."""
    picked = source.take(pa.array(rows, pa.int64())) if source.num_columns else source
    existing = set(picked.column_names)
    text: dict[str, pd.Series] = {}
    for column in picked.column_names:
        target = column
        if target == "reason":
            target = "_reason"
            while target in existing or target in text:
                target = f"_{target}"
        text[target] = pd.Series([None if value is None else str(value) for value in picked.column(column).to_pylist()], dtype="str")
    text["reason"] = pd.Series(["; ".join(reasons[i]) for i in rows], dtype="str")
    return pd.DataFrame(text)


def _first_line(error: BaseException) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
