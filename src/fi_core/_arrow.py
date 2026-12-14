"""The one typed wrapper over `pyarrow.compute`, whose functions are registered at import time and so are untyped.
Every other module calls these, so neither `Any` nor a suppression leaks past this file."""

from typing import cast

import pyarrow as pa
import pyarrow.compute as pc

type Values = pa.Array | pa.ChunkedArray


def _call(name: str, *args: object, **kwargs: object) -> object:
    return getattr(pc, name)(*args, **kwargs)


def _values(name: str, *args: object, **kwargs: object) -> Values:
    return cast("Values", _call(name, *args, **kwargs))


def _scalar(name: str, *args: object, **kwargs: object) -> object:
    return cast("pa.Scalar", _call(name, *args, **kwargs)).as_py()


def cast_to(values: Values, target: pa.DataType, *, safe: bool = True) -> Values:
    return _values("cast", values, target, safe=safe)


def assume_timezone(values: Values, zone: str) -> Values:
    """Naive wall times in `zone` as instants; an ambiguous or nonexistent wall time raises `pa.ArrowInvalid`."""
    return _values("assume_timezone", values, zone, ambiguous="raise", nonexistent="raise")


def local_timestamp(values: Values) -> Values:
    """Aware instants as the naive wall times of their own zone."""
    return _values("local_timestamp", values)


def is_null(values: Values) -> Values:
    return _values("is_null", values)


def is_valid(values: Values) -> Values:
    return _values("is_valid", values)


def is_finite(values: Values) -> Values:
    return _values("is_finite", values)


def invert(mask: Values) -> Values:
    return _values("invert", mask)


def and_(left: Values, right: Values) -> Values:
    return _values("and_", left, right)


def fill_null(values: Values, value: object) -> Values:
    return _values("fill_null", values, value)


def equal(left: Values, right: object) -> Values:
    return _values("equal", left, right)


def not_equal(left: Values, right: object) -> Values:
    return _values("not_equal", left, right)


def greater(left: Values, right: object) -> Values:
    return _values("greater", left, right)


def greater_equal(left: Values, right: object) -> Values:
    return _values("greater_equal", left, right)


def less(left: Values, right: object) -> Values:
    return _values("less", left, right)


def less_equal(left: Values, right: object) -> Values:
    return _values("less_equal", left, right)


def abs_of(values: Values) -> Values:
    return _values("abs", values)


def floor(values: Values) -> Values:
    return _values("floor", values)


def floor_second(values: Values) -> Values:
    return _values("floor_temporal", values, unit="second")


def second(values: Values) -> Values:
    return _values("second", values)


def utf8_length(values: Values) -> Values:
    return _values("utf8_length", values)


def byte_length(values: Values) -> Values:
    return _values("binary_length", values)


def is_in(values: Values, value_set: pa.Array) -> Values:
    return _values("is_in", values, value_set=value_set)


def index_in(values: Values, value_set: pa.Array) -> Values:
    return _values("index_in", values, value_set=value_set)


def matches(values: Values, pattern: str) -> Values:
    return _values("match_substring_regex", values, pattern=pattern)


def if_else(mask: Values, left: Values | pa.Scalar, right: Values | pa.Scalar) -> Values:
    return _values("if_else", mask, left, right)


def replace_substring(values: Values, pattern: str, replacement: str) -> Values:
    """Every occurrence of the literal `pattern` replaced."""
    return _values("replace_substring", values, pattern=pattern, replacement=replacement)


def join_element_wise(*values: Values | pa.Scalar, separator: str) -> Values:
    """Each row's `large_string`s joined by `separator`; a null among them makes the row null."""
    return _values("binary_join_element_wise", *values, pa.scalar(separator, pa.large_string()))


def any_true(mask: Values) -> bool:
    return bool(_scalar("any", mask))


def max_of(values: Values) -> object:
    return _scalar("max", values)


def min_of(values: Values) -> object:
    return _scalar("min", values)


def unique(values: Values) -> pa.Array:
    return cast("pa.Array", _call("unique", values))
