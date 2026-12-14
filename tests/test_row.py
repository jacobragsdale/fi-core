"""`fi_core.data.row`: the dtype mapping, the conversion matrix, the limits, the rules, and the row declarations it
refuses."""

import io
import pickle
import re
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pandas.testing import assert_frame_equal
from pydantic import AfterValidator, Field, StringConstraints, field_validator

from fi_core.data import Id, MaxLength, Precision, Row, RowError, RunId, Zone, arrow_schema, columns, conform, convert_column, decimal, empty, frame, to_models
from fi_core.data._records import records_table
from fi_core.errors import InvalidData, SchemaError


def wall(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A naive wall time, as an Oracle DATE or a CSV without offsets gives one."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC).replace(tzinfo=None)


class Every(Row):
    f: float
    i: int
    oi: int | None
    b: bool
    ob: bool | None
    s: str
    d: date
    t: datetime
    grade: Literal["A", "B", "C"]
    amount: Annotated[Decimal, Precision(18, 4)]


class Price(Row):
    day: date
    security_id: Annotated[str, MaxLength(8)]
    price: Annotated[Decimal, Precision(18, 4)]
    note: str | None
    booked_at: Annotated[datetime, Zone("America/New_York")] | None


class Item(Row):
    item_id: str
    score: float


def every_table() -> pa.Table:
    rows = pd.DataFrame(
        {
            "f": [1.5, -0.25],
            "i": [1, 2],
            "oi": pd.array([1, None], dtype="Int64"),
            "b": [True, False],
            "ob": pd.array([True, None], dtype="boolean"),
            "s": ["x", "y"],
            "d": [date(2026, 11, 5), date(2026, 11, 6)],
            "t": [datetime(2026, 11, 5, 9, tzinfo=UTC), datetime(2026, 11, 5, 10, tzinfo=UTC)],
            "grade": ["B", "A"],
            "amount": [Decimal("1.5"), Decimal("-2.25")],
        }
    )
    return conform(rows, Every, name="every")[0]


def one(row: type[Row], **values: object) -> tuple[pa.Table, pd.DataFrame]:
    return conform(pd.DataFrame({name: [value] for name, value in values.items()}), row, name="t", naive="in_zone")


def price(**changes: pa.Array) -> pa.Table:
    columns = {
        "day": pa.array([date(2026, 11, 5)]),
        "security_id": pa.array(["S1"]),
        "price": pa.array([Decimal(1)], pa.decimal128(18, 4)),
        "note": pa.array([None], pa.string()),
        "booked_at": pa.array([None], pa.timestamp("us", tz="UTC")),
    }
    return pa.table(columns | changes)


# §1.1: the schema and the frame


def test_the_arrow_schema_is_the_contract() -> None:
    schema = arrow_schema(Every)

    assert [(f.name, str(f.type), f.nullable) for f in schema] == [
        ("f", "double", False),
        ("i", "int64", False),
        ("oi", "int64", True),
        ("b", "bool", False),
        ("ob", "bool", True),
        ("s", "string", False),
        ("d", "date32[day]", False),
        ("t", "timestamp[us, tz=UTC]", False),
        ("grade", "dictionary<values=string, indices=int32, ordered=1>", False),
        ("amount", "decimal128(18, 4)", False),
    ]


def test_a_frame_has_the_pandas_native_dtype_where_one_is_exact_and_never_object() -> None:
    dtypes = {name: str(dtype) for name, dtype in frame(every_table()).dtypes.items()}

    assert dtypes == {
        "f": "float64",
        "i": "int64",
        "oi": "Int64",
        "b": "bool",
        "ob": "boolean",
        "s": "str",
        "d": "datetime64[ms]",
        "t": "datetime64[us, UTC]",
        "grade": "category",
        "amount": "decimal128(18, 4)[pyarrow]",
    }
    grade = frame(every_table())["grade"].dtype
    assert isinstance(grade, pd.CategoricalDtype)
    assert grade.ordered is True
    assert list(grade.categories) == ["A", "B", "C"]


def test_empty_has_the_same_dtypes_and_a_literals_categories() -> None:
    nothing = empty(Every)

    assert len(nothing) == 0
    assert nothing.dtypes.equals(frame(every_table()).dtypes)
    assert list(nothing["grade"].cat.categories) == ["A", "B", "C"]


def test_a_table_round_trips_through_parquet_to_the_same_frame() -> None:
    table = every_table()
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    back = pq.read_table(io.BytesIO(buffer.getvalue()))

    assert back.schema.equals(table.schema)
    assert_frame_equal(frame(back), frame(table))
    assert conform(frame(back), Every, name="every")[0].equals(table)


def test_a_frame_and_a_slice_of_it_pickle() -> None:
    rows = frame(every_table())

    assert_frame_equal(pickle.loads(pickle.dumps(rows)), rows)  # noqa: S301 -- our own bytes
    assert_frame_equal(pickle.loads(pickle.dumps(rows.iloc[1:])), rows.iloc[1:])  # noqa: S301 -- our own bytes


# §1.4: the conversion matrix


@pytest.mark.parametrize(
    ("row", "value", "expected"),
    [
        (Item, {"score": pa.array([Decimal("1.25")])}, 1.25),  # Decimal -> float
        (Item, {"score": pa.array([3], pa.int32())}, 3.0),  # int -> float
        (Item, {"score": pa.array(["2.5"])}, 2.5),  # text -> float
    ],
    ids=["decimal", "int", "text"],
)
def test_numbers_become_a_float(row: type[Row], value: dict[str, pa.Array], expected: float) -> None:
    table, _ = conform(pa.table({"item_id": pa.array(["A"])} | value), row, name="t")

    assert table["score"].to_pylist() == [expected]


class Count(Row):
    n: int


@pytest.mark.parametrize(
    ("values", "expected"),
    [(pa.array([7], pa.int16()), 7), (pa.array([Decimal(7)], pa.decimal128(38, 0)), 7), (pa.array(["001234"]), 1234), (pa.array([2.0**53]), 2**53), (pa.array([-(2.0**53)]), -(2**53))],
    ids=["int16", "decimal", "text", "float-at-2^53", "negative-float-at-2^53"],
)
def test_an_int_converts_from_what_holds_it_exactly(values: pa.Array, expected: int) -> None:
    assert conform(pa.table({"n": values}), Count, name="t")[0]["n"].to_pylist() == [expected]


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (pa.array([1.5]), "not a whole number"),
        (pa.array([2.0**53 + 2]), r"within ±2\*\*53"),
        (pa.array([float("inf")]), "not a whole number"),
        (pa.array([Decimal("1.5")], pa.decimal128(38, 1)), "data loss"),
        (pa.array([" 12"]), "Failed to parse"),
        (pa.array([2**64 - 1], pa.uint64()), "not in range"),
    ],
    ids=["fraction", "past-2^53", "inf", "decimal-fraction", "padded-text", "overflow"],
)
def test_an_int_that_would_lose_something_fails_its_row(values: pa.Array, reason: str) -> None:
    with pytest.raises(InvalidData, match=reason) as failed:
        conform(pa.table({"n": values}), Count, name="t")

    assert not isinstance(failed.value, SchemaError)


class Money(Row):
    amount: Annotated[Decimal, Precision(5, 2)]


@pytest.mark.parametrize(
    ("values", "expected"),
    [(pa.array([Decimal("1.25")], pa.decimal128(19, 4)), Decimal("1.25")), (pa.array([12]), Decimal("12.00")), (pa.array(["1.5"]), Decimal("1.50")), (pa.array(["1e2"]), Decimal("100.00"))],
    ids=["narrower-decimal", "int", "text", "exponent"],
)
def test_a_decimal_converts_exactly(values: pa.Array, expected: Decimal) -> None:
    assert conform(pa.table({"amount": values}), Money, name="t")[0]["amount"].to_pylist() == [expected]


@pytest.mark.parametrize(
    "values",
    [pa.array([Decimal("1.234")], pa.decimal128(19, 3)), pa.array([Decimal("1234.5")], pa.decimal128(19, 1)), pa.array([1234]), pa.array(["1.234"])],
    ids=["too-many-places", "too-large", "int-too-large", "text-too-many-places"],
)
def test_a_decimal_that_would_round_or_overflow_fails_its_row(values: pa.Array) -> None:
    with pytest.raises(InvalidData, match=r"1 of 1 rows fail validation"):
        conform(pa.table({"amount": values}), Money, name="t")


def test_a_float_never_becomes_a_decimal_and_the_error_points_at_decimal() -> None:
    with pytest.raises(SchemaError, match=r"amount: a float column does not convert to decimal128\(5, 2\) exactly: .*decimal\(series, 2\)"):
        conform(pd.DataFrame({"amount": [0.1]}), Money, name="t")


def test_decimal_rounds_half_even_from_the_shortest_repr() -> None:
    rounded = decimal(pd.Series([0.1, 2.675, 2.665, None, 3]), 2)

    assert rounded.tolist()[:3] == [Decimal("0.10"), Decimal("2.68"), Decimal("2.66")]
    assert pd.isna(rounded.tolist()[3])
    assert rounded.tolist()[4] == Decimal("3.00")
    assert conform(pd.DataFrame({"amount": rounded.iloc[:3]}), Money, name="t")[0]["amount"].to_pylist() == [Decimal("0.10"), Decimal("2.68"), Decimal("2.66")]


class Text(Row):
    s: str


def test_a_non_string_never_becomes_a_str() -> None:
    with pytest.raises(SchemaError, match="s: a int64 column cannot become str"):
        conform(pa.table({"s": pa.array([12])}), Text, name="t")


class Flag(Row):
    b: bool


@pytest.mark.parametrize(("values", "expected"), [(pa.array([0, 1]), [False, True]), (pa.array(["true", "0"]), [True, False])], ids=["ints", "text"])
def test_a_bool_converts_from_zero_one_and_its_text(values: pa.Array, expected: list[bool]) -> None:
    assert conform(pa.table({"b": values}), Flag, name="t")[0]["b"].to_pylist() == expected


@pytest.mark.parametrize(("values", "reason"), [(pa.array([0, 2]), "2 is not a boolean"), (pa.array(["yes"]), "Failed to parse value: yes")], ids=["two", "yes"])
def test_any_other_bool_fails_its_row(values: pa.Array, reason: str) -> None:
    with pytest.raises(InvalidData, match=reason):
        conform(pa.table({"b": values}), Flag, name="t")


class Day(Row):
    d: date


@pytest.mark.parametrize("values", [pa.array([wall(2026, 11, 5)], pa.timestamp("us")), pa.array(["2026-11-05"]), pa.array([date(2026, 11, 5)], pa.date64())], ids=["oracle-midnight", "text", "date64"])
def test_a_date_converts_from_midnight_text_and_dates(values: pa.Array) -> None:
    assert conform(pa.table({"d": values}), Day, name="t")[0]["d"].to_pylist() == [date(2026, 11, 5)]


def test_a_timestamp_with_a_time_of_day_is_not_a_date() -> None:
    with pytest.raises(InvalidData, match="has a time of day, so it is not a date"):
        conform(pa.table({"d": pa.array([wall(2026, 11, 5, 9)], pa.timestamp("us"))}), Day, name="t")


def test_an_aware_timestamp_is_not_a_date() -> None:
    with pytest.raises(SchemaError, match="cannot become date"):
        conform(pa.table({"d": pa.array([datetime(2026, 11, 5, tzinfo=UTC)], pa.timestamp("us", tz="UTC"))}), Day, name="t")


class Stamped(Row):
    at: Annotated[datetime, Zone("America/New_York")]


class Bare(Row):
    at: datetime


def stamped(values: pa.Array, row: type[Row] = Stamped, *, naive: Literal["in_zone", "reject"] = "in_zone") -> object:
    return conform(pa.table({"at": values}), row, name="t", naive=naive)[0]["at"].to_pylist()


def test_an_aware_timestamp_becomes_utc_microseconds() -> None:
    values = pa.array([datetime(2026, 11, 5, 9, tzinfo=UTC)], pa.timestamp("ms", tz="Europe/London"))

    assert stamped(values, Bare) == [datetime(2026, 11, 5, 9, tzinfo=UTC)]


def test_a_naive_timestamp_with_a_zone_is_a_wall_time_there() -> None:
    assert stamped(pa.array([wall(2026, 11, 5, 9, 30)], pa.timestamp("us"))) == [datetime(2026, 11, 5, 14, 30, tzinfo=UTC)]


@pytest.mark.parametrize("moment", [wall(2026, 11, 1, 1, 30), wall(2026, 3, 8, 2, 30)], ids=["ambiguous", "nonexistent"])
def test_a_wall_time_dst_makes_ambiguous_or_skips_fails_its_row_alone(moment: datetime) -> None:
    values = pa.array([wall(2026, 11, 5, 9), moment, wall(2026, 11, 6, 9)], pa.timestamp("us"))

    kept, dropped = conform(pa.table({"at": values}), Stamped, name="t", naive="in_zone", on_invalid="drop")

    assert kept.num_rows == 2
    assert len(dropped) == 1
    assert "America/New_York" in dropped["reason"][0]


def test_a_naive_timestamp_without_a_zone_is_refused_whole() -> None:
    with pytest.raises(SchemaError, match="names no Zone"):
        stamped(pa.array([wall(2026, 11, 5, 9)], pa.timestamp("us")), Bare)


def test_a_naive_timestamp_in_an_output_is_refused_even_with_a_zone() -> None:
    with pytest.raises(SchemaError, match=r"give them a zone, as .dt.tz_localize\('America/New_York'\)"):
        stamped(pa.array([wall(2026, 11, 5, 9)], pa.timestamp("us")), naive="reject")


class MaybeStamped(Row):
    at: Annotated[datetime, Zone("America/New_York")] | None


def test_iso_text_with_and_without_offsets_converts_row_by_row() -> None:
    values = pa.array(["2026-11-05T09:30:00", "2026-11-05T09:30:00Z", "2026-11-05T09:30:00+01:00", None])

    assert stamped(values, MaybeStamped) == [datetime(2026, 11, 5, 14, 30, tzinfo=UTC), datetime(2026, 11, 5, 9, 30, tzinfo=UTC), datetime(2026, 11, 5, 8, 30, tzinfo=UTC), None]


def test_iso_text_without_an_offset_fails_its_row_where_naive_values_are_refused() -> None:
    with pytest.raises(InvalidData, match="has no offset"):
        stamped(pa.array(["2026-11-05T09:30:00Z", "2026-11-05T09:30:00"]), Bare)


def test_nanoseconds_that_do_not_fit_say_why() -> None:
    with pytest.raises(InvalidData, match="a datetime keeps microseconds"):
        stamped(pa.array([1_000_000_001], pa.timestamp("ns", tz="UTC")), Bare)


class Graded(Row):
    grade: Literal["low", "mid", "high"] | None


def test_a_literal_is_an_ordered_category_in_declared_order() -> None:
    values = frame(conform(pa.table({"grade": pa.array(["high", None, "low"]).dictionary_encode()}), Graded, name="t")[0])["grade"]

    assert list(values.cat.categories) == ["low", "mid", "high"]
    assert (values <= "mid").tolist() == [False, False, True]


def test_a_literal_outside_its_values_fails_its_row() -> None:
    with pytest.raises(InvalidData, match=r"'top' is not one of \['low', 'mid', 'high'\]"):
        conform(pa.table({"grade": pa.array(["top"])}), Graded, name="t")


def test_a_non_string_literal_column_names_its_allowed_values() -> None:
    with pytest.raises(SchemaError, match=r"cannot become literal \(\['low', 'mid', 'high'\]\)"):
        conform(pa.table({"grade": pa.array([1, 2])}), Graded, name="t")


def test_a_literal_dictionary_with_matching_categories_keeps_its_values_and_nulls() -> None:
    canonical = conform(pa.table({"grade": pa.array(["high", None, "low"])}), Graded, name="t")[0]
    from_arrow = conform(canonical, Graded, name="t")[0]
    from_pandas = conform(frame(canonical), Graded, name="t")[0]

    assert from_arrow.equals(canonical)
    assert from_pandas.equals(canonical)


def test_a_null_column_becomes_nulls_of_the_type() -> None:
    assert conform(pa.table({"grade": pa.nulls(2)}), Graded, name="t")[0]["grade"].to_pylist() == [None, None]


# limits and rules


def test_a_value_longer_than_max_length_fails_its_row() -> None:
    with pytest.raises(InvalidData, match=r"'S123456789' is 10 characters, more than its MaxLength\(8\)"):
        conform(price(security_id=pa.array(["S123456789"])), Price, name="prices")


def test_a_null_where_the_field_may_not_be_fails_its_row() -> None:
    with pytest.raises(InvalidData, match="security_id at row 0: is null, and the field may not be"):
        conform(price(security_id=pa.array([None], pa.string())), Price, name="prices")


class Positive(Row):
    item_id: str
    qty: Annotated[Decimal, Precision(18, 4)] = Field(gt=0)
    code: Annotated[str, AfterValidator(str.upper)]
    weight: Annotated[float, Field(ge=0)] | None = None


def test_a_rule_fails_its_row_and_a_transforming_validator_makes_the_column() -> None:
    rows = pd.DataFrame({"item_id": ["A", "B"], "qty": ["1", "-2"], "code": ["ab", "cd"], "weight": [0.5, -1.0]})

    kept, dropped = conform(rows, Positive, name="p", key=("item_id",), on_invalid="drop")

    assert kept.to_pylist() == [{"item_id": "A", "qty": Decimal("1.0000"), "code": "AB", "weight": 0.5}]
    assert dropped["reason"].tolist() == [
        "p.qty at item_id 'B': Input should be greater than 0 (got Decimal('-2.0000')); p.weight at item_id 'B': Input should be greater than or equal to 0 (got -1.0)"
    ]


class Compiled(Row):
    item_id: Id
    run_id: RunId
    count: Annotated[int, Field(gt=0, le=10)] | None
    rate: Annotated[float, Field(ge=-1.0, lt=1.0)]
    amount: Annotated[Decimal, Precision(18, 4)] = Field(gt=Decimal("0.00005"), le=Decimal("100.0000"))
    day: Annotated[date, Field(ge=date(2026, 1, 1), lt=date(2027, 1, 1))]
    at: Annotated[datetime, Field(ge=datetime(2026, 1, 1, 9, 0, tzinfo=ZoneInfo("America/New_York")))]
    ticker: Annotated[str, MaxLength(5)] = Field(min_length=2, max_length=4, pattern=r"^[A-Z]+$")
    compiled_re: Annotated[str, StringConstraints(pattern=re.compile(r"^[a-z]+$"))]
    note: Annotated[str, Field(description="metadata only")] | None = None


def test_declarative_constraints_compile_to_arrow_without_pydantic_rules() -> None:
    by_name = {column.name: column for column in columns(Compiled)}

    assert all(not column.rules for column in by_name.values())
    assert not by_name["note"].checks
    assert by_name["item_id"].checks
    assert by_name["run_id"].checks
    assert by_name["amount"].checks


def test_compiled_bounds_lengths_and_patterns_accept_boundaries_and_reject_outside() -> None:
    valid = pa.table(
        {
            "item_id": ["A", "x" * 64],
            "run_id": ["run-1", "A.b_2"],
            "count": pa.array([1, None], pa.int64()),
            "rate": [-1.0, 0.99],
            "amount": pa.array([Decimal("0.0001"), Decimal("100.0000")], pa.decimal128(18, 4)),
            "day": [date(2026, 1, 1), date(2026, 12, 31)],
            "at": [datetime(2026, 1, 1, 14, 0, tzinfo=UTC), datetime(2026, 6, 1, 0, 0, tzinfo=UTC)],
            "ticker": ["AB", "ABCD"],
            "compiled_re": ["abc", "z"],
            "note": pa.array([None, "ok"], pa.string()),
        }
    )
    assert conform(valid, Compiled, name="c")[0].num_rows == 2
    assert conform(valid.slice(0, 0), Compiled, name="c")[0].num_rows == 0

    failing = pa.table(
        {
            "item_id": ["", "x" * 65],
            "run_id": ["!bad", "ok"],
            "count": [0, 11],
            "rate": [-1.01, 1.0],
            "amount": pa.array([Decimal("0.0000"), Decimal("100.0001")], pa.decimal128(18, 4)),
            "day": [date(2025, 12, 31), date(2027, 1, 1)],
            "at": [datetime(2026, 1, 1, 13, 59, 59, tzinfo=UTC), datetime(2026, 1, 1, 14, 0, tzinfo=UTC)],
            "ticker": ["A", "ab"],
            "compiled_re": ["ABC", "ok"],
            "note": pa.array([None, None], pa.string()),
        }
    )
    kept, dropped = conform(failing, Compiled, name="c", on_invalid="drop")

    assert kept.num_rows == 0
    row0, row1 = dropped["reason"].tolist()
    assert "c.item_id at row 0: String should have at least 1 character (got '')" in row0
    assert "c.run_id at row 0: String should match pattern" in row0
    assert "c.count at row 0: Input should be greater than 0 (got 0)" in row0
    assert "c.rate at row 0: Input should be greater than or equal to -1.0 (got -1.01)" in row0
    assert "c.amount at row 0: Input should be greater than 0.00005 (got Decimal('0.0000'))" in row0
    assert "c.day at row 0: Input should be greater than or equal to 2026-01-01" in row0
    assert "c.at at row 0: Input should be greater than or equal to 2026-01-01T09:00:00-05:00" in row0
    assert "c.ticker at row 0: String should have at least 2 characters (got 'A')" in row0
    assert "c.compiled_re at row 0: String should match pattern '^[a-z]+$' (got 'ABC')" in row0
    assert "c.item_id at row 1: String should have at most 64 characters" in row1
    assert "c.count at row 1: Input should be less than or equal to 10 (got 11)" in row1
    assert "c.rate at row 1: Input should be less than 1.0 (got 1.0)" in row1
    assert "c.amount at row 1: Input should be less than or equal to 100.0000 (got Decimal('100.0001'))" in row1
    assert "c.day at row 1: Input should be less than 2027-01-01" in row1
    assert "c.ticker at row 1: String should match pattern '^[A-Z]+$' (got 'ab')" in row1


class Fallbacks(Row):
    hex_prop: Annotated[str, StringConstraints(pattern=r"^\p{ASCII_Hex_Digit}+$")]
    ignore_case: Annotated[str, StringConstraints(pattern=re.compile(r"^[a-z]+$", re.IGNORECASE))]
    trimmed: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2)]
    mixed_order: Annotated[str, AfterValidator(str.strip), Field(min_length=2)]
    step: Annotated[int, Field(multiple_of=5)]
    wide_bound: Annotated[int, Field(lt=10**20)]
    wide_decimal: Annotated[Decimal, Precision(38, 4)] = Field(gt=Decimal("0.00005"))
    float_decimal_bound: Annotated[Decimal, Precision(18, 4)] = Field(gt=0.5)
    lit_len: Annotated[Literal["a", "bb"], Field(min_length=2)]


def test_uncompilable_or_transforming_constraints_fall_back_to_pydantic() -> None:
    by_name = {column.name: column for column in columns(Fallbacks)}
    assert all(column.rules and not column.checks for column in by_name.values())

    rows = pa.table(
        {
            "hex_prop": ["deadbeef", "xyz"],
            "ignore_case": ["AbC", "123"],
            "trimmed": ["  hi  ", " a "],
            "mixed_order": ["  ok  ", "  x  "],
            "step": [10, 7],
            "wide_bound": [1, 2],
            "wide_decimal": pa.array([Decimal("0.0001"), Decimal("0.0000")], pa.decimal128(38, 4)),
            "float_decimal_bound": pa.array([Decimal("1.0000"), Decimal("0.5000")], pa.decimal128(18, 4)),
            "lit_len": ["bb", "a"],
        }
    )
    kept, dropped = conform(rows, Fallbacks, name="f", on_invalid="drop")

    assert kept.to_pylist() == [
        {
            "hex_prop": "deadbeef",
            "ignore_case": "AbC",
            "trimmed": "hi",
            "mixed_order": "ok",
            "step": 10,
            "wide_bound": 1,
            "wide_decimal": Decimal("0.0001"),
            "float_decimal_bound": Decimal("1.0000"),
            "lit_len": "bb",
        }
    ]
    assert len(dropped) == 1
    reason = dropped["reason"][0]
    for field_name in ("hex_prop", "ignore_case", "trimmed", "mixed_order", "step", "wide_decimal", "float_decimal_bound", "lit_len"):
        assert f"f.{field_name} at row 1:" in reason


def test_drop_finds_exactly_the_bad_values_among_many_by_bisection() -> None:
    scores = [str(n) for n in range(10_000)]
    scores[17], scores[9_001] = "seventeen", "x"

    kept, dropped = conform(pa.table({"item_id": [f"I{n}" for n in range(10_000)], "score": scores}), Item, name="items", key=("item_id",), on_invalid="drop")

    assert kept.num_rows == 9_998
    assert dropped["item_id"].tolist() == ["I17", "I9001"]
    assert dropped["reason"][0].startswith("items.score at item_id 'I17': Failed to parse string: 'seventeen'")


def test_under_fail_the_message_lists_twenty_rows_and_the_error_carries_all() -> None:
    with pytest.raises(InvalidData) as failed:
        conform(pa.table({"item_id": [f"I{n}" for n in range(30)], "score": ["bad"] * 30}), Item, name="items", key=("item_id",))

    lines = str(failed.value).splitlines()
    assert lines[0] == "items: 30 of 30 rows fail validation"
    assert len(lines) == 1 + 20 + 1
    assert lines[-1] == "and 10 more rows: InvalidData.failures holds them all"
    failures = failed.value.failures
    assert failures is not None
    assert len(failures) == 30
    assert list(failures.columns) == ["item_id", "score", "reason"]
    assert failures.iloc[0][["item_id", "score"]].tolist() == ["I0", "bad"]
    assert len(failed.value.reasons) == 30


def test_every_row_sharing_a_key_fails_and_none_wins() -> None:
    rows = pa.table({"item_id": ["A", "B", "A"], "score": [1.0, 2.0, 3.0]})

    kept, dropped = conform(rows, Item, name="items", key=("item_id",), on_invalid="drop")

    assert kept["item_id"].to_pylist() == ["B"]
    assert dropped["reason"].tolist() == ["items at item_id 'A': 2 rows share its key (item_id)"] * 2


def test_a_composite_key_checks_only_rows_that_passed_earlier_rules() -> None:
    class Pair(Row):
        desk: str
        item_id: str
        score: float

    rows = pa.table({"desk": ["D1", "D1", "D1", "D2"], "item_id": ["A", "A", "A", "B"], "score": ["bad", "1.0", "2.0", "3.0"]})

    kept, dropped = conform(rows, Pair, name="pairs", key=("desk", "item_id"), on_invalid="drop")

    assert kept.to_pylist() == [{"desk": "D2", "item_id": "B", "score": 3.0}]
    assert len(dropped) == 3
    assert dropped["reason"][0].startswith("pairs.score at desk 'D1', item_id 'A': Failed to parse")
    assert dropped["reason"][1:].tolist() == ["pairs at desk 'D1', item_id 'A': 2 rows share its key (desk, item_id)"] * 2


def test_unique_keys_and_empty_keyed_tables_pass() -> None:
    assert conform(pa.table({"item_id": ["A", "B"], "score": [1.0, 2.0]}), Item, name="items", key=("item_id",))[0].num_rows == 2
    assert conform(pa.table({"item_id": pa.array([], pa.string()), "score": pa.array([], pa.float64())}), Item, name="items", key=("item_id",))[0].num_rows == 0


def test_a_null_in_the_key_fails_its_row_even_where_the_field_may_be_null() -> None:
    class Keyed(Row):
        item_id: str | None
        score: float

    kept, dropped = conform(pa.table({"item_id": ["A", None], "score": [1.0, 2.0]}), Keyed, name="items", key=("item_id",), on_invalid="drop")

    assert kept["item_id"].to_pylist() == ["A"]
    assert dropped["reason"].tolist() == ["items.item_id at item_id None: is null, and the key may have no null"]


# shape


def test_missing_and_extra_columns_are_named_whatever_on_invalid_says() -> None:
    with pytest.raises(SchemaError) as failed:
        conform(pd.DataFrame({"item_id": ["A"], "extra": [1]}), Item, name="items", on_invalid="drop")

    assert failed.value.reasons == ("columns Item does not declare: extra", "score: missing, and Item has no default for it")


def test_extra_columns_are_dropped_when_ignored() -> None:
    mixed = pd.Series([1, "x"], dtype=object)
    table, _ = conform(pd.DataFrame({"score": [1.0, 2.0], "colour": mixed, "item_id": ["A", "B"]}), Item, name="items", extra="ignore")

    assert table.column_names == ["item_id", "score"]


def test_ignoring_extra_columns_still_fails_when_declared_columns_are_missing() -> None:
    with pytest.raises(SchemaError, match="item_id: missing"):
        conform(pd.DataFrame({"other": [1, 2]}), Item, name="items", extra="ignore")


def test_repeated_column_names_fail_with_schema_error() -> None:
    repeated = pd.DataFrame([["A", "B", 1.0]], columns=["item_id", "item_id", "score"])

    with pytest.raises(SchemaError, match="columns repeated: item_id"):
        conform(repeated, Item, name="items")


def test_missing_default_fills_a_field_a_saved_table_predates() -> None:
    class Later(Row):
        item_id: str
        score: float = 0.5
        note: str | None = None

    assert conform(pa.table({"item_id": ["A"]}), Later, name="saved", missing="default")[0].to_pylist() == [{"item_id": "A", "score": 0.5, "note": None}]
    with pytest.raises(SchemaError, match="item_id: missing"):
        conform(pa.table({"score": [1.0]}), Later, name="saved", missing="default")


def test_an_object_column_of_mixed_types_names_itself() -> None:
    with pytest.raises(SchemaError, match="item_id: "):
        conform(pd.DataFrame({"item_id": pd.Series([1, "a"], dtype=object), "score": [1.0, 2.0]}), Item, name="items")


def test_an_empty_table_without_columns_is_no_rows() -> None:
    table, dropped = conform(pa.table({}), Item, name="items")

    assert table.num_rows == 0
    assert table.schema.equals(arrow_schema(Item))
    assert len(dropped) == 0


def test_csv_text_converts_to_every_column_type() -> None:
    text = pa.table({"day": ["2026-11-05"], "security_id": ["S1"], "price": ["100.25"], "note": pa.array([None], pa.string()), "booked_at": ["2026-11-05T09:30:00"]})

    assert conform(text, Price, name="prices", naive="in_zone")[0].to_pylist() == [
        {"day": date(2026, 11, 5), "security_id": "S1", "price": Decimal("100.2500"), "note": None, "booked_at": datetime(2026, 11, 5, 14, 30, tzinfo=UTC)}
    ]


# Row.of and to_models


def test_of_projects_a_frame_to_the_rows_columns_in_order() -> None:
    projected = Item.of(pd.DataFrame({"score": [2], "colour": ["red"], "item_id": ["A"]}))

    assert list(projected.columns) == ["item_id", "score"]
    assert projected["score"].dtype == np.dtype("float64")


def test_to_models_gives_typed_rows() -> None:
    assert to_models(Item, pd.DataFrame({"item_id": ["A"], "score": [1.5]})) == [Item(item_id="A", score=1.5)]


def test_a_column_may_be_named_columns_or_empty() -> None:
    class Wide(Row):
        columns: int
        empty: bool

    assert conform(pa.table({"columns": [1], "empty": [True]}), Wide, name="w")[0].num_rows == 1


# declarations refused at their class statement


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        (Decimal, "names its precision and scale"),
        (list[int], "is not a column type"),
        (int | str, "one type, or one type"),
        (Annotated[int, MaxLength(3)], "does not apply to a int column"),
        (Literal[1, 2], "values are strings"),
    ],
    ids=["decimal-without-precision", "list", "union", "max-length-on-int", "int-literal"],
)
def test_a_row_declares_its_columns_fully(annotation: object, message: str) -> None:
    with pytest.raises(RowError, match=message):
        type("Bad", (Row,), {"__annotations__": {"value": annotation}})


def test_schema_markers_validate_at_construction() -> None:
    for bad in (
        lambda: Precision(0, 0),
        lambda: Precision(39, 2),
        lambda: Precision(10, -1),
        lambda: Precision(10, 11),
        lambda: Precision(precision=True, scale=0),
        lambda: Precision(precision=10, scale=False),
        lambda: MaxLength(0),
        lambda: MaxLength(-5),
        lambda: MaxLength(chars=True),
        lambda: Zone(""),
        lambda: Zone("   "),
        lambda: Zone("Mars/Olympus"),
    ):
        with pytest.raises(ValueError):  # noqa: PT011 -- each marker raises its own ValueError message
            bad()


def test_duplicate_markers_on_one_field_are_refused() -> None:
    for annotation in (Annotated[str, MaxLength(5), MaxLength(10)], Annotated[Decimal, Precision(10, 2), Precision(18, 4)], Annotated[datetime, Zone("UTC"), Zone("America/New_York")]):
        with pytest.raises(RowError, match="at most one"):
            type("Dup", (Row,), {"__annotations__": {"value": annotation}})


def test_idempotent_nullable_type_alias_unwraps_cleanly() -> None:
    type MaybeInt = int | None

    class WithAlias(Row):
        x: MaybeInt | None

    [col] = columns(WithAlias)
    assert (col.kind, col.nullable) == ("int", True)


def test_column_max_length_is_populated_from_max_len_and_string_constraints() -> None:
    class StrLengths(Row):
        item_id: Id
        capped: Annotated[str, Field(max_length=12)]
        explicit: Annotated[str, MaxLength(5)] = Field(max_length=4)
        trimmed: Annotated[str, StringConstraints(strip_whitespace=True, max_length=5)]

    by_name = {col.name: col for col in columns(StrLengths)}
    assert by_name["item_id"].max_length == 64
    assert by_name["capped"].max_length == 12
    assert by_name["explicit"].max_length == 5
    assert by_name["trimmed"].max_length == 5

    # strip_whitespace runs before max_length check (no premature failure on surrounding spaces)
    table, _ = conform(pa.table({"item_id": ["A"], "capped": ["ok"], "explicit": ["abcd"], "trimmed": ["  abc  "]}), StrLengths, name="s")
    assert table["trimmed"].to_pylist() == ["abc"]


def test_plain_iso_date_is_not_misclassified_as_timezone_aware() -> None:
    with pytest.raises(InvalidData, match="has no offset"):
        stamped(pa.array(["2026-11-05"]), Bare)
    assert stamped(pa.array(["2026-11-05"]), Stamped, naive="in_zone") == [datetime(2026, 11, 5, 5, 0, tzinfo=UTC)]


def test_all_null_literal_column_preserves_categories() -> None:
    table, _ = conform(pa.table({"grade": pa.nulls(2)}), Graded, name="t")
    series = frame(table)["grade"]
    assert isinstance(series.dtype, pd.CategoricalDtype)
    assert series.dtype.ordered is True
    assert list(series.dtype.categories) == ["low", "mid", "high"]
    assert series.isna().all()


def test_uint64_above_int64_max_converts_to_decimal() -> None:
    class BigDec(Row):
        amount: Annotated[Decimal, Precision(20, 0)]

    values = pa.array([2**63, 2**64 - 1], pa.uint64())
    assert conform(pa.table({"amount": values}), BigDec, name="b")[0]["amount"].to_pylist() == [Decimal(2**63), Decimal(2**64 - 1)]


def test_masked_and_mixed_invalid_conversions_report_every_bad_row() -> None:
    kept, dropped = conform(pa.table({"item_id": ["A", "B", "C"], "score": ["1.5", "nan", "bad"]}), Item, name="items", key=("item_id",), on_invalid="drop")
    assert kept.to_pylist() == [{"item_id": "A", "score": 1.5}]
    assert dropped["item_id"].tolist() == ["B", "C"]

    kept_dt, dropped_dt = conform(pa.table({"at": ["2026-11-05T09:30:00", "not-a-dateZ", "2026-11-05T09:30:00Z"]}), Bare, name="dt", on_invalid="drop")
    assert kept_dt["at"].to_pylist() == [datetime(2026, 11, 5, 9, 30, tzinfo=UTC)]
    assert len(dropped_dt) == 2


def test_unicode_shorthand_patterns_fall_back_to_pydantic_for_python_semantics() -> None:
    class UnicodeWord(Row):
        word: Annotated[str, Field(pattern=r"^\w+$")]
        literal_slash: Annotated[str, Field(pattern=r"^\\w$")]

    by_name = {col.name: col for col in columns(UnicodeWord)}
    assert by_name["word"].rules is True
    assert by_name["literal_slash"].rules is False

    kept, dropped = conform(pa.table({"word": ["café", "bad!"], "literal_slash": [r"\w", r"\w"]}), UnicodeWord, name="u", on_invalid="drop")
    assert kept["word"].to_pylist() == ["café"]
    assert len(dropped) == 1


def test_after_validator_invariants_and_arrow_reconstruction_errors_fail_rows() -> None:
    class Hardened(Row):
        f: Annotated[float, AfterValidator(lambda v: float("nan") if v < 0 else v)]
        at: Annotated[datetime, AfterValidator(lambda dt: dt.replace(tzinfo=None) if dt.year < 2020 else dt)]
        s: Annotated[str, MaxLength(4), AfterValidator(lambda s: s + "xxxx" if s == "grow" else s)]
        n: Annotated[int, AfterValidator(lambda n: 2**80 if n < 0 else n)]

    good = {"f": [1.0, -1.0], "at": [datetime(2026, 1, 1, tzinfo=UTC), datetime(2019, 1, 1, tzinfo=UTC)], "s": ["ok", "grow"], "n": [5, -1]}
    kept, dropped = conform(pa.table(good), Hardened, name="h", on_invalid="drop")
    assert kept.num_rows == 1
    assert len(dropped) == 1
    reason = dropped["reason"][0]
    assert "h.f at row 1:" in reason
    assert "h.at at row 1:" in reason
    assert "h.s at row 1:" in reason
    assert "h.n at row 1:" in reason


def test_of_and_to_models_accept_arrow_tables_and_run_after_validator_once() -> None:
    calls: list[str] = []

    def tag(value: str) -> str:
        calls.append(value)
        return value + "!"

    class Tagged(Row):
        code: Annotated[str, AfterValidator(tag)]

    raw = pa.table({"code": ["a", "b"], "extra": [1, 2]})
    projected = Tagged.of(raw)
    assert isinstance(projected, pa.Table)
    assert projected.column_names == ["code"]
    assert projected["code"].to_pylist() == ["a!", "b!"]

    calls.clear()
    models = to_models(Tagged, raw)
    assert calls == ["a", "b"]
    assert [m.code for m in models] == ["a!", "b!"]
    assert models == [Tagged(code="a"), Tagged(code="b")]


def test_arrow_table_as_table_rejects_duplicates_and_trims_extra_columns() -> None:
    dup = pa.Table.from_arrays([pa.array(["A"]), pa.array(["B"]), pa.array([1.0])], names=["item_id", "item_id", "score"])
    with pytest.raises(SchemaError, match="columns repeated: item_id"):
        conform(dup, Item, name="items")

    wide = pa.table({"item_id": ["A"], "score": [1.0], "extra": ["drop-me"]})
    table, _ = conform(wide, Item, name="items", extra="ignore")
    assert table.column_names == ["item_id", "score"]


def test_conform_guards_nonexistent_key_and_convert_column_guards_missing_column() -> None:
    with pytest.raises(SchemaError, match="not fields of Item"):
        conform(pa.table({"item_id": ["A"], "score": [1.0]}), Item, name="items", key=("missing",))
    with pytest.raises(LookupError, match="has no column 'missing'"):
        convert_column(Item, "missing", pa.array(["A"]), name="items")


def test_reason_column_does_not_clobber_failure_reasons() -> None:
    class WithReason(Row):
        reason: str
        score: float

    kept, dropped = conform(pa.table({"reason": ["user_note"], "score": ["bad"]}), WithReason, name="w", on_invalid="drop")
    assert kept.num_rows == 0
    assert dropped["_reason"].tolist() == ["user_note"]
    assert dropped["reason"][0].startswith("w.score at row 0:")


def test_negative_zero_and_positive_zero_are_duplicate_float_keys() -> None:
    class FloatKey(Row):
        k: float
        v: int

    kept, dropped = conform(pa.table({"k": [-0.0, 0.0, 1.0], "v": [1, 2, 3]}), FloatKey, name="fk", key=("k",), on_invalid="drop")
    assert kept["v"].to_pylist() == [3]
    assert len(dropped) == 2


def test_decimal_helper_rejects_bool_invalid_scale_and_handles_38_digit_precision() -> None:
    with pytest.raises(ValueError, match="scale must be an int"):
        decimal(pd.Series([1.0]), scale=True)
    with pytest.raises(ValueError, match="scale must be an int"):
        decimal(pd.Series([1.0]), -1)
    with pytest.raises(ValueError, match="scale must be an int"):
        decimal(pd.Series([1.0]), 39)
    with pytest.raises(TypeError, match="is a bool"):
        decimal(pd.Series([True, False]), 2)

    big = Decimal("123456789012345678901234567890.125")
    out = decimal(pd.Series([big]), 2)
    assert out.tolist() == [Decimal("123456789012345678901234567890.12")]


def test_nullable_int_and_bool_series_mapping_parity_for_empty_null_and_chunked() -> None:
    class NullableOnly(Row):
        oi: int | None
        ob: bool | None

    for table in (
        pa.table({"oi": pa.chunked_array([[1, None], [3]], pa.int64()), "ob": pa.chunked_array([[True, None], [False]], pa.bool_())}),
        pa.table({"oi": pa.array([], pa.int64()), "ob": pa.array([], pa.bool_())}),
        pa.table({"oi": pa.array([None, None], pa.int64()), "ob": pa.array([None, None], pa.bool_())}),
    ):
        conformed, _ = conform(table, NullableOnly, name="n")
        df = frame(conformed)
        assert str(df["oi"].dtype) == "Int64"
        assert str(df["ob"].dtype) == "boolean"
        assert len(df) == conformed.num_rows


def test_records_table_rejects_non_empty_list_of_empty_dicts() -> None:
    assert records_table([], what="empty").num_rows == 0
    with pytest.raises(InvalidData, match="2 records have no fields"):
        records_table([{}, {}], what="empty_dicts")


def test_a_field_validator_is_refused() -> None:
    with pytest.raises(RowError, match="put validators in the annotation"):

        class Checked(Row):
            score: float

            @field_validator("score")
            @classmethod
            def _positive(cls, value: float) -> float:
                return value


def test_after_validator_cannot_truncate_int_drop_date_time_or_null_key() -> None:
    class BadInt(Row):
        n: Annotated[int, AfterValidator(lambda v: v + 0.5)]

    with pytest.raises(InvalidData, match="not an int"):
        conform(pa.table({"n": [1]}), BadInt, name="bi")

    class BadDate(Row):
        d: Annotated[date, AfterValidator(lambda _v: datetime(2026, 1, 15, 12, 30, tzinfo=UTC))]

    with pytest.raises(InvalidData, match="not a date"):
        conform(pa.table({"d": [date(2026, 1, 15)]}), BadDate, name="bd")

    class NullKey(Row):
        k: Annotated[str | None, AfterValidator(lambda _v: None)]

    with pytest.raises(InvalidData, match="key may have no null"):
        conform(pa.table({"k": ["A"]}), NullKey, name="nk", key=("k",))


def test_scale_zero_decimal_converts_to_bool_like_oracle_number_1() -> None:
    class Flag(Row):
        ok: bool | None

    table = pa.table({"ok": pa.array([Decimal(0), Decimal(1), None], pa.decimal128(1, 0))})
    assert conform(table, Flag, name="flags")[0].to_pylist() == [{"ok": False}, {"ok": True}, {"ok": None}]

    with pytest.raises(InvalidData, match="only 0 and 1 are"):
        conform(pa.table({"ok": pa.array([Decimal(2)], pa.decimal128(1, 0))}), Flag, name="flags")

    with pytest.raises(SchemaError, match="cannot become bool"):
        conform(pa.table({"ok": pa.array([Decimal("1.00")], pa.decimal128(4, 2))}), Flag, name="flags")
