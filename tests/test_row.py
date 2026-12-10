"""`fi_core.data.row`: the dtype mapping, the conversion matrix, the limits, the rules, and the row declarations it
refuses."""

import io
import pickle
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pandas.testing import assert_frame_equal
from pydantic import AfterValidator, Field, field_validator

from fi_core.data import MaxLength, Precision, Row, RowError, Zone, arrow_schema, conform, decimal, empty, frame, to_models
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
        (Annotated[datetime, Zone("Mars/Olympus")], "not an IANA time zone"),
        (list[int], "is not a column type"),
        (int | str, "one type, or one type"),
        (Annotated[int, MaxLength(3)], "does not apply to a int column"),
        (Annotated[Decimal, Precision(39, 2)], "out of range"),
        (Literal[1, 2], "values are strings"),
    ],
    ids=["decimal-without-precision", "bad-zone", "list", "union", "max-length-on-int", "precision-39", "int-literal"],
)
def test_a_row_declares_its_columns_fully(annotation: object, message: str) -> None:
    with pytest.raises(RowError, match=message):
        type("Bad", (Row,), {"__annotations__": {"value": annotation}})


def test_a_field_validator_is_refused() -> None:
    with pytest.raises(RowError, match="put validators in the annotation"):

        class Checked(Row):
            score: float

            @field_validator("score")
            @classmethod
            def _positive(cls, value: float) -> float:
                return value
