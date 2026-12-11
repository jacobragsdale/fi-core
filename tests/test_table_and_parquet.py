"""`fi_core.data.table`'s checks, and `ParquetTable`, `ParquetWriter` and `ParquetDestination` as a `Table`, `Writer` and
`Destination`."""

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fi_core.data import MaxLength, Precision, Row, arrow_schema, conform
from fi_core.data.table import DestColumn, Destination, TableSpec, Within, Writer, check_table, check_values, quoted
from fi_core.files import ParquetDestination, ParquetTable, ParquetWriter
from fi_core.storage import Root


class Position(Row):
    day: date
    portfolio: str
    security_id: Annotated[str, MaxLength(8)]
    quantity: int
    price: Annotated[Decimal, Precision(18, 4)]
    side: Literal["long", "short"]
    note: str | None


KEY = ("day", "portfolio", "security_id")


def positions(*rows: tuple[date, str, str, int]) -> pa.Table:
    records = [
        {"day": day, "portfolio": portfolio, "security_id": security, "quantity": quantity, "price": Decimal("1.5"), "side": "long", "note": None} for day, portfolio, security, quantity in rows
    ]
    table, _ = conform(pa.Table.from_pylist(records), Position, name="positions", key=KEY)
    return table


JAN2, JAN3 = date(2026, 1, 2), date(2026, 1, 3)


@pytest.fixture
def table(tmp_path: Path) -> ParquetTable:
    return ParquetTable(Root.at(tmp_path) / "positions.parquet", arrow_schema(Position), KEY)


def keys(table: pa.Table) -> list[tuple[object, ...]]:
    return list(zip(*(table[column].to_pylist() for column in (*KEY, "quantity")), strict=True))


# ParquetTable


def test_a_table_not_yet_written_describes_as_none_and_reads_empty(table: ParquetTable) -> None:
    assert table.describe() is None
    assert table.read().schema == arrow_schema(Position)
    assert table.read().num_rows == 0


def test_describe_matches_the_row_once_written(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1)))
    spec = table.describe()
    assert spec is not None
    assert spec.dialect == "parquet"
    assert check_table(Position, spec) == []
    assert spec.columns["note"].nullable
    assert not spec.columns["day"].nullable


def test_operations_keep_row_order_and_not_null_flags(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "CCC", 3), (JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2)))
    table.upsert(positions((JAN2, "P1", "AAA", 10)))
    stored = pq.read_table(table.file.path)
    assert stored.schema.equals(arrow_schema(Position))
    assert keys(stored) == [(JAN2, "P1", "CCC", 3), (JAN2, "P1", "BBB", 2), (JAN2, "P1", "AAA", 10)]


def test_delete_within_takes_the_half_open_range(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1), (JAN3, "P1", "AAA", 2), (date(2026, 1, 4), "P1", "AAA", 3)))
    assert table.delete(within=Within("day", JAN2, date(2026, 1, 4))) == 2
    assert keys(table.read()) == [(date(2026, 1, 4), "P1", "AAA", 3)]


def test_delete_within_and_matching_takes_only_both(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1), (JAN2, "P2", "AAA", 2), (JAN3, "P1", "AAA", 3)))
    doomed = pa.table({"portfolio": ["P1"]})
    assert table.delete(within=Within("day", JAN2, JAN3), matching=doomed) == 1
    assert keys(table.read()) == [(JAN2, "P2", "AAA", 2), (JAN3, "P1", "AAA", 3)]


def test_delete_matching_on_a_literal_column(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1)))
    assert table.delete(matching=pa.table({"side": ["short"]})) == 0
    assert table.delete(matching=pa.table({"side": ["long"]})) == 1


def test_delete_with_neither_empties_the_table(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1), (JAN3, "P1", "AAA", 2)))
    assert table.delete() == 2
    assert table.read().num_rows == 0
    assert table.describe() is not None


def test_replace_where_is_idempotent_across_reruns(table: ParquetTable) -> None:
    table.insert(positions((JAN3, "P1", "AAA", 9)))
    day = positions((JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2))
    for _ in range(3):
        table.delete(within=Within("day", JAN2, JAN3))
        table.insert(day)
    assert sorted(keys(table.read()), key=str) == sorted([(JAN3, "P1", "AAA", 9), (JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2)], key=str)


def test_upsert_replaces_by_key_and_adds_the_rest(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2)))
    assert table.upsert(positions((JAN2, "P1", "BBB", 20), (JAN2, "P1", "CCC", 30))) == 2
    assert keys(table.read()) == [(JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 20), (JAN2, "P1", "CCC", 30)]


def test_insert_new_inserts_nothing_on_a_second_run(table: ParquetTable) -> None:
    rows = positions((JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2))
    assert table.insert_new(rows) == 2
    assert table.insert_new(rows) == 0
    assert table.insert_new(positions((JAN2, "P1", "BBB", 99), (JAN2, "P1", "CCC", 3))) == 1
    assert keys(table.read()) == [(JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2), (JAN2, "P1", "CCC", 3)]


def test_insert_appends_even_a_repeated_key(table: ParquetTable) -> None:
    rows = positions((JAN2, "P1", "AAA", 1))
    table.insert(rows)
    assert table.insert(rows) == 1
    assert table.read().num_rows == 2


def test_matching_by_key_needs_a_key(tmp_path: Path) -> None:
    keyless = ParquetTable(Root.at(tmp_path) / "t.parquet", arrow_schema(Position))
    with pytest.raises(ValueError, match="upsert matches rows by key"):
        keyless.upsert(positions((JAN2, "P1", "AAA", 1)))
    with pytest.raises(ValueError, match="insert_new matches rows by key"):
        keyless.insert_new(positions((JAN2, "P1", "AAA", 1)))


def test_locked_reads_the_rows_equal_on_each_column(table: ParquetTable) -> None:
    table.insert(positions((JAN2, "P1", "AAA", 1), (JAN2, "P2", "AAA", 2), (JAN3, "P1", "AAA", 3)))
    assert keys(table.locked(day=JAN2, portfolio="P1")) == [(JAN2, "P1", "AAA", 1)]
    assert table.locked(side="long").num_rows == 3
    assert table.locked(note="x").num_rows == 0


def test_a_file_missing_a_column_fails_on_read(table: ParquetTable) -> None:
    pq.write_table(pa.table({"day": [JAN2]}), table.file.path)
    with pytest.raises(ValueError, match="field names are not matching"):
        table.read()


def test_a_column_that_changed_type_fails_on_read(table: ParquetTable) -> None:
    pq.write_table(positions((JAN2, "P1", "AAA", 1)).set_column(3, "quantity", pa.array(["one"])), table.file.path)
    with pytest.raises(pa.ArrowInvalid, match="one"):
        table.read()


def test_insert_casts_rows_to_the_schema(table: ParquetTable) -> None:
    loose = positions((JAN2, "P1", "AAA", 1)).cast(pa.schema([field.with_nullable(nullable=True) for field in arrow_schema(Position)]))
    table.insert(loose)
    assert pq.read_table(table.file.path).schema.equals(arrow_schema(Position))


# ParquetWriter and ParquetDestination


def test_staged_writes_are_seen_inside_the_write_and_land_on_commit(tmp_path: Path) -> None:
    destination: Destination = ParquetDestination(Root.at(tmp_path))
    with destination.writing() as writer:
        first = writer.table("positions", Position, KEY)
        first.insert(positions((JAN2, "P1", "AAA", 1)))
        again = writer.table("positions", Position, KEY)
        assert again.insert_new(positions((JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2))) == 1
        assert not (tmp_path / "positions.parquet").exists()
        writer.commit()
    assert keys(ParquetTable(Root.at(tmp_path) / "positions.parquet", arrow_schema(Position), KEY).read()) == [(JAN2, "P1", "AAA", 1), (JAN2, "P1", "BBB", 2)]


def test_a_write_without_commit_keeps_nothing(tmp_path: Path) -> None:
    with ParquetDestination(Root.at(tmp_path)).writing() as writer:
        writer.table("positions", Position, KEY).insert(positions((JAN2, "P1", "AAA", 1)))
    assert list(tmp_path.iterdir()) == []


def test_a_staged_delete_of_a_landed_table_does_not_touch_it_until_commit(tmp_path: Path) -> None:
    ParquetTable(Root.at(tmp_path) / "positions.parquet", arrow_schema(Position), KEY).insert(positions((JAN2, "P1", "AAA", 1)))
    writer: Writer = ParquetWriter(Root.at(tmp_path))
    staged = writer.table("positions", Position, KEY)
    assert staged.delete() == 1
    assert staged.locked().num_rows == 0
    assert pq.read_table(tmp_path / "positions.parquet").num_rows == 1
    writer.commit()
    assert pq.read_table(tmp_path / "positions.parquet").num_rows == 0


def test_a_commit_lands_several_tables(tmp_path: Path) -> None:
    writer = ParquetWriter(Root.at(tmp_path))
    writer.table("a", Position, KEY).insert(positions((JAN2, "P1", "AAA", 1)))
    writer.table("b", Position, KEY).insert(positions((JAN2, "P1", "BBB", 2)))
    writer.commit()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.parquet", "b.parquet"]
    writer.commit()  # nothing left staged


# check_table


def column(name: str, kind: str, *, length: int | None = None, precision: int | None = None, scale: int | None = None, nullable: bool = True, **flags: bool) -> DestColumn:
    return DestColumn(name, kind, length, precision, scale, nullable, generated=flags.get("generated", False), defaulted=flags.get("defaulted", False))


def mssql(*found: DestColumn) -> TableSpec:
    return TableSpec("mssql", "dbo.positions", {item.name: item for item in found})


GOOD_MSSQL = (
    column("day", "DATE"),
    column("portfolio", "NVARCHAR", length=20),
    column("security_id", "VARCHAR", length=8),
    column("quantity", "BIGINT"),
    column("price", "DECIMAL", precision=18, scale=4),
    column("side", "VARCHAR", length=5),
    column("note", "NVARCHAR"),
)


def test_check_table_accepts_a_fitting_mssql_table() -> None:
    assert check_table(Position, mssql(*GOOD_MSSQL)) == []


def test_check_table_names_every_problem() -> None:
    spec = mssql(
        column("day", "DATE"),
        column("security_id", "INT"),
        column("quantity", "DECIMAL", precision=18, scale=2),
        column("price", "DECIMAL", precision=18, scale=2),
        column("side", "BIT"),
        column("note", "NVARCHAR", generated=True),
        column("loaded_by", "NVARCHAR", nullable=False),
        column("loaded_at", "DATETIME2", nullable=False, defaulted=True),
        column("id", "BIGINT", nullable=False, generated=True),
    )
    assert check_table(Position, spec) == [
        "portfolio: dbo.positions has no such column",
        "security_id: a INT column cannot hold a row's str values exactly",
        "quantity: DECIMAL(18,2) has a scale, which an int column does not need: use a scale of 0",
        "price: DECIMAL(18,2) keeps fewer decimal places than the row's 4",
        "side: a BIT column cannot hold a row's str values exactly",
        "note: dbo.positions fills it itself (identity, computed or virtual): leave it out of the row",
        "loaded_by: dbo.positions requires it, with no default, and the row leaves it out",
    ]


class Reading(Row):
    value: float
    flag: bool
    at: datetime


def test_check_table_oracle_rounding_and_booleans() -> None:
    spec = TableSpec("oracle", "FI.READINGS", {"value": column("value", "NUMBER", precision=18, scale=4), "flag": column("flag", "NUMBER", precision=3, scale=0), "at": column("at", "TIMESTAMP")})
    assert check_table(Reading, spec) == ["value: NUMBER(18,4) rounds a float: use BINARY_DOUBLE, or a Decimal column", "flag: a boolean in an Oracle NUMBER column is NUMBER(1)"]
    fitting = TableSpec("oracle", "FI.READINGS", {"value": column("value", "BINARY_DOUBLE"), "flag": column("flag", "NUMBER", precision=1, scale=0), "at": column("at", "DATE")})
    assert check_table(Reading, fitting) == []


def test_check_table_parquet_compares_arrow_types(table: ParquetTable) -> None:
    pq.write_table(pa.table({**{name: pa.array([], arrow_schema(Position).field(name).type) for name in arrow_schema(Position).names}, "quantity": pa.array([], pa.int32())}), table.file.path)
    spec = table.describe()
    assert spec is not None
    assert check_table(Position, spec) == ["quantity: the file holds int32, and the row declares int64"]


# check_values


def test_check_values_on_strings_counts_characters_or_bytes() -> None:
    rows = positions((JAN2, "Pé" * 4, "AAA", 1))
    spec = mssql(column("portfolio", "NVARCHAR", length=8))
    assert check_values(Position, spec, rows) == []
    in_bytes = TableSpec("oracle", "FI.POSITIONS", {"portfolio": DestColumn("portfolio", "VARCHAR2", 8, None, None, nullable=True, generated=False, defaulted=False, unit="bytes")})
    assert check_values(Position, in_bytes, rows) == ["portfolio: values up to 12 bytes, and the column holds 8"]


def test_check_values_on_nulls_ints_and_decimals() -> None:
    rows = positions((JAN2, "P1", "AAA", 300), (JAN2, "P1", "BBB", -1))
    spec = mssql(column("quantity", "TINYINT"), column("price", "DECIMAL", precision=4, scale=4), column("note", "NVARCHAR", nullable=False))
    assert check_values(Position, spec, rows) == [
        "quantity: values from -1 to 300, beyond TINYINT's 0 to 255",
        "price: values up to 1.5000, and DECIMAL(4,4) holds less than 1",
        "note: 2 nulls, and NVARCHAR column note is NOT NULL",
    ]
    assert check_values(Position, mssql(column("quantity", "NUMERIC", precision=3, scale=0)), rows) == []


def test_check_values_on_datetimes_without_fractions() -> None:
    def readings(*at: datetime) -> pa.Table:
        table, _ = conform(pa.table({"value": [1.0] * len(at), "flag": [True] * len(at), "at": list(at)}), Reading, name="readings")
        return table

    whole = readings(datetime(2026, 1, 2, 9, 30, tzinfo=UTC))
    fraction = readings(datetime(2026, 1, 2, 9, 30, 15, 500, tzinfo=UTC))
    assert check_values(Reading, mssql(column("at", "DATETIME2")), fraction) == []
    assert check_values(Reading, TableSpec("oracle", "FI.READINGS", {"at": column("at", "DATE")}), fraction) == ["at: fractions of a second, which DATE does not keep"]
    assert check_values(Reading, mssql(column("at", "SMALLDATETIME")), fraction) == ["at: fractions of a second, which SMALLDATETIME does not keep", "at: seconds, which SMALLDATETIME does not keep"]
    assert check_values(Reading, mssql(column("at", "SMALLDATETIME")), whole) == []


def test_check_values_skips_columns_the_table_or_rows_lack() -> None:
    rows = positions((JAN2, "P1", "AAA", 1)).drop_columns(["quantity"])
    assert check_values(Position, mssql(column("quantity", "TINYINT"), column("price", "DECIMAL", precision=18, scale=4)), rows) == []


@pytest.mark.parametrize(("dialect", "expected"), [("mssql", "[close]"), ("oracle", '"CLOSE"'), ("parquet", "close")])
def test_a_column_name_is_quoted_as_its_dialect_holds_it(dialect: Literal["mssql", "oracle", "parquet"], expected: str) -> None:
    assert quoted("close", dialect) == expected


@pytest.mark.parametrize("name", ["a]b", 'a"b', "a b", "1a", ""])
def test_a_name_that_is_not_an_identifier_is_never_quoted(name: str) -> None:
    with pytest.raises(ValueError, match="not a column name"):
        quoted(name, "mssql")


def test_check_table_catches_oracle_star_scale_for_int_and_allows_mssql_datetimeoffset() -> None:
    oracle_int = TableSpec("oracle", "FI.POS", {"quantity": column("quantity", "NUMBER", precision=None, scale=2)})

    class OnlyInt(Row):
        quantity: int

    assert check_table(OnlyInt, oracle_int) == ["quantity: NUMBER(*,2) has a scale, which an int column does not need: use a scale of 0"]
    assert check_table(Reading, mssql(column("value", "FLOAT"), column("flag", "BIT"), column("at", "DATETIMEOFFSET"))) == []


def test_check_values_enforces_decimal_scale_exceeding_precision_float32_and_mssql_date_ranges() -> None:
    class SmallRate(Row):
        rate: Annotated[Decimal, Precision(6, 6)]

    # Oracle NUMBER(4, 6) holds |x| < 10**(4-6) = 0.01
    rate_spec = TableSpec("oracle", "FI.RATES", {"rate": column("rate", "NUMBER", precision=4, scale=6)})
    ok_rates = conform(pa.table({"rate": pa.array([Decimal("0.009999")], pa.decimal128(6, 6))}), SmallRate, name="r")[0]
    too_big = conform(pa.table({"rate": pa.array([Decimal("0.010000")], pa.decimal128(6, 6))}), SmallRate, name="r")[0]
    assert check_values(SmallRate, rate_spec, ok_rates) == []
    assert check_values(SmallRate, rate_spec, too_big) == ["rate: values up to 0.010000, and NUMBER(4,6) holds less than 0.01"]

    # 32-bit float range for REAL and BINARY_FLOAT
    class Metric(Row):
        val: float

    huge_float = conform(pa.table({"val": [1e40]}), Metric, name="m")[0]
    fit_float = conform(pa.table({"val": [1e30]}), Metric, name="m")[0]
    assert check_values(Metric, mssql(column("val", "REAL")), fit_float) == []
    assert "32-bit float range" in check_values(Metric, mssql(column("val", "REAL")), huge_float)[0]
    assert "32-bit float range" in check_values(Metric, TableSpec("oracle", "FI.M", {"val": column("val", "BINARY_FLOAT")}), huge_float)[0]

    # SMALLDATETIME and DATETIME range checks for both date and datetime columns
    class Dated(Row):
        day: date
        at: datetime

    out_small = conform(pa.table({"day": [date(1899, 12, 31)], "at": [datetime(2080, 1, 1, tzinfo=UTC)]}), Dated, name="d")[0]
    out_dt = conform(pa.table({"day": [date(1752, 12, 31)], "at": [datetime(1752, 12, 31, tzinfo=UTC)]}), Dated, name="d")[0]
    in_small = conform(pa.table({"day": [date(2026, 1, 2)], "at": [datetime(2026, 1, 2, 9, 30, tzinfo=UTC)]}), Dated, name="d")[0]

    assert check_values(Dated, mssql(column("day", "SMALLDATETIME"), column("at", "SMALLDATETIME")), in_small) == []
    small_probs = check_values(Dated, mssql(column("day", "SMALLDATETIME"), column("at", "SMALLDATETIME")), out_small)
    assert len(small_probs) == 2
    assert all("SMALLDATETIME" in p for p in small_probs)

    dt_probs = check_values(Dated, mssql(column("day", "DATETIME"), column("at", "DATETIME")), out_dt)
    assert len(dt_probs) == 2
    assert all("DATETIME" in p for p in dt_probs)
