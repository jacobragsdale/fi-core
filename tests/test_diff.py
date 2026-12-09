"""`fi_core.diff` and `fi_core.data.shadow`: how two frames of one table differ, and the shadow report built on it."""

import json
import pickle
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fi_core.data import Precision, Row, conform, frame
from fi_core.data.shadow import ShadowRoute, failed, reconcile
from fi_core.diff import DIFF_COLUMNS, diff_frames


class Holding(Row):
    portfolio: str
    security_id: str
    quantity: int
    weight: float
    price: Annotated[Decimal, Precision(18, 4)]
    as_of: date
    grade: Literal["A", "B"] | None


BASE = {
    "portfolio": ["P1", "P1", "P2"],
    "security_id": ["S1", "S2", "S1"],
    "quantity": [10, 20, 30],
    "weight": [0.25, 0.5, 0.25],
    "price": [Decimal("1.5"), Decimal("2.5"), Decimal("3.5")],
    "as_of": [date(2026, 11, 5)] * 3,
    "grade": ["A", None, "B"],
}
KEY = ("portfolio", "security_id")


def holdings(**changes: list[object]) -> pd.DataFrame:
    return frame(conform(pd.DataFrame(BASE | changes), Holding, name="holdings")[0])


def test_equal_frames_are_the_same() -> None:
    found = diff_frames(holdings(), holdings(), key=KEY)

    assert found.same
    assert (found.before_rows, found.after_rows, found.matched, found.added, found.removed, found.changed) == (3, 3, 3, 0, 0, 0)
    assert list(found.diffs.columns) == list(DIFF_COLUMNS)
    assert found.diffs.empty


def test_row_order_and_column_order_do_not_matter() -> None:
    after = holdings().iloc[::-1]

    assert diff_frames(holdings(), after[list(reversed(after.columns))], key=KEY).same


def test_rows_are_matched_by_key_into_added_removed_and_changed() -> None:
    after = pd.concat([holdings().iloc[1:], holdings(portfolio=["P3"] * 3).iloc[:1]], ignore_index=True)
    after.loc[0, "quantity"] = 21

    found = diff_frames(holdings(), after, key=KEY)

    assert (found.matched, found.added, found.removed, found.changed) == (1, 1, 1, 1)
    assert found.columns == {"quantity": 1}
    rows = found.diffs.to_dict("records")
    assert [(row["kind"], json.loads(row["key"])) for row in rows] == [
        ("removed", {"portfolio": "P1", "security_id": "S1"}),
        ("added", {"portfolio": "P3", "security_id": "S1"}),
        ("changed", {"portfolio": "P1", "security_id": "S2"}),
    ]
    assert json.loads(rows[0]["before"]) == {"quantity": 10, "weight": 0.25, "price": "1.5000", "as_of": "2026-11-05T00:00:00", "grade": "A"}
    assert pd.isna(rows[0]["after"])
    assert (rows[2]["column"], rows[2]["before"], rows[2]["after"]) == ("quantity", "20", "21")


def test_a_row_changed_in_two_columns_counts_once_and_in_each_column() -> None:
    found = diff_frames(holdings(), holdings(quantity=[11, 20, 30], weight=[0.3, 0.5, 0.25]), key=KEY)

    assert found.changed == 1
    assert found.columns == {"quantity": 1, "weight": 1}
    assert len(found.diffs) == 2


def test_nulls_on_both_sides_are_equal_and_a_null_against_a_value_differs() -> None:
    assert diff_frames(holdings(), holdings(), key=KEY).same

    found = diff_frames(holdings(), holdings(grade=["A", "B", "B"]), key=KEY)

    assert found.columns == {"grade": 1}
    assert found.diffs[["before", "after"]].iloc[0].tolist() == ["null", '"B"']


def test_categoricals_with_different_categories_compare_by_value() -> None:
    before = holdings()
    after = before.assign(grade=before["grade"].astype(str).replace("nan", None).astype("category"))

    assert diff_frames(before, after, key=KEY).same


@pytest.mark.parametrize(
    ("tolerance", "changed"),
    [(0.0, {"weight": 1, "price": 1}), (1e-3, {}), ({"weight": 1e-3}, {"price": 1}), ({"price": 0.01}, {"weight": 1})],
    ids=["exact", "everywhere", "weight-only", "price-only"],
)
def test_floats_and_decimals_may_differ_by_a_tolerance(tolerance: float | dict[str, float], changed: dict[str, int]) -> None:
    after = holdings(weight=[0.2500001, 0.5, 0.25], price=[Decimal("1.5001"), Decimal("2.5"), Decimal("3.5")])

    assert diff_frames(holdings(), after, key=KEY, tolerance=tolerance).columns == changed


def test_a_tolerance_is_relative_for_large_values() -> None:
    before = holdings(weight=[1e9, 0.5, 0.25])

    assert diff_frames(before, holdings(weight=[1e9 + 100, 0.5, 0.25]), key=KEY, tolerance=1e-6).same
    assert not diff_frames(before, holdings(weight=[1e9 + 10_000, 0.5, 0.25]), key=KEY, tolerance=1e-6).same


def test_a_tolerance_never_applies_to_ints() -> None:
    assert diff_frames(holdings(), holdings(quantity=[11, 20, 30]), key=KEY, tolerance=5.0).columns == {"quantity": 1}


def test_a_repeated_key_is_refused() -> None:
    with pytest.raises(ValueError, match=r'after repeats keys \(portfolio, security_id\), e.g. {"portfolio": "P1", "security_id": "S1"}'):
        diff_frames(holdings(), holdings(security_id=["S1", "S1", "S1"]), key=KEY)


def test_different_columns_are_refused() -> None:
    with pytest.raises(ValueError, match="different columns"):
        diff_frames(holdings(), holdings().drop(columns="grade"), key=KEY)


def test_without_a_key_rows_are_a_multiset() -> None:
    before = holdings()
    after = pd.concat([before.iloc[1:], before.iloc[1:2]], ignore_index=True)

    found = diff_frames(before, after, key=())

    assert (found.matched, found.added, found.removed, found.changed) == (2, 1, 1, 0)
    assert sorted(found.diffs["kind"]) == ["added", "removed"]
    assert found.diffs["key"].isna().all()


def test_without_a_key_a_repeat_counts_each_copy() -> None:
    single = holdings().iloc[:1]

    found = diff_frames(single, pd.concat([single] * 3, ignore_index=True), key=())

    assert (found.matched, found.added) == (1, 2)
    assert diff_frames(single[["portfolio"]], single[["portfolio"]], key=()).same


def test_two_empty_frames_are_the_same() -> None:
    empty = holdings().iloc[0:0]

    assert diff_frames(empty, empty, key=KEY).same
    assert diff_frames(empty, empty, key=()).same


def test_the_diffs_save_as_parquet() -> None:
    found = diff_frames(holdings(), holdings(quantity=[11, 20, 30], portfolio=["P1", "P1", "P9"]), key=KEY)
    table = pa.Table.from_pandas(found.diffs, preserve_index=False)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)

    back = pq.read_table(pa.BufferReader(sink.getvalue()))

    assert back.schema.names == list(DIFF_COLUMNS)
    assert all(pa.types.is_string(field.type) or pa.types.is_large_string(field.type) for field in back.schema)
    assert back.num_rows == len(found.diffs)


def test_a_summary_has_counts_then_a_sample() -> None:
    after = holdings(quantity=[11, 21, 31], weight=[0.3, 0.6, 0.35])

    summary = diff_frames(holdings(), after, key=KEY).summary(sample=2)

    lines = summary.splitlines()
    assert lines[0] == "3 rows before, 3 after: 0 matched, 0 added, 0 removed, 3 changed (quantity: 3, weight: 3)"
    assert lines[1] == '  changed {"portfolio": "P1", "security_id": "S1"} quantity: 10 -> 11'
    assert lines[-1] == "  and 4 more differences"
    assert len(lines) == 4


def test_a_summary_without_a_key_shows_each_added_and_removed_row_whole() -> None:
    before = pd.DataFrame({"portfolio": ["P1", "P2"], "quantity": [10, 20]})
    after = pd.DataFrame({"portfolio": ["P1", "P3"], "quantity": [10, 30]})

    lines = diff_frames(before, after, key=()).summary().splitlines()

    assert sorted(lines[1:]) == ['  added {"portfolio": "P3", "quantity": 30}', '  removed {"portfolio": "P2", "quantity": 20}']


def test_a_utc_timestamp_is_json_with_its_offset() -> None:
    class Stamp(Row):
        item_id: str
        at: datetime

    before = frame(conform(pd.DataFrame({"item_id": ["A"], "at": [datetime(2026, 11, 5, 9, tzinfo=UTC)]}), Stamp, name="s")[0])
    after = before.assign(at=before["at"] + pd.Timedelta(seconds=1))

    assert diff_frames(before, after, key=("item_id",)).diffs["before"].tolist() == ['"2026-11-05T09:00:00+00:00"']


# shadow


ROUTE = ShadowRoute("sql", "files", {"weight": 1e-3})


def test_a_route_keeps_a_mapping_tolerance_as_sorted_pairs_and_pickles() -> None:
    route = ShadowRoute("sql", "files", {"weight": 1e-3, "price": 0.01})

    assert route.tolerance == (("price", 0.01), ("weight", 1e-3))
    assert route.tolerances == {"price": 0.01, "weight": 1e-3}
    assert pickle.loads(pickle.dumps(route)) == route  # noqa: S301 -- our own bytes
    assert ShadowRoute("sql", "files", 1).tolerance == 1.0


@pytest.mark.parametrize(
    ("primary", "shadow", "tolerance"),
    [("sql", "sql", 0.0), ("", "files", 0.0), ("sql", "files", -1.0), ("sql", "files", float("nan")), ("sql", "files", {"weight": float("inf")})],
    ids=["same-provider", "unnamed", "negative", "nan", "infinite-column"],
)
def test_a_route_is_refused_when_it_cannot_compare(primary: str, shadow: str, tolerance: float | dict[str, float]) -> None:
    with pytest.raises(ValueError, match="ShadowRoute"):
        ShadowRoute(primary, shadow, tolerance)


def test_reconcile_reports_the_primary_as_before_and_the_shadow_as_after() -> None:
    shadow = pd.concat([holdings().iloc[1:], holdings(portfolio=["P3"] * 3).iloc[:1]], ignore_index=True)
    shadow.loc[0, "weight"] = 0.5004
    shadow.loc[1, "quantity"] = 31

    report = reconcile(holdings(), shadow, dataset="holdings", route=ROUTE, key=KEY, as_of_date=date(2026, 11, 5))

    assert (report.dataset, report.primary, report.shadow, report.as_of_date) == ("holdings", "sql", "files", date(2026, 11, 5))
    assert (report.primary_rows, report.shadow_rows, report.matched_rows) == (3, 3, 1)
    assert (report.only_in_primary, report.only_in_shadow, report.value_diffs) == (1, 1, 1)
    assert not report.ok
    assert report.error is None
    changed = report.diffs[report.diffs["kind"] == "changed"].iloc[0]
    assert (changed["column"], changed["before"], changed["after"]) == ("quantity", "30", "31")


def test_reconcile_of_equal_frames_is_ok() -> None:
    assert reconcile(holdings(), holdings(), dataset="holdings", route=ROUTE, key=KEY).ok


def test_failed_keeps_the_primarys_rows_and_says_why() -> None:
    report = failed(holdings(), dataset="holdings", route=ROUTE, error=TimeoutError("the share did not answer"))

    assert (report.primary_rows, report.shadow_rows, report.only_in_primary, report.matched_rows) == (3, 0, 3, 0)
    assert report.error == "TimeoutError: the share did not answer"
    assert not report.ok
    assert list(report.diffs.columns) == list(DIFF_COLUMNS)


def test_an_int_past_two_to_the_53_stays_exact_beside_an_added_row() -> None:
    class Big(Row):
        item_id: str
        n: int

    before = frame(conform(pd.DataFrame({"item_id": ["A"], "n": [2**53 + 1]}), Big, name="big")[0])
    after = frame(conform(pd.DataFrame({"item_id": ["A", "B"], "n": [2**53 + 3, 1]}), Big, name="big")[0])

    found = diff_frames(before, after, key=("item_id",))

    assert found.columns == {"n": 1}
    assert found.diffs[found.diffs["kind"] == "changed"][["before", "after"]].iloc[0].tolist() == [str(2**53 + 1), str(2**53 + 3)]
