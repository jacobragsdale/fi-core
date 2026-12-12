"""The loader and its layers: datasets loaded as a graph, through fake sources, layers and a fake cache."""

import contextvars
import itertools
import json
import logging
import pickle
import socket
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, cast, override

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pytest
from pydantic import AfterValidator, Field

from fi_core.data import AS_OF, Cursor, Dataset, Http, Provider, Row, ShadowReport, ShadowRoute, TooManyRowsError, Transient, arrow_schema, compute, scope
from fi_core.data.dataset import FetchContext, Part
from fi_core.data.graph import checked, distinct, field_type, fits
from fi_core.data.layers import FolderLayer, Patched, Patches, SnapshotLayer, first_date
from fi_core.data.loader import DatasetRead, Loaded, Loader, Policy, Reads, TaskGroup, load_all
from fi_core.data.source import Bind, Columns, Source
from fi_core.environments import Environment, open_loader
from fi_core.errors import InvalidData, NotReady, SchemaError, Unavailable
from fi_core.files import FileSource
from fi_core.storage import Root

AS_OF_DATE = date(2026, 12, 1)
NOW = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
SCOPE: dict[str, Bind] = {"as_of_date": AS_OF_DATE}


class Holding(Row):
    portfolio_id: str
    item_id: str
    qty: int


class Price(Row):
    item_id: str
    price: Annotated[float, Field(gt=0)]


class Item(Row):
    item_id: str
    name: str | None = None


class Listing(Row):
    item_id: str
    venue: str | None
    """Nullable without a default."""


class Stamp(Row):
    day: date
    count: int


type Query = str | Http
type Answer = Callable[[Query, Mapping[str, Bind]], pa.Table | Columns]


@dataclass(frozen=True)
class Call:
    query: Query
    binds: dict[str, Bind]
    transaction: int | None


@dataclass
class FakeSource:
    """Answers each fetch with `answer`, and records it with the read-only transaction it ran in, if any."""

    answer: Answer
    calls: list[Call] = field(default_factory=list)
    transaction: int | None = None
    opened: Callable[[], int] = field(default_factory=lambda: itertools.count(1).__next__)

    def fetch(self, query: Query, binds: Mapping[str, Bind], /) -> pa.Table | Columns:
        self.calls.append(Call(query, dict(binds), self.transaction))
        return self.answer(query, binds)

    @contextmanager
    def read_only(self) -> Generator[FakeSource]:
        yield replace(self, transaction=self.opened())

    def queries(self) -> list[Query]:
        return [call.query for call in self.calls]


@dataclass
class Flaky(FakeSource):
    """Raises each of `failures` in turn, then answers."""

    failures: list[Exception] = field(default_factory=list)

    @override
    def fetch(self, query: Query, binds: Mapping[str, Bind], /) -> pa.Table | Columns:
        self.calls.append(Call(query, dict(binds), self.transaction))
        if self.failures:
            raise self.failures.pop(0)
        return self.answer(query, binds)


@dataclass(frozen=True)
class FakeResponse:
    status_code: int
    body: object

    def json(self) -> object:
        return self.body


@dataclass
class FakeHttp:
    """An HTTP source, opened: what a fetch function reads through."""

    pages: Mapping[str, object]
    asked: list[tuple[str, str, object]] = field(default_factory=list)

    def get(self, url: str, *, params: Mapping[str, str] | None = None) -> FakeResponse:
        self.asked.append(("GET", url, dict(params or {})))
        return FakeResponse(200, self.pages[url])

    def post(self, url: str, *, json: object = None, params: Mapping[str, str] | None = None) -> FakeResponse:  # noqa: ARG002 -- the protocol's signature
        self.asked.append(("POST", url, json))
        return FakeResponse(200, self.pages[url])

    def fetch(self, query: Query, binds: Mapping[str, Bind], /) -> pa.Table | Columns:
        msg = f"only fetch functions read here, not {query!r} with {binds}"
        raise AssertionError(msg)

    @contextmanager
    def read_only(self) -> Generator[FakeHttp]:
        yield self


@dataclass
class Bounded(FakeSource):
    """A source that takes a dataset's own limits."""

    limits: list[tuple[float | None, int | None]] = field(default_factory=list)

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> Source:
        self.limits.append((timeout_s, max_rows))
        return self


@dataclass
class DictCache:
    name: str = "memory"
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)

    def get(self, key: str, dataset: Dataset) -> pd.DataFrame | None:  # noqa: ARG002 -- the protocol's signature
        return self.frames.get(key)

    def put(self, key: str, dataset: Dataset, frame: pd.DataFrame) -> None:  # noqa: ARG002 -- the protocol's signature
        self.frames[key] = frame


HOLDINGS = {"P1": [("A", 1), ("B", 2)], "P2": [("B", 3)], "P3": [("C", 4)]}
PRICES = {"A": 10.0, "B": 20.0, "C": 30.0, "Z": 99.0}


def holdings(binds: Mapping[str, Bind]) -> Columns:
    rows = [(portfolio, item, qty) for portfolio in cast("tuple[str, ...]", binds["portfolios"]) for item, qty in HOLDINGS.get(portfolio, [])]
    return {"portfolio_id": [row[0] for row in rows], "item_id": [row[1] for row in rows], "qty": [row[2] for row in rows]}


def prices(ids: tuple[str, ...]) -> Columns:
    known = [item for item in ids if item in PRICES]
    return {"item_id": list(known), "price": [PRICES[item] for item in known]}


def answers(query: Query, binds: Mapping[str, Bind]) -> pa.Table | Columns:
    """The fake database: each query by name."""
    match query:
        case "holdings" | "cash":
            return holdings(binds)
        case "prices":
            return prices(cast("tuple[str, ...]", binds.get("item_ids", tuple(PRICES))))
        case "extra":
            return {"item_id": ["Z"], "name": ["zed"]}
        case "stamp":
            return {"day": [binds["day"]], "count": [binds["count"]]}
        case _:
            msg = f"no such query {query!r}"
            raise AssertionError(msg)


def database() -> FakeSource:
    return FakeSource(answers)


def returning(rows: Columns) -> FakeSource:
    return FakeSource(lambda _query, _binds: rows)


def no_wait(_attempt: int) -> float:
    return 0.0


HOLDINGS_SET = Dataset("holdings", Holding, key=("portfolio_id", "item_id"), source="db", query="holdings", per="portfolio_id")
PRICES_SET = Dataset("prices", Price, key=("item_id",), source="db", query="prices")
PRICED = Dataset("priced", Price, key=("item_id",), source="db", query="prices", needs={"item_ids": list[str]})


def run(loader: Loader, *datasets: Dataset, portfolios: tuple[str, ...] = (), **options: object) -> Loaded:
    return load_all(loader, {dataset.name: dataset for dataset in datasets}, SCOPE, portfolios=portfolios, **options)  # ty: ignore[invalid-argument-type] -- the test passes load_all's own keywords


# The graph and its needs


def test_column_union_and_compute_fill_needs_in_load_order() -> None:
    db = database()
    extra = Dataset("extra", Item, key=("item_id",), source="db", query="extra")
    priced = PRICED.given(item_ids=HOLDINGS_SET["item_id"] | extra["item_id"])
    stamp = Dataset("stamp", Stamp, source="db", query="stamp", needs={"day": date, "count": int}).given(day=compute(lambda day: day, AS_OF), count=compute(len, priced))

    loaded = run(Loader({"db": db}, clock=lambda: NOW), stamp, priced, extra, HOLDINGS_SET, portfolios=("P1", "P2", "P3"))

    order = db.queries()
    assert order.index("prices") > max(order.index("holdings"), order.index("extra"))
    assert order[-1] == "stamp"
    [asked] = [call for call in db.calls if call.query == "prices"]
    assert asked.binds == {"as_of_date": AS_OF_DATE, "item_ids": ("A", "B", "C", "Z")}
    assert loaded.frames["stamp"].to_dict("records") == [{"day": pd.Timestamp(AS_OF_DATE), "count": 4}]
    assert loaded.frames["priced"]["price"].tolist() == [10.0, 20.0, 30.0, 99.0]
    assert loaded.reads["priced"] == loaded.reads["priced"].model_copy(update={"source": "db", "provider": None, "layer": "source", "rows": 4, "fetched_at": NOW})


def test_a_column_fills_only_a_list_of_its_type() -> None:
    with pytest.raises(TypeError, match="cannot fill"):
        Dataset("d", Price, source="db", query="q", needs={"qtys": list[str]}).given(qtys=HOLDINGS_SET["qty"])
    widened = Dataset("d", Price, source="db", query="q", needs={"qtys": list[float]}).given(qtys=HOLDINGS_SET["qty"])
    assert widened.depends_on() == ("holdings",)


def test_a_cycle_is_refused() -> None:
    first = Dataset("first", Price, source="db", query="prices", needs={"item_ids": list[str]})
    second = Dataset("second", Price, source="db", query="prices", needs={"item_ids": list[str]}).given(item_ids=first["item_id"])
    first = first.given(item_ids=second["item_id"])
    with pytest.raises(TypeError, match="cycle: first -> second -> first"):
        run(Loader({"db": database()}), first, second)


def test_a_fill_from_a_dataset_the_run_does_not_load_is_refused() -> None:
    with pytest.raises(TypeError, match="reads holdings, which the run does not load"):
        run(Loader({"db": database()}), PRICED.given(item_ids=HOLDINGS_SET["item_id"]))


def test_a_need_the_scope_binds_is_refused() -> None:
    regional = Dataset("regional", Price, source="db", query="prices", needs={"region": str}).given(region=compute(lambda: "emea"))
    with pytest.raises(TypeError, match=r"needs \['region'\] are binds the run's scope gives"):
        load_all(Loader({"db": database()}), {"regional": regional}, {**SCOPE, "region": "emea"})


def test_an_unfilled_need_is_refused() -> None:
    with pytest.raises(TypeError, match=r"needs \['item_ids'\] are not filled"):
        run(Loader({"db": database()}), PRICED)


def test_a_failing_fill_names_its_need() -> None:
    def boom(_frame: pd.DataFrame) -> list[str]:
        msg = "no ids"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="no ids") as caught:
        run(Loader({"db": database()}), PRICES_SET, PRICED.given(item_ids=compute(boom, PRICES_SET)))
    assert any("while filling need item_ids of dataset priced" in note for note in caught.value.__notes__)


def test_a_fill_of_the_wrong_type_is_refused_when_it_returns() -> None:
    with pytest.raises(TypeError, match="need item_ids is list"):
        run(Loader({"db": database()}), PRICES_SET, PRICED.given(item_ids=compute(lambda frame: frame["price"].tolist(), PRICES_SET)))


def test_distinct_preserves_first_seen_order_and_drops_nulls_for_series_and_indexes() -> None:
    series = pd.Series(["B", None, "A", "B", pd.NA, "C"], dtype="str")
    index = pd.Index(["C", None, "D", "A"])
    nullable_ints = pd.Series(pd.array([2, None, 1, 2], dtype="Int64"))

    assert distinct([series, index]) == ["B", "A", "C", "D"]
    assert distinct([nullable_ints]) == [2, 1]
    assert all(type(value) is int for value in distinct([nullable_ints]))


# Declaring datasets


class Frames:
    prices = Dataset("", Price, source="db", query="prices")
    named = Dataset("kept", Price, source="db", query="prices")

    def __init__(self, frames: Mapping[str, pd.DataFrame]) -> None:
        self.frames = frames


def test_a_dataset_is_named_for_its_attribute_and_reads_as_its_frame() -> None:
    assert (Frames.prices.name, Frames.named.name) == ("prices", "kept")
    frame = pd.DataFrame({"item_id": ["A"]})
    assert Frames({"prices": frame}).prices is frame


@pytest.mark.parametrize(
    ("declare", "error", "match"),
    [
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", providers={"a": Provider("db", "q")}), TypeError, "not both", id="source-and-providers"),
        pytest.param(lambda: Dataset("d", Price, source="db"), TypeError, "give both source and query", id="no-query"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", default_provider="a"), ValueError, "requires providers", id="default-without-providers"),
        pytest.param(lambda: Dataset("d", Price, providers={"a": Provider("db", "q")}, default_provider="b"), ValueError, "not one of its providers", id="unknown-default"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", key=("sku",)), TypeError, r"key names \['sku'\]", id="key"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", per="portfolio_id"), TypeError, "per='portfolio_id' is not a field", id="per"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", needs={"ids": dict[str, str]}), TypeError, "a need is one of", id="need-type"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", needs={"portfolios": list[str]}), TypeError, "binds the run's scope gives", id="reserved-need"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", needs={"a": list[str], "b": list[str]}), TypeError, "two list needs", id="two-lists"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", batch_on="portfolios"), TypeError, "needs per", id="batch-on-portfolios"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", needs={"a": str}, batch_on="a"), TypeError, "not one of its list needs", id="batch-on-scalar"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q").given(ids=HOLDINGS_SET["item_id"]), TypeError, r"no need named \['ids'\]", id="unknown-fill"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", batch_size=0), ValueError, "positive", id="batch-size"),
        pytest.param(lambda: Dataset("d", Price, source="db", query="q", max_invalid=1.5), ValueError, "from 0 to 1", id="max-invalid"),
        pytest.param(lambda: Provider("db", "q", max_rows=0), ValueError, "positive", id="provider-limit"),
        pytest.param(lambda: Provider("db", "q", rename={"a": "price", "b": "price"}), ValueError, "more than one column to the same field", id="rename"),
    ],
)
def test_a_dataset_is_refused_as_declared(declare: Callable[[], object], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        declare()


# Batching


def test_a_list_need_is_sent_in_batches_of_the_nearest_batch_size() -> None:
    db = database()
    loader = Loader({"db": db}, policies={"db": Policy(batch_size=1)})
    rows = loader.load(PRICED, as_of_date=AS_OF_DATE, item_ids=["A", "B", "C"])
    assert sorted(cast("tuple[str, ...]", call.binds["item_ids"]) for call in db.calls) == [("A",), ("B",), ("C",)]
    assert sorted(rows["item_id"]) == ["A", "B", "C"]

    db.calls.clear()
    loader.load(replace(PRICED, batch_size=2), as_of_date=AS_OF_DATE, item_ids=["A", "B", "C"])
    assert sorted(cast("tuple[str, ...]", call.binds["item_ids"]) for call in db.calls) == [("A", "B"), ("C",)]
    assert loader.batch_size(replace(PRICED, providers={"p": Provider("db", "prices", batch_size=3)}, source=None, query=None)) == 3


def test_an_empty_list_need_asks_nothing() -> None:
    db = database()
    rows = Loader({"db": db}).load(PRICED, as_of_date=AS_OF_DATE, item_ids=[])
    assert (db.calls, list(rows.columns), len(rows)) == ([], ["item_id", "price"], 0)


def test_load_checks_each_need_against_its_type() -> None:
    loader = Loader({"db": database()})
    with pytest.raises(TypeError, match="missing its need 'item_ids'"):
        loader.load(PRICED, as_of_date=AS_OF_DATE)
    with pytest.raises(TypeError, match="need item_ids is list"):
        loader.load(PRICED, as_of_date=AS_OF_DATE, item_ids=[1, 2])


def test_datasets_with_per_share_a_read_only_transaction_per_batch() -> None:
    db = database()
    cash = Dataset("cash", Holding, key=("portfolio_id", "item_id"), source="db", query="cash", per="portfolio_id")
    loaded = run(Loader({"db": db}, policies={"db": Policy(batch_size=2)}), HOLDINGS_SET, cash, portfolios=("P1", "P2", "P3", "P1"))

    by_transaction: dict[int | None, set[tuple[Query, object]]] = {}
    for call in db.calls:
        by_transaction.setdefault(call.transaction, set()).add((call.query, call.binds["portfolios"]))
    assert sorted(by_transaction.values(), key=len) == sorted([{("holdings", ("P1", "P2")), ("cash", ("P1", "P2"))}, {("holdings", ("P3",)), ("cash", ("P3",))}], key=len)
    assert None not in by_transaction
    assert len(loaded.frames["cash"]) == len(loaded.frames["holdings"]) == 4
    assert loaded.portfolios == ["P1", "P2", "P3"]


def test_a_dataset_with_per_from_a_whole_file_is_cut_to_the_portfolios(tmp_path: Path) -> None:
    pd.DataFrame(holdings({"portfolios": ("P1", "P2", "P3")})).to_csv(tmp_path / "holdings.csv", index=False)
    filed = HOLDINGS_SET.file(tmp_path / "holdings.csv")
    loader = Loader({"file": FileSource()})

    loaded = run(loader, filed, portfolios=("P1", "P3"))
    assert loaded.frames["holdings"]["portfolio_id"].tolist() == ["P1", "P1", "P3"]
    assert loaded.reads["holdings"].source == f"file:{tmp_path / 'holdings.csv'}"
    assert loader.batch_size(filed) is None
    assert loader.load(filed, as_of_date=AS_OF_DATE, portfolios=["P2"])["item_id"].tolist() == ["B"]


# Rules across fetches


def test_no_rows_is_not_ready_without_per_and_allowed_with_it() -> None:
    nothing = returning({"portfolio_id": [], "item_id": [], "qty": []})
    loader = Loader({"db": nothing})
    with pytest.raises(NotReady, match=f"no rows for {AS_OF_DATE}"):
        loader.load(replace(HOLDINGS_SET, per=None, batch_on=None), as_of_date=AS_OF_DATE)
    assert loader.load(HOLDINGS_SET, as_of_date=AS_OF_DATE, portfolios=["P1"]).empty
    with pytest.raises(InvalidData, match="declares empty='error'"):
        loader.load(replace(HOLDINGS_SET, empty="error"), as_of_date=AS_OF_DATE, portfolios=["P1"])


def test_drop_keeps_invalid_rows_aside_up_to_max_invalid() -> None:
    lenient = replace(PRICES_SET, on_invalid="drop", max_invalid=0.5)
    loader = Loader({"db": returning({"item_id": ["A", "B", "C", "D"], "price": ["1.5", "x", "-2", "4"]})})

    loaded = run(loader, lenient)
    assert loaded.frames["prices"]["item_id"].tolist() == ["A", "D"]
    assert loaded.dropped["prices"]["item_id"].tolist() == ["B", "C"]
    assert loaded.reads["prices"].dropped == 2

    with pytest.raises(InvalidData, match=r"2 of 4 rows fail validation, more than its max_invalid of 25\.00%") as caught:
        run(loader, replace(lenient, max_invalid=0.25))
    assert caught.value.failures is not None
    assert len(caught.value.failures) == 2


def test_a_key_returned_by_two_batches_fails_or_drops() -> None:
    always_a = returning({"item_id": ["A"], "price": [1.0]})
    loader = Loader({"db": always_a}, policies={"db": Policy(batch_size=1)})
    with pytest.raises(InvalidData, match=r"duplicate .* across batches"):
        loader.load(PRICED, as_of_date=AS_OF_DATE, item_ids=["A", "B"])

    dropping = replace(PRICED, on_invalid="drop", max_invalid=1.0, empty="allow")
    loaded = run(loader, PRICES_SET, dropping.given(item_ids=compute(lambda: ["A", "B"])))
    assert loaded.frames["priced"].empty
    assert loaded.dropped["priced"]["reason"].tolist() == ["item_id returned by more than one batch"] * 2


def test_check_takes_the_frame_or_the_frame_and_the_date() -> None:
    seen: list[tuple[int, date]] = []
    loader = Loader({"db": database()})

    loader.load(replace(PRICES_SET, check=lambda frame, day: seen.append((len(frame), day))), as_of_date=AS_OF_DATE)
    assert seen == [(4, AS_OF_DATE)]

    def disagrees(_frame: pd.DataFrame) -> None:
        msg = "prices disagree"
        raise ValueError(msg)

    with pytest.raises(InvalidData, match="its check failed: prices disagree") as caught:
        loader.load(replace(PRICES_SET, check=disagrees))
    assert isinstance(caught.value.__cause__, ValueError)

    def unlanded(_frame: pd.DataFrame) -> None:
        msg = "the close has not landed"
        raise NotReady(msg)

    with pytest.raises(NotReady, match="has not landed"):
        loader.load(replace(PRICES_SET, check=unlanded))
    with pytest.raises(TypeError, match="takes as_of_date, and the run's scope gives none"):
        loader.load(replace(PRICES_SET, check=lambda _frame, _day: None))


# Providers


def test_rename_by_dot_path_flattens_nested_records_then_transform_runs() -> None:
    nested = pa.Table.from_pylist([{"ticker": "A", "quote": {"close": 1.5, "open": {"value": 1.0}}}])
    quotes = Dataset(
        "quotes",
        Price,
        providers={"api": Provider("api", "/quotes", rename={"ticker": "item_id", "quote.close": "price"}, transform=lambda table: table.drop_columns(["quote.open.value"]))},
        extra_columns="forbid",
    )
    source = FakeSource(lambda _query, _binds: nested)
    assert Loader({"api": source}).load(quotes).to_dict("records") == [{"item_id": "A", "price": 1.5}]

    clashing = replace(quotes, providers={"api": Provider("api", "/quotes", rename={"ticker": "item_id", "quote.close": "quote.open.value"})})
    with pytest.raises(InvalidData, match="more than one column is named"):
        Loader({"api": FakeSource(lambda _query, _binds: nested.append_column("item_id", pa.array(["B"])))}).load(clashing)


def two_vendors() -> tuple[Dataset, FakeSource, FakeSource]:
    vendor_a, vendor_b = returning(prices(("A", "B"))), returning({"item_id": ["A", "B"], "price": [10.0, 21.0]})
    dataset = Dataset("prices", Price, key=("item_id",), providers={"a": Provider("a", "prices"), "b": Provider("b", "prices")})
    return dataset, vendor_a, vendor_b


@pytest.mark.parametrize(
    ("options", "chosen"),
    [
        pytest.param({}, "a", id="first-declared"),
        pytest.param({"default_provider": "b"}, "b", id="environment-default"),
        pytest.param({"default_provider": "c"}, "a", id="default-it-lacks"),
        pytest.param({"providers": {"prices": "b"}, "default_provider": "a"}, "b", id="routed"),
    ],
)
def test_the_provider_is_chosen_by_route_then_default(options: dict[str, object], chosen: str) -> None:
    dataset, vendor_a, vendor_b = two_vendors()
    loader = Loader({"a": vendor_a, "b": vendor_b}, reads=Reads(), clock=lambda: NOW, **options)  # ty: ignore[invalid-argument-type] -- Loader's own keywords
    loader.load(dataset)
    assert (len(vendor_a.calls), len(vendor_b.calls)) == ((1, 0) if chosen == "a" else (0, 1))
    assert loader.reads is not None
    assert loader.reads.get("prices") == DatasetRead(source=chosen, provider=chosen, fetched_at=NOW)


def test_a_dataset_pinned_to_a_provider_and_unknown_providers() -> None:
    dataset, vendor_a, vendor_b = two_vendors()
    Loader({"a": vendor_a, "b": vendor_b}).load(dataset.using("b"))
    assert (len(vendor_a.calls), len(vendor_b.calls)) == (0, 1)
    with pytest.raises(LookupError, match="no provider 'c'"):
        Loader({"a": vendor_a}, providers={"prices": "c"}).load(dataset)
    with pytest.raises(LookupError, match="declares a single source"):
        PRICES_SET.provider("a")
    with pytest.raises(LookupError, match="reads from b, which is not defined"):
        Loader({"a": vendor_a}).load(dataset.using("b"))


# Shadow


def test_a_shadow_is_compared_and_never_returned() -> None:
    dataset, vendor_a, vendor_b = two_vendors()
    reports: list[ShadowReport] = []
    loader = Loader({"a": vendor_a, "b": vendor_b}, providers={"prices": ShadowRoute("a", "b")}, on_shadow=reports.append)

    assert loader.load(dataset, as_of_date=AS_OF_DATE)["price"].tolist() == [10.0, 20.0]
    [report] = reports
    assert (report.matched_rows, report.value_diffs, report.ok, report.as_of_date) == (1, 1, False, AS_OF_DATE)
    assert report.diffs[["key", "column", "before", "after"]].to_dict("records")[0]["column"] == "price"

    reports.clear()
    within = Loader({"a": vendor_a, "b": vendor_b}, providers={"prices": ShadowRoute("a", "b", atol={"price": 1.0})}, on_shadow=reports.append)
    loaded = run(within, dataset)
    assert reports[0].ok
    assert loaded.shadow["prices"].ok
    assert (loaded.reads["prices"].shadow_diffs, loaded.reads["prices"].shadow_error) == (0, None)


def test_a_failing_shadow_is_reported_not_raised() -> None:
    dataset, vendor_a, _ = two_vendors()
    broken = Flaky(answers, failures=[RuntimeError("vendor b is down")])
    loader = Loader({"a": vendor_a, "b": broken}, providers={"prices": ShadowRoute("a", "b")})

    loaded = run(loader, dataset)
    assert loaded.frames["prices"]["price"].tolist() == [10.0, 20.0]
    assert loaded.shadow["prices"].error == "RuntimeError: vendor b is down"
    assert (loaded.shadow["prices"].primary_rows, loaded.reads["prices"].shadow_diffs) == (2, None)
    assert loaded.reads["prices"].shadow_error == "RuntimeError: vendor b is down"
    assert DatasetRead.model_validate_json(loaded.reads["prices"].model_dump_json()) == loaded.reads["prices"]
    with pytest.raises(LookupError, match="no provider 'c'"):
        Loader({"a": vendor_a}, providers={"prices": ShadowRoute("a", "c")}).load(dataset)


def test_compare_loads_both_providers() -> None:
    dataset, vendor_a, vendor_b = two_vendors()
    report = Loader({"a": vendor_a, "b": vendor_b}).compare(dataset, ShadowRoute("a", "b"), as_of_date=AS_OF_DATE)
    assert (report.primary, report.shadow, report.value_diffs) == ("a", "b", 1)


# Cache


def test_a_cacheable_dataset_is_answered_from_the_cache() -> None:
    db, cache = database(), DictCache()
    cached = replace(PRICES_SET, cacheable=True)
    loader = Loader({"db": db}, cache=cache)

    first = loader.load(cached, as_of_date=AS_OF_DATE)
    pd.testing.assert_frame_equal(loader.load(cached, as_of_date=AS_OF_DATE), first)
    assert len(db.calls) == 1
    loader.load(cached, as_of_date=AS_OF_DATE, fresh=True)
    loader.load(cached, as_of_date=date(2026, 12, 2))
    loader.load(PRICES_SET, as_of_date=AS_OF_DATE)
    assert len(db.calls) == 4
    assert len(cache.frames) == 2

    loaded = run(loader, cached)
    assert loaded.reads["prices"].layer == "cache:memory"
    assert len(db.calls) == 4


def test_a_load_that_fails_its_check_is_not_cached() -> None:
    cache = DictCache()

    def refuse(_frame: pd.DataFrame) -> None:
        msg = "no"
        raise ValueError(msg)

    with pytest.raises(InvalidData):
        Loader({"db": database()}, cache=cache).load(replace(PRICES_SET, cacheable=True, check=refuse))
    assert cache.frames == {}


# Layers and patches


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_a_folder_layer_answers_its_datasets_from_files(tmp_path: Path) -> None:
    pd.DataFrame({"item_id": ["A"], "price": ["1.25"]}).to_csv(tmp_path / "prices.csv", index=False)
    write_json(tmp_path / "fixture.json", {"as_of_date": "2026-11-30"})
    layer, db = FolderLayer(Root.at(tmp_path)), database()

    loaded = run(Loader({"db": db, "file": FileSource()}), PRICES_SET, HOLDINGS_SET, layers=[layer], portfolios=("P3",))
    assert loaded.frames["prices"].to_dict("records") == [{"item_id": "A", "price": 1.25}]
    assert loaded.reads["prices"].layer == f"folder:{tmp_path}"
    assert loaded.reads["prices"].source == f"file:{tmp_path / 'prices.csv'}"
    assert db.queries() == ["holdings"]
    assert (layer.as_of_date(), first_date([layer])) == (date(2026, 11, 30), date(2026, 11, 30))

    assert Loader({"db": db, "file": FileSource()}, layers=[layer]).load(PRICES_SET)["price"].tolist() == [1.25]
    assert FolderLayer(Root.at(tmp_path / "elsewhere")).as_of_date() is None


def test_a_snapshot_layer_reads_inputs_as_the_row_is_now(tmp_path: Path) -> None:
    run_folder = Root.at(tmp_path / "run-1")
    (run_folder / "inputs").make_dir()
    (run_folder / "inputs" / "items.parquet").write_arrow_table(pa.table({"item_id": ["A", "B"]}))
    write_json(tmp_path / "run-1" / "run.json", {"as_of_date": "2026-11-27"})
    items = Dataset("items", Item, key=("item_id",), source="db", query="extra")
    layer = SnapshotLayer(run_folder)

    loaded = run(Loader({"db": database()}), items, layers=[layer])
    assert loaded.frames["items"]["name"].isna().all()
    assert loaded.reads["items"] == DatasetRead(layer="run:run-1", rows=2, seconds=loaded.reads["items"].seconds)
    assert layer.as_of_date() == date(2026, 11, 27)

    write_json(tmp_path / "run-1" / "run.json", {})
    with pytest.raises(ValueError, match="has no as_of_date"):
        layer.as_of_date()


def test_patches_upsert_and_delete_by_key_as_each_dataset_lands(tmp_path: Path) -> None:
    pd.DataFrame({"item_id": ["B", "Y"], "price": ["21", "5"]}).to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame({"item_id": ["A"]}).to_csv(tmp_path / "prices.delete.csv", index=False)
    patches = Patches([Root.at(tmp_path)])
    priced = PRICED.given(item_ids=PRICES_SET["item_id"])

    db = database()
    loaded = run(Loader({"db": db}), PRICES_SET, priced, patches=patches)
    expected = {"B": 21.0, "C": 30.0, "Z": 99.0, "Y": 5.0}
    assert dict(zip(loaded.frames["prices"]["item_id"], loaded.frames["prices"]["price"], strict=True)) == expected
    assert [call.binds["item_ids"] for call in db.calls if "item_ids" in call.binds] == [("B", "C", "Z", "Y")]  # its need saw the patched frame
    assert loaded.patches == [Patched(folder=str(tmp_path), dataset="prices", upserted=2, deleted=1)]


@pytest.mark.parametrize(
    ("name", "content", "error", "match"),
    [
        pytest.param("pricez.csv", "item_id,price\nA,1\n", LookupError, "names no dataset the run reads", id="misspelled"),
        pytest.param("prices.csv", "item_id,cost\nA,1\n", InvalidData, r"has no columns \['cost'\]", id="unknown-column"),
        pytest.param("prices.csv", "price\n1\n", InvalidData, "needs its key columns", id="no-key"),
        pytest.param("prices.csv", "item_id,price\nA,-1\n", InvalidData, "price", id="invalid"),
    ],
)
def test_a_bad_patch_is_refused(tmp_path: Path, name: str, content: str, error: type[Exception], match: str) -> None:
    (tmp_path / name).write_text(content, encoding="utf-8")
    with pytest.raises(error, match=match):
        run(Loader({"db": database()}), PRICES_SET, patches=Patches([Root.at(tmp_path)]))


def test_patches_must_be_a_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="is not a folder"):
        Patches([Root.at(tmp_path / "missing")]).check(["prices"])


# Retries and the deadline


def test_a_transient_failure_is_retried_after_the_longer_of_backoff_and_retry_after() -> None:
    flaky = Flaky(answers, failures=[Transient("reset"), Transient("throttled", retry_after_s=5.0)])
    slept: list[float] = []
    loader = Loader({"db": flaky}, policies={"db": Policy(retries=2)}, wait=lambda attempt: float(attempt + 1), sleep=slept.append, reads=Reads())

    assert len(loader.load(PRICES_SET)) == 4
    assert slept == [1.0, 5.0]
    assert loader.reads is not None
    assert loader.reads.get("prices") is not None
    assert cast("DatasetRead", loader.reads.get("prices")).retries == 2


def test_spent_retries_are_unavailable_from_the_transient() -> None:
    flaky = Flaky(answers, failures=[Transient("reset"), Transient("reset again")])
    with pytest.raises(Unavailable, match="db failed 2 times, its retries spent, loading prices: reset again") as caught:
        Loader({"db": flaky}, policies={"db": Policy(retries=1)}, wait=no_wait).load(PRICES_SET)
    assert type(caught.value) is Unavailable
    assert isinstance(caught.value.__cause__, Transient)
    assert any("while loading dataset 'prices'" in note for note in caught.value.__notes__)


def test_any_other_failure_is_not_retried() -> None:
    flaky = Flaky(answers, failures=[RuntimeError("syntax error")])
    with pytest.raises(RuntimeError, match="syntax error"):
        Loader({"db": flaky}, policies={"db": Policy(retries=3)}, wait=no_wait).load(PRICES_SET)
    assert len(flaky.calls) == 1


def test_a_retry_that_would_pass_the_deadline_is_not_waited_for() -> None:
    flaky = Flaky(answers, failures=[Transient("reset"), Transient("reset")])
    loader = Loader({"db": flaky}, policies={"db": Policy(retries=1)}, wait=lambda _attempt: 60.0, deadline_s=5.0)
    with pytest.raises(Unavailable, match="would pass its deadline of 5 seconds"):
        run(loader, PRICES_SET)
    with pytest.raises(Unavailable, match="would pass its deadline"):
        replace(loader, end=time.monotonic() + 5.0).load(PRICES_SET)
    assert len(flaky.calls) == 2


def test_a_call_inherits_what_is_left_of_the_deadline_after_waiting_for_its_slot() -> None:
    bounded = Bounded(answers)
    loader = Loader({"db": bounded}, policies={"db": Policy(timeout_s=60.0)})
    loader.load(PRICES_SET)
    loader.load(replace(PRICES_SET, timeout=9.0))
    assert bounded.limits == [(60.0, None), (9.0, None)]
    replace(loader, end=time.monotonic() + 5.0, deadline_s=5.0).load(PRICES_SET)
    assert 4.0 < cast("float", bounded.limits[-1][0]) <= 5.0
    with pytest.raises(Unavailable, match="passed its deadline of 5 seconds"):
        replace(loader, end=time.monotonic(), deadline_s=5.0).load(PRICES_SET)
    assert len(bounded.calls) == 3


def test_a_call_to_a_stalled_server_ends_at_the_deadline_with_no_retry_logged(caplog: pytest.LogCaptureFixture) -> None:
    with socket.create_server(("127.0.0.1", 0)) as stalled:  # the kernel accepts connections; nothing ever replies
        url = f"http://127.0.0.1:{stalled.getsockname()[1]}"
        env = Environment("dev", "environments.toml", sources={"api": {"kind": "http", "url": url, "timeout_s": 10, "retries": 2}})
        with open_loader(env, deadline_s=1.0) as opened, caplog.at_level(logging.WARNING, logger="fi_core.data.loader"):
            start = time.monotonic()
            loader = replace(opened, end=start + 1.0)
            with pytest.raises(Unavailable, match="deadline of 1 seconds"):
                loader.load(Dataset("items", Item, source="api", query="/v1/items"))
            elapsed = time.monotonic() - start
    assert 0.9 < elapsed < 3.0
    assert not [record for record in caplog.records if "retrying" in record.getMessage()]


# Fetch functions, sparse sources, raw results and limits


def test_a_fetch_function_reads_through_an_http_client() -> None:
    def quotes(ctx: FetchContext) -> list[dict[str, object]]:
        return cast("list[dict[str, object]]", ctx.http.get(f"/quotes/{ctx.binds['as_of_date']}", params={"ids": ",".join(cast("tuple[str, ...]", ctx.binds["item_ids"]))}).json())

    http = FakeHttp({"/quotes/2026-12-01": [{"item_id": "A", "price": 1.5}]})
    rows = Loader({"api": http}).load(Dataset("quotes", Price, source="api", query=quotes, needs={"item_ids": list[str]}), as_of_date=AS_OF_DATE, item_ids=["A"])
    assert rows.to_dict("records") == [{"item_id": "A", "price": 1.5}]
    assert http.asked == [("GET", "/quotes/2026-12-01", {"ids": "A"})]

    with pytest.raises(TypeError, match="source db is a FakeSource"):
        Loader({"db": database()}).load(Dataset("quotes", Price, source="db", query=lambda _ctx: pd.DataFrame()))


def test_a_sparse_source_leaves_absent_nullable_columns_null() -> None:
    items = Dataset("items", Item, source="api", query="/items")
    only_ids = returning({"item_id": ["A"]})
    assert Loader({"api": only_ids}, policies={"api": Policy(sparse=True)}).load(items)["name"].isna().all()
    with pytest.raises(InvalidData, match="name"):
        Loader({"api": only_ids}).load(items)


def test_a_sparse_source_leaves_a_nullable_column_without_a_default_null() -> None:
    listings = Dataset("listings", Listing, source="api", query="/listings")
    assert Loader({"api": returning({"item_id": ["A", "B"]})}, policies={"api": Policy(sparse=True)}).load(listings)["venue"].isna().all()


@pytest.mark.parametrize("result", [pytest.param({"item_id": ["A"], "price": [2]}, id="columns"), pytest.param(pa.table({"item_id": ["A"], "price": [2.0]}), id="arrow")])
def test_a_source_returns_arrow_or_raw_columns(result: pa.Table | Columns) -> None:
    assert Loader({"db": FakeSource(lambda _query, _binds: result)}).load(PRICES_SET).to_dict("records") == [{"item_id": "A", "price": 2.0}]


def test_more_rows_than_max_rows_is_refused_and_limits_reach_the_source() -> None:
    bounded = Bounded(answers)
    with pytest.raises(TooManyRowsError, match="prices returned more than 3 rows"):
        Loader({"db": bounded}).load(replace(PRICES_SET, max_rows=3, timeout=9.0))
    assert bounded.limits == [(9.0, 3)]
    capped = replace(PRICES_SET, source=None, query=None, providers={"p": Provider("db", "prices", max_rows=10)}, max_rows=3)
    assert len(Loader({"db": bounded}).load(capped)) == 4
    assert bounded.limits[-1] == (None, 10)


# Already loaded, and pickling


def test_loaded_datasets_are_not_read_again() -> None:
    db = database()
    given: Part = (pd.DataFrame({"portfolio_id": ["P9"], "item_id": ["C"], "qty": [1]}), pd.DataFrame({"reason": pd.Series([], dtype="str")}))
    loaded = load_all(Loader({"db": db}), {"holdings": HOLDINGS_SET, "priced": PRICED.given(item_ids=HOLDINGS_SET["item_id"])}, SCOPE, loaded={"holdings": given})
    assert db.queries() == ["prices"]
    assert db.calls[0].binds["item_ids"] == ("C",)
    assert loaded.frames["holdings"] is given[0]


def test_a_load_and_its_errors_pickle() -> None:
    loaded = run(Loader({"db": database()}, clock=lambda: NOW), PRICES_SET, replace(HOLDINGS_SET, on_invalid="drop", max_invalid=1.0), portfolios=("P1",))
    again = pickle.loads(pickle.dumps(loaded))  # noqa: S301 -- our own bytes
    pd.testing.assert_frame_equal(again.frames["prices"], loaded.frames["prices"])
    assert (again.reads, again.portfolios) == (loaded.reads, ["P1"])

    errors: list[Exception] = []
    for load in (
        lambda: Loader({"db": Flaky(answers, failures=[Transient("reset")])}).load(PRICES_SET),
        lambda: Loader({"db": database()}).load(replace(PRICES_SET, max_rows=1)),
        lambda: Loader({"db": returning({"item_id": [], "price": []})}).load(PRICES_SET),
        lambda: Loader({"db": returning({"item_id": ["A", "A"], "price": [1.0, 2.0]})}).load(PRICES_SET),
    ):
        with pytest.raises(Exception) as caught:  # noqa: PT011 -- each raises its own kind, compared below
            load()
        errors.append(caught.value)
    assert [type(error) for error in errors] == [Unavailable, TooManyRowsError, NotReady, InvalidData]
    for error in errors:
        restored = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own bytes
        assert (type(restored), str(restored)) == (type(error), str(error))
    invalid = cast("InvalidData", pickle.loads(pickle.dumps(errors[-1])))  # noqa: S301 -- our own bytes
    assert invalid.failures is not None
    assert len(invalid.failures) == 2
    assert pickle.loads(pickle.dumps(Transient("throttled", retry_after_s=2.0))).retry_after_s == 2.0  # noqa: S301 -- our own bytes
    assert again.tables["prices"].equals(loaded.tables["prices"])


# Wave 0-2 regressions: graph, dataset, layers, loader


def test_scope_bind_and_unnamed_datasets_in_class_body_work_in_graph() -> None:
    class Data:
        positions = Dataset("", Holding, key=("portfolio_id", "item_id"), source="db", query="holdings", per="portfolio_id")
        priced = Dataset("", Price, key=("item_id",), source="db", query="prices", needs={"item_ids": list[str]}).given(item_ids=positions["item_id"])
        stamp = Dataset("", Stamp, source="db", query="stamp", needs={"day": date, "count": int}).given(day=compute(lambda d: d, scope("interval_start")), count=compute(len, positions))

    assert Data.priced.depends_on() == ("positions",)
    assert Data.stamp.depends_on() == ("positions",)
    start_day = date(2026, 11, 1)
    loaded = load_all(
        Loader({"db": database()}), {"positions": Data.positions, "priced": Data.priced, "stamp": Data.stamp}, {"as_of_date": AS_OF_DATE, "interval_start": start_day}, portfolios=("P1",)
    )
    assert loaded.frames["stamp"].to_dict("records") == [{"day": pd.Timestamp(start_day), "count": 2}]
    assert sorted(loaded.frames["priced"]["item_id"].tolist()) == ["A", "B"]

    # as_of_date is no longer reserved as a need (scope-agnostic)
    ds_as_of_need = Dataset("d", Stamp, source="db", query="stamp", needs={"as_of_date": date})
    assert "as_of_date" in ds_as_of_need.needs


def test_graph_hardening_field_type_nan_fits_and_or() -> None:
    type AliasStr = Annotated[str, Field(min_length=1)]
    type MaybeAlias = AliasStr | None
    assert field_type(MaybeAlias | None) is str
    assert distinct([[1.0, np.float64("nan"), 2.0]]) == [1.0, 2.0]

    with pytest.raises(TypeError, match="need x is"):
        checked("x", float, float("nan"), dataset="d")
    with pytest.raises(TypeError, match="need x is"):
        checked("x", list[float], [float("inf")], dataset="d")
    with pytest.raises(TypeError, match="must be a dataset column"):
        fits(list[str], "not-a-fill")  # ty: ignore[invalid-argument-type] -- testing runtime guard
    with pytest.raises(TypeError):
        _ = HOLDINGS_SET["item_id"] | 123  # ty: ignore[unsupported-operator] -- testing NotImplemented
    with pytest.raises(TypeError):
        _ = (HOLDINGS_SET["item_id"] | PRICES_SET["item_id"]) | 123  # ty: ignore[unsupported-operator] -- testing NotImplemented


def test_provider_dataset_and_http_reject_bool_nan_inf_and_invalid_options() -> None:
    for bad in (
        lambda: Provider("db", "q", batch_size=True),
        lambda: Provider("db", "q", timeout=float("nan")),
        lambda: Provider("db", "q", timeout=float("inf")),
        lambda: Provider("db", "q", max_rows=True),
        lambda: Dataset("d", Price, source="db", query="q", batch_size=True),
        lambda: Dataset("d", Price, source="db", query="q", timeout=float("inf")),
        lambda: Dataset("d", Price, source="db", query="q", max_invalid=True),
        lambda: Dataset("d", Price, source="db", query="q", max_invalid=float("nan")),
        lambda: Http("/v1/x", max_pages=0),
        lambda: Http("/v1/x", max_pages=True),
        lambda: Http("/v1/x", method="DELETE"),  # ty: ignore[invalid-argument-type] -- intentionally invalid
        lambda: Http("/v1/x", on_404="ignore"),  # ty: ignore[invalid-argument-type] -- intentionally invalid
    ):
        with pytest.raises(ValueError):  # noqa: PT011 -- each declaration raises its own ValueError
            bad()

    raw_params = {"a": "1"}
    req = Http("/v1/x", params=raw_params)
    raw_params["a"] = "2"
    assert req.params == {"a": "1"}


def test_prepare_duplicate_rename_raises_schema_error_and_finish_checks_empty_and_preserves_invalid_data() -> None:
    spec = Provider("db", "q", rename={"a": "price", "b": "item_id"})
    with pytest.raises(SchemaError, match="more than one column is named"):
        spec.prepare(pa.table({"a": [1.0], "price": [2.0], "b": ["X"]}), name="p")

    # Dropping all rows triggers empty_rule when empty != 'allow'
    drop_all = replace(PRICES_SET, on_invalid="drop", max_invalid=1.0, empty="error")
    with pytest.raises(InvalidData, match="declares empty='error'"):
        Loader({"db": returning({"item_id": ["A"], "price": [-5.0]})}).load(drop_all)

    # Raising InvalidData inside check preserves .failures and .reasons
    custom_failures = pd.DataFrame({"item_id": ["A"], "reason": ["bad"]})

    def fail_with_details(_frame: pd.DataFrame) -> None:
        msg = "custom check failure"
        raise InvalidData(msg, failures=custom_failures, reasons=("r1",))

    with pytest.raises(InvalidData, match="custom check failure") as caught:
        Loader({"db": database()}).load(replace(PRICES_SET, check=fail_with_details))
    assert caught.value.failures is custom_failures
    assert caught.value.reasons == ("r1",)


def test_arrow_native_load_arrow_and_loaded_tables() -> None:
    loader = Loader({"db": database()}, clock=lambda: NOW)
    table = loader.load_arrow(PRICES_SET, as_of_date=AS_OF_DATE)
    assert isinstance(table, pa.Table)
    assert table.schema.equals(arrow_schema(Price))
    assert table.num_rows == 4

    loaded = run(loader, PRICES_SET, HOLDINGS_SET, portfolios=("P1",))
    assert set(loaded.tables) == {"prices", "holdings"}
    assert loaded.tables["prices"].schema.equals(arrow_schema(Price))
    assert loaded.tables["holdings"].schema.equals(arrow_schema(Holding))
    assert loaded.tables["holdings"].num_rows == 2


def test_non_local_folder_layer_reads_via_root_fs_without_fetch(tmp_path: Path) -> None:
    (tmp_path / "prices.csv").write_text("item_id,price\nA,12.5\n", encoding="utf-8")
    write_json(tmp_path / "fixture.json", {"as_of_date": "2026-11-30"})
    sub_fs = pafs.SubTreeFileSystem(str(tmp_path), pafs.LocalFileSystem())
    remote_root = Root(sub_fs, "", "abfs://fixtures@contoso.dfs.core.windows.net/data")
    layer = FolderLayer(remote_root)

    # Loader has NO file source at all; non-local FolderLayer reads directly via remote_root.fs
    loaded = run(Loader({"db": database()}), PRICES_SET, layers=[layer])
    assert loaded.frames["prices"].to_dict("records") == [{"item_id": "A", "price": 12.5}]
    assert loaded.reads["prices"].layer == "folder:abfs://fixtures@contoso.dfs.core.windows.net/data"


def test_snapshot_layer_coerces_int_per_column_and_load_all_distinguishes_empty_portfolios(tmp_path: Path) -> None:
    class IntHolding(Row):
        portfolio_id: int
        item_id: str

    ds = Dataset("int_holdings", IntHolding, key=("portfolio_id", "item_id"), source="db", query="h", per="portfolio_id")
    snap = Root.at(tmp_path / "run-int")
    (snap / "inputs").make_dir()
    (snap / "inputs" / "int_holdings.parquet").write_arrow_table(pa.table({"portfolio_id": pa.array([101, 202, 303], pa.int64()), "item_id": ["A", "B", "C"]}))
    write_json(tmp_path / "run-int" / "run.json", {"as_of_date": "2026-12-01"})
    layer = SnapshotLayer(snap)

    # Coerces string portfolio ids to int64 for Parquet predicate pushdown
    loaded = load_all(Loader({"db": database()}), {"int_holdings": ds}, SCOPE, portfolios=("101", "303"), layers=[layer])
    assert loaded.frames["int_holdings"]["portfolio_id"].tolist() == [101, 303]

    # Explicit empty portfolios=() returns 0 rows instead of falling back to unfiltered None
    empty_loaded = load_all(Loader({"db": database()}), {"int_holdings": ds}, SCOPE, portfolios=(), layers=[layer])
    assert empty_loaded.frames["int_holdings"].empty

    # portfolios=None leaves layer unfiltered
    all_loaded = load_all(Loader({"db": database()}), {"int_holdings": ds}, SCOPE, portfolios=None, layers=[layer])
    assert all_loaded.frames["int_holdings"]["portfolio_id"].tolist() == [101, 202, 303]


def test_patches_delete_parquet_keyless_null_key_after_validator_and_post_patch_checks(tmp_path: Path) -> None:
    calls: list[str] = []

    def bump(value: str) -> str:
        calls.append(value)
        return value + "!"

    class TaggedItem(Row):
        code: Annotated[str, AfterValidator(str.upper)]
        label: Annotated[str, AfterValidator(bump)]
        price: float

    # Keyless delete is refused
    keyless = Dataset("items", TaggedItem, source="db", query="items")
    keyless_dir = tmp_path / "keyless"
    keyless_dir.mkdir()
    (keyless_dir / "items.delete.csv").write_text("code\nA\n", encoding="utf-8")
    with pytest.raises(InvalidData, match="has no key"):
        Patches([Root.at(keyless_dir)]).apply(keyless, pd.DataFrame({"code": ["A"], "label": ["x!"], "price": [1.0]}))

    # Null key in patch is refused
    keyed = Dataset("items", TaggedItem, key=("code",), source="db", query="items")
    null_dir = tmp_path / "null_key"
    null_dir.mkdir()
    (null_dir / "items.csv").write_text("code,price\n,2.0\n", encoding="utf-8")
    with pytest.raises(InvalidData, match=r"null in key column|may not be"):
        Patches([Root.at(null_dir)]).apply(keyed, pd.DataFrame({"code": ["A"], "label": ["x!"], "price": [1.0]}))

    # Upsert + .delete.parquet with AfterValidator on key ("a" -> "A") and untouched AfterValidator column (no double-run!)
    patch_dir = tmp_path / "ok_patch"
    patch_dir.mkdir()
    (patch_dir / "items.csv").write_text("code,price\na,99.0\n", encoding="utf-8")
    (Root.at(patch_dir) / "items.delete.parquet").write_arrow_table(pa.table({"code": ["b"]}))
    source = returning({"code": ["a", "b"], "label": ["x", "y"], "price": [1.0, 2.0]})
    calls.clear()
    loaded = load_all(Loader({"db": source}), {"items": keyed}, SCOPE, patches=Patches([Root.at(patch_dir)]))
    assert loaded.frames["items"].to_dict("records") == [{"code": "A", "label": "x!", "price": 99.0}]
    assert calls == ["x", "y"]  # AfterValidator ran ONCE on load, NEVER re-ran during patch!

    # Post-patch empty_rule and check re-run
    del_all = tmp_path / "del_all"
    del_all.mkdir()
    (Root.at(del_all) / "items.delete.parquet").write_arrow_table(pa.table({"code": ["a", "b"]}))
    with pytest.raises(NotReady, match="no rows"):
        load_all(Loader({"db": source}), {"items": keyed}, SCOPE, patches=Patches([Root.at(del_all)]))

    def min_total(df: pd.DataFrame) -> None:
        if df["price"].sum() < 50:
            msg = "total too low"
            raise ValueError(msg)

    low_dir = tmp_path / "low_patch"
    low_dir.mkdir()
    (low_dir / "items.csv").write_text("code,price\na,1.0\n", encoding="utf-8")
    checked_ds = replace(keyed, check=min_total)
    with pytest.raises(InvalidData, match="total too low"):
        load_all(Loader({"db": returning({"code": ["a"], "label": ["x"], "price": [60.0]})}), {"items": checked_ds}, SCOPE, patches=Patches([Root.at(low_dir)]))


def test_shadow_failure_does_not_poison_sibling_primary_loads() -> None:
    # Multi-batch shadow fails on batch 2; sibling primary dataset must still finish cleanly
    ds_shadow = Dataset("priced", Price, key=("item_id",), providers={"a": Provider("a", "prices"), "b": Provider("b", "prices")}, needs={"item_ids": list[str]}, batch_size=1)
    ds_sibling = Dataset("sibling", Price, key=("item_id",), source="a", query="prices")
    slow_ok = FakeSource(lambda q, b: (time.sleep(0.05), answers(q, b))[1])
    broken_shadow = Flaky(answers, failures=[RuntimeError("shadow boom"), RuntimeError("shadow boom")])

    loader = Loader({"a": slow_ok, "b": broken_shadow}, providers={"priced": ShadowRoute("a", "b")})
    loaded = load_all(loader, {"priced": ds_shadow.given(item_ids=compute(lambda: ["A", "B"])), "sibling": ds_sibling}, SCOPE)
    assert sorted(loaded.frames["priced"]["item_id"].tolist()) == ["A", "B"]
    assert len(loaded.frames["sibling"]) == 4
    assert loaded.shadow["priced"].error is not None


def test_pinned_and_single_source_datasets_bypass_environment_provider_overrides(tmp_path: Path) -> None:
    dataset, vendor_a, vendor_b = two_vendors()
    loader = Loader({"a": vendor_a, "b": vendor_b, "file": FileSource()}, providers={"prices": "a"})
    assert loader.resolve_with_reason(dataset.using("b"))[0] == "b"
    assert loader.load(dataset.using("b"))["price"].tolist() == [10.0, 21.0]

    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("item_id,price\nZ,7.5\n", encoding="utf-8")
    assert loader.load(dataset.file(csv_path))["price"].tolist() == [7.5]


def test_task_group_preserves_body_exception_propagates_contextvars_and_exits_on_deadline_with_errors() -> None:
    tag: contextvars.ContextVar[str] = contextvars.ContextVar("tag", default="unset")
    tag.set("run-42")
    seen: list[str] = []
    with TaskGroup() as group:
        group.submit(lambda: seen.append(tag.get()))
    assert seen == ["run-42"]

    # Body exception is NOT masked by worker errors
    def raise_in_body() -> None:
        with TaskGroup() as body_group:
            body_group.submit(lambda: (_ for _ in ()).throw(RuntimeError("worker_boom")))
            msg = "body_boom"
            raise KeyError(msg)

    with pytest.raises(KeyError, match="body_boom"):
        raise_in_body()

    # Deadline with both an error and a stalled task does not hang and raises the worker error (with deadline_s=None too)
    release = threading.Event()
    start = time.monotonic()

    def run_deadline_with_error() -> None:
        with TaskGroup(end=start + 0.1) as dl_group:
            dl_group.submit(lambda: (_ for _ in ()).throw(RuntimeError("fast_error")))
            dl_group.submit(lambda: release.wait(5.0))

    with pytest.raises(RuntimeError, match="fast_error"):
        run_deadline_with_error()
    elapsed = time.monotonic() - start
    release.set()
    assert elapsed < 1.0


def test_loader_load_and_compare_activate_deadline_s_automatically() -> None:
    flaky = Flaky(answers, failures=[Transient("reset")])
    loader = Loader({"db": flaky}, policies={"db": Policy(retries=1)}, wait=lambda _a: 60.0, deadline_s=1.0)
    with pytest.raises(Unavailable, match="deadline of 1 seconds"):
        loader.load(PRICES_SET)

    dataset, _, _ = two_vendors()
    compare_loader = Loader({"a": Flaky(answers, failures=[Transient("reset")]), "b": database()}, policies={"a": Policy(retries=1)}, wait=lambda _a: 60.0, deadline_s=1.0)
    with pytest.raises(Unavailable, match="deadline of 1 seconds"):
        compare_loader.compare(dataset, ShadowRoute("a", "b"))


def test_query_hash_handles_binary_parquet_and_tracks_provider_metadata(tmp_path: Path) -> None:
    parquet_path = tmp_path / "prices.parquet"
    (Root.at(tmp_path) / "prices.parquet").write_arrow_table(pa.table({"item_id": ["A"], "price": [1.0]}))
    cache = DictCache()
    ds = Dataset("prices", Price, source="file", query=parquet_path, cacheable=True)
    loader = Loader({"file": FileSource()}, cache=cache)
    assert loader.load(ds)["item_id"].tolist() == ["A"]
    assert len(cache.frames) == 1

    # Different Http pagination/on_404, source, rename, or transform produce distinct cache keys
    h1 = Dataset("api", Price, source="api", query=Http("/p", paginate=Cursor("c", "next")), cacheable=True)
    h2 = Dataset("api", Price, source="api", query=Http("/p", on_404="empty"), cacheable=True)
    http_cache = DictCache()
    http_loader = Loader({"api": returning({"item_id": ["A"], "price": [1.0]})}, cache=http_cache)
    http_loader.load(h1)
    http_loader.load(h2)
    assert len(http_cache.frames) == 2


def test_as_arrow_names_offending_column_and_skips_ignored_extra_columns() -> None:
    bad_cols = returning({"item_id": ["A", "B"], "price": [1.0, 2.0], "junk": [1, "mixed"]})
    # extra_columns="ignore" skips unconvertible extra column
    assert len(Loader({"db": bad_cols}).load(PRICES_SET)) == 2
    # extra_columns="forbid" fails with SchemaError naming "junk"
    with pytest.raises(SchemaError, match="junk"):
        Loader({"db": bad_cols}).load(replace(PRICES_SET, extra_columns="forbid"))


def test_fetched_at_read_only_short_circuit_layer_reads_naive_clock_batches_and_dataset_validation(tmp_path: Path) -> None:
    # 1. fetched_at captures first attempt before retries
    times = iter([datetime(2026, 12, 1, 10, 0, tzinfo=UTC), datetime(2026, 12, 1, 10, 5, tzinfo=UTC)])
    reads = Reads()
    flaky = Flaky(answers, failures=[Transient("reset")])
    Loader({"db": flaky}, policies={"db": Policy(retries=1)}, wait=no_wait, clock=lambda: next(times), reads=reads).load(PRICES_SET)
    assert cast("DatasetRead", reads.get("prices")).fetched_at == datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    # 2. read_only short-circuits when already scoped (no nested transaction or semaphore deadlock!)
    db = database()
    loader = Loader({"db": db}, limits={"db": threading.Semaphore(1)})
    with loader.read_only("db") as outer, outer.read_only("db") as inner:
        assert inner is outer
        inner.load(PRICES_SET)
    assert [call.transaction for call in db.calls] == [1]

    # 3. Loader.load records layer.name in reads
    (tmp_path / "prices.csv").write_text("item_id,price\nA,2.5\n", encoding="utf-8")
    layer = FolderLayer(Root.at(tmp_path))
    layer_reads = Reads()
    Loader({"file": FileSource()}, layers=[layer], reads=layer_reads).load(PRICES_SET)
    assert cast("DatasetRead", layer_reads.get("prices")).layer == f"folder:{tmp_path}"

    # 4. Reads.add handles naive datetimes
    naive_reads = Reads()
    naive_reads.add("p", DatasetRead(fetched_at=datetime(2026, 12, 1, 10, 5, tzinfo=UTC).replace(tzinfo=None), retries=1))
    naive_reads.add("p", DatasetRead(fetched_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC).replace(tzinfo=None), retries=2))
    merged_read = cast("DatasetRead", naive_reads.get("p"))
    assert merged_read.fetched_at == datetime(2026, 12, 1, 10, 0, tzinfo=UTC).replace(tzinfo=None)
    assert merged_read.retries == 3

    # 5. batches returns [] for empty values even on whole source
    assert Loader({"file": FileSource()}).batches(HOLDINGS_SET.file(tmp_path / "h.csv"), ()) == []

    # 6. load_all rejects mismatched dataset keys and empty names
    with pytest.raises(ValueError, match=r"does not match dataset\.name"):
        load_all(Loader({"db": database()}), {"wrong_key": PRICES_SET}, SCOPE)
    with pytest.raises(ValueError, match="empty name"):
        load_all(Loader({"db": database()}), {"prices": Dataset("", Price, source="db", query="prices")}, SCOPE)

    # 7. int per column coerced consistently in whole file _fetch and FolderLayer _cut
    class IntHolding(Row):
        portfolio_id: int
        item_id: str

    (tmp_path / "ih.csv").write_text("portfolio_id,item_id\n001,A\n2,B\n", encoding="utf-8")
    ih_ds = Dataset("ih", IntHolding, key=("portfolio_id", "item_id"), source="db", query="h", per="portfolio_id")
    file_loader = Loader({"file": FileSource()})
    assert file_loader.load(ih_ds.file(tmp_path / "ih.csv"), portfolios=["1"])["item_id"].tolist() == ["A"]
    assert Loader({"file": FileSource()}, layers=[FolderLayer(Root.at(tmp_path))]).load(ih_ds, portfolios=["1"])["item_id"].tolist() == ["A"]


def test_snapshot_validates_keys_and_limits_without_repeating_conversion() -> None:
    class Rate(Row):
        code: str
        rate: Annotated[float, AfterValidator(lambda x: x / 100)]
        spread: Annotated[float, AfterValidator(lambda x: x / 100), Field(gt=0)] | None = None
        qty: Annotated[int, Field(gt=0)] = 1

    ds = Dataset("rates", Rate, key=("code",), source="db", query="rates")
    table, _ = ds.validate_table(pa.table({"code": ["A"], "rate": [5.0], "spread": [2.0], "qty": [1]}))
    assert ds.saved_table(table.drop(["qty"])).equals(table)
    with pytest.raises(InvalidData):
        ds.saved_table(pa.table({"code": ["A"], "rate": [5.0], "spread": [-2.0]}))
    with pytest.raises(InvalidData):
        ds.saved_table(pa.concat_tables([table, table]))
    with pytest.raises(InvalidData):
        ds.saved_table(pa.table({"code": ["A"], "rate": [5.0], "qty": [0]}))


@pytest.mark.parametrize("ids", [("P1",), ()])
def test_patch_cannot_expand_selected_portfolios(tmp_path: Path, ids: tuple[str, ...]) -> None:
    (tmp_path / "holdings.csv").write_text("portfolio_id,item_id,qty\nP9,Z,3\n")
    patches = Patches([Root.at(tmp_path)])
    found = run(Loader({"db": database()}), HOLDINGS_SET, portfolios=ids, patches=patches)
    assert patches.applied[0].upserted == 0
    assert set(found.frames["holdings"].portfolio_id) == set(ids)


def test_portfolio_selection_independent_of_batch_key() -> None:
    db = FakeSource(lambda _q, _b: pa.table({"portfolio_id": ["P1", "P2"], "item_id": ["B", "B"], "qty": [1, 2]}))
    ds = replace(HOLDINGS_SET, needs={"ids": list[str]}, batch_on="ids").given(ids=compute(list, scope("wanted")))
    loaded = load_all(Loader({"db": db}), {"holdings": ds}, {"wanted": ("B",)}, portfolios=["P1"])
    assert db.calls[0].binds["portfolios"] == ("P1",)
    assert loaded.frames["holdings"].portfolio_id.tolist() == ["P1"]
    assert load_all(Loader({"db": db}), {"holdings": ds}, {"wanted": ("B",)}, portfolios=()).frames["holdings"].empty
    assert len(db.calls) == 1


def test_preloaded_rows_obey_explicit_empty_selection() -> None:
    given = HOLDINGS_SET.validate(pa.table({"portfolio_id": ["P1"], "item_id": ["C"], "qty": [1]}))
    result = run(Loader({}), HOLDINGS_SET, loaded={"holdings": given}, portfolios=())
    assert result.frames["holdings"].empty


def test_slot_wait_expires_before_io() -> None:
    db = database()
    limited = Loader({"db": db}, limits={"db": threading.Semaphore(0)}, deadline_s=0.02)
    with pytest.raises(Unavailable, match="deadline"):
        limited.load(PRICES_SET)
    assert not db.calls
