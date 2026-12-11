"""`fi_core.http`: the client, `HttpSource` and `HttpPoster`, against `httpx.MockTransport` servers."""

import json
import logging
import pickle
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from typing import Annotated, Literal, cast

import httpx
import pandas as pd
import pyarrow as pa
import pytest

from fi_core.data import Cursor, Dataset, Http, NextLink, Precision, Provider, Row, TooManyRowsError, Transient
from fi_core.data.dataset import FetchContext
from fi_core.data.loader import Loader, Policy
from fi_core.errors import InvalidData, NotReady, RunError, Unavailable
from fi_core.http import HttpConfig, HttpPoster, HttpSource, build_client, open_client, retry_after

BASE = "https://api.contoso.com"
NOW = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
AS_OF_DATE = date(2026, 12, 1)

type Reply = Callable[[httpx.Request], httpx.Response]


@dataclass
class Server:
    """Answers each request with the next of `replies` (the last repeats), and keeps every request it saw."""

    replies: list[Reply]
    seen: list[httpx.Request] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return self.replies[min(len(self.seen), len(self.replies)) - 1](request)

    def bodies(self) -> list[object]:
        return [json.loads(request.content) for request in self.seen]


def replying(status: int = 200, body: object = None, *, headers: Mapping[str, str] | None = None, text: str | None = None) -> Reply:
    def reply(_: httpx.Request) -> httpx.Response:
        if text is not None:
            return httpx.Response(status, text=text, headers=headers)
        return httpx.Response(status, json=body, headers=headers)

    return reply


def failing(error: type[httpx.TransportError]) -> Reply:
    def reply(request: httpx.Request) -> httpx.Response:
        msg = "the connection dropped"
        raise error(msg, request=request)

    return reply


@pytest.fixture
def server() -> Server:
    return Server([replying(body=[])])


@pytest.fixture
def client(server: Server) -> Generator[httpx.Client]:
    with open_client(BASE, headers={"X-Api-Key": "contoso-key"}, timeout_s=5, transport=httpx.MockTransport(server)) as opened:
        yield opened


@pytest.fixture
def source(client: httpx.Client) -> HttpSource:
    return HttpSource(client, max_rows=100, timeout_s=5, clock=lambda: NOW)


# The client


def test_client_logs_each_call_and_sends_its_headers(server: Server, client: httpx.Client, caplog: pytest.LogCaptureFixture) -> None:
    server.replies = [replying(body={"ok": True})]
    with caplog.at_level(logging.INFO, logger="fi_core.http"):
        response = client.get("/v1/ping")
    assert response.json() == {"ok": True}
    assert server.seen[0].headers["X-Api-Key"] == "contoso-key"
    (record,) = [record for record in caplog.records if record.getMessage() == "http"]
    fields = vars(record)  # `extra` fields are the record's attributes
    assert (fields["method"], fields["url"], fields["status"]) == ("GET", f"{BASE}/v1/ping", 200)
    assert fields["ms"] >= 0


def test_client_raises_on_an_error_reply_with_the_servers_reply_as_a_note(server: Server, client: httpx.Client) -> None:
    server.replies = [replying(422, text="price must be positive")]
    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.get("/v1/prices")
    assert "the server replied: price must be positive" in caught.value.__notes__


def test_build_client_defaults_to_a_transport_that_retries_failed_connections() -> None:
    with build_client(BASE) as built:
        assert built.timeout.read == 120.0
        assert str(built.base_url) == f"{BASE}"


def test_http_config_is_a_source_config_with_a_url() -> None:
    config = HttpConfig.model_validate({"kind": "http", "url": BASE, "headers": {"X-Api-Key": "k"}, "retries": 4})
    assert (str(config.url), config.retries, config.max_concurrent) == (f"{BASE}/", 4, 4)
    with pytest.raises(ValueError, match="url"):
        HttpConfig.model_validate({"kind": "http"})


# Retry-After


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("7", 7.0),
        ("1.5", 1.5),
        ("-3", 0.0),
        (format_datetime(NOW + timedelta(seconds=90), usegmt=True), 90.0),
        (format_datetime(NOW - timedelta(hours=1), usegmt=True), 0.0),
        ("soon", None),
        ("", None),
    ],
)
def test_retry_after_reads_seconds_or_an_http_date(value: str, expected: float | None) -> None:
    assert retry_after(httpx.Response(429, headers={"Retry-After": value}), NOW) == expected


def test_retry_after_is_none_without_the_header() -> None:
    assert retry_after(httpx.Response(429), NOW) is None


# HttpSource, classifying failures


@pytest.mark.parametrize("plain", [False, True], ids=["open_client", "plain client"])
@pytest.mark.parametrize(
    ("headers", "expected"), [({"Retry-After": "12"}, 12.0), ({"Retry-After": format_datetime(NOW + timedelta(seconds=30), usegmt=True)}, 30.0), ({}, None)], ids=["seconds", "http-date", "none"]
)
def test_429_is_transient_and_carries_retry_after(server: Server, source: HttpSource, headers: dict[str, str], expected: float | None, *, plain: bool) -> None:
    server.replies = [replying(429, text="slow down", headers=headers)]
    if plain:
        source = HttpSource(httpx.Client(base_url=BASE, transport=httpx.MockTransport(server)), clock=lambda: NOW)
    with pytest.raises(Transient) as caught:
        source.fetch("/v1/prices", {})
    assert caught.value.retry_after_s == expected
    assert "429" in str(caught.value)
    assert "slow down" in str(caught.value)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_failures_are_transient_without_a_wait(server: Server, source: HttpSource, status: int) -> None:
    server.replies = [replying(status, text="down", headers={"Retry-After": "60"})]
    with pytest.raises(Transient) as caught:
        source.fetch("/v1/prices", {})
    assert caught.value.retry_after_s is None
    assert caught.value.exit_code == 4


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError])
def test_a_failed_connection_is_transient(server: Server, source: HttpSource, error: type[httpx.TransportError]) -> None:
    server.replies = [failing(error)]
    with pytest.raises(Transient, match="the connection dropped") as caught:
        source.fetch("/v1/prices", {})
    assert isinstance(caught.value.__cause__, error)


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_sign_in_is_a_run_error(server: Server, source: HttpSource, status: int) -> None:
    server.replies = [replying(status, text="no")]
    with pytest.raises(RunError, match="sign-in") as caught:
        source.fetch("/v1/prices", {})
    assert type(caught.value) is RunError
    assert caught.value.exit_code == 1


@pytest.mark.parametrize("status", [400, 405, 409, 422])
def test_another_client_error_is_invalid_data(server: Server, source: HttpSource, status: int) -> None:
    server.replies = [replying(status, text="bad request")]
    with pytest.raises(InvalidData, match="bad request") as caught:
        source.fetch("/v1/prices", {})
    assert caught.value.exit_code == 5


def test_another_server_error_is_a_run_error(server: Server, source: HttpSource) -> None:
    server.replies = [replying(501, text="not implemented")]
    with pytest.raises(RunError) as caught:
        source.fetch("/v1/prices", {})
    assert type(caught.value) is RunError


def test_404_is_invalid_data_by_default(server: Server, source: HttpSource) -> None:
    server.replies = [replying(404, text="no such path")]
    with pytest.raises(InvalidData, match="404"):
        source.fetch("/v1/prices", {})
    with pytest.raises(InvalidData, match="404"):
        source.fetch(Http("/v1/prices", on_404="error"), {})


def test_404_is_not_ready_when_the_query_says(server: Server, source: HttpSource) -> None:
    server.replies = [replying(404, text="not yet")]
    with pytest.raises(NotReady, match="has its data landed") as caught:
        source.fetch(Http("/v1/prices/{as_of_date}", on_404="not_ready"), {"as_of_date": AS_OF_DATE})
    assert caught.value.exit_code == 3


def test_404_is_no_rows_when_the_query_says(server: Server, source: HttpSource) -> None:
    server.replies = [replying(404, text="none")]
    assert source.fetch(Http("/v1/prices", on_404="empty"), {}).num_rows == 0


def test_errors_raised_by_the_source_pickle_as_themselves(server: Server, source: HttpSource) -> None:
    server.replies = [replying(429, text="slow", headers={"Retry-After": "3"})]
    with pytest.raises(Transient) as caught:
        source.fetch("/v1/prices", {})
    again = pickle.loads(pickle.dumps(caught.value))  # noqa: S301 -- our own error, round-tripped
    assert (type(again), again.retry_after_s, str(again)) == (Transient, 3.0, str(caught.value))


# HttpSource, records


def test_numbers_with_a_point_are_exact_decimals(server: Server, source: HttpSource) -> None:
    server.replies = [replying(text='[{"item_id": "A", "price": 0.1}, {"item_id": "B", "price": 1234567890.123456}, {"item_id": "C", "price": 2}]')]
    table = source.fetch("/v1/prices", {})
    assert table["price"].to_pylist() == [Decimal("0.1"), Decimal("1234567890.123456"), Decimal(2)]
    assert pa.types.is_decimal(table.schema.field("price").type)


def test_whole_numbers_among_decimals_are_decimals_at_any_depth(server: Server, source: HttpSource) -> None:
    server.replies = [replying(text='[{"price": 1.2345, "quote": {"close": 2.5, "fills": [1, 2.25]}}, {"price": 99, "quote": {"close": 3, "fills": [4]}}, {"price": null}]')]
    table = source.fetch("/v1/prices", {}).flatten()
    assert table["price"].to_pylist() == [Decimal("1.2345"), Decimal("99.0000"), None]
    assert table["quote.close"].to_pylist() == [Decimal("2.5"), Decimal("3.0"), None]
    assert table["quote.fills"].to_pylist() == [[Decimal("1.00"), Decimal("2.25")], [Decimal("4.00")], None]


def test_sparse_and_nested_records_become_null_and_struct_columns(server: Server, source: HttpSource) -> None:
    server.replies = [replying(text='[{"id": "A"}, {"id": "B", "quote": {"close": 10.5, "ccy": "USD"}, "venue": "X"}, {"id": "C", "quote": {"close": 3}}]')]
    table = source.fetch("/v1/quotes", {})
    assert table.column_names == ["id", "quote", "venue"]
    assert table["venue"].to_pylist() == [None, "X", None]
    flat = table.flatten()
    assert flat.column_names == ["id", "quote.close", "quote.ccy", "venue"]
    assert flat["quote.close"].to_pylist() == [None, Decimal("10.5"), Decimal(3)]
    assert flat["quote.ccy"].to_pylist() == [None, "USD", None]


def test_no_records_is_an_empty_table(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body=[])]
    table = source.fetch("/v1/prices", {})
    assert (table.num_rows, table.num_columns) == (0, 0)


def test_records_path_finds_records_in_an_envelope(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"payload": {"items": [{"id": "A"}, {"id": "B"}]}, "count": 2})]
    table = source.fetch(Http("/v1/items", records_path="payload.items"), {})
    assert table["id"].to_pylist() == ["A", "B"]


@pytest.mark.parametrize(
    ("body", "records_path", "message"),
    [
        ('{"data": []}', None, "is a dict, not a list of records"),
        ('{"data": []}', "payload.items", "no 'payload.items'"),
        ('{"data": {"x": 1}}', "data", "is a dict, not a list of records"),
        ('[{"id": "A"}, 3, "x"]', None, r"records \[1, 2\] are not JSON objects"),
        ("<html>oops</html>", None, "not JSON"),
        ('[{"id": "A"}, {"id": 3}]', None, "more than one type"),
    ],
)
def test_a_reply_that_is_not_records_is_invalid_data(server: Server, source: HttpSource, body: str, records_path: str | None, message: str) -> None:
    server.replies = [replying(text=body)]
    with pytest.raises(InvalidData, match=message):
        source.fetch(Http("/v1/items", records_path=records_path), {})


def test_more_rows_than_max_rows_fails(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body=[{"id": str(index)} for index in range(4)])]
    with pytest.raises(TooManyRowsError) as caught:
        source.limited(timeout_s=None, max_rows=3).fetch("/v1/items", {})
    assert caught.value.max_rows == 3


# HttpSource, queries and binds


def test_a_str_query_fills_its_path_and_sends_no_binds_as_parameters(server: Server, source: HttpSource) -> None:
    source.fetch("/v1/prices/{as_of_date}", {"as_of_date": AS_OF_DATE, "ids": ("A", "B"), "interval_start": datetime(2026, 11, 30, 9, 30, tzinfo=UTC)})
    url = server.seen[0].url
    assert url.path == "/v1/prices/2026-12-01"
    assert not url.params


def test_a_format_spec_formats_a_bind(server: Server, source: HttpSource) -> None:
    source.fetch("/v1/prices/{as_of_date:%Y%m%d}", {"as_of_date": AS_OF_DATE})
    assert server.seen[0].url.path == "/v1/prices/20261201"


def test_a_list_cannot_fill_part_of_a_path(source: HttpSource) -> None:
    with pytest.raises(TypeError, match=r"\{ids\} is a list"):
        source.fetch("/v1/prices/{ids}", {"ids": ("A", "B")})


def test_a_path_naming_a_missing_bind_fails_naming_it(source: HttpSource) -> None:
    with pytest.raises(LookupError, match=r"names \{as_of_date\}"):
        source.fetch(Http("/v1/prices/{as_of_date}"), {"ids": ("A",)})


def test_an_http_query_fills_params_and_sends_no_other_binds(server: Server, source: HttpSource) -> None:
    source.fetch(Http("/v1/prices", params={"date": "{as_of_date}", "ids": "{ids}", "tag": "day-{as_of_date}", "fixed": "1"}), {"as_of_date": AS_OF_DATE, "ids": ("A", "B"), "unused": 3})
    params = server.seen[0].url.params
    assert params.get_list("ids") == ["A", "B"]
    assert (params["date"], params["tag"], params["fixed"]) == ("2026-12-01", "day-2026-12-01", "1")
    assert "unused" not in params


def test_a_post_fills_the_strings_of_its_body(server: Server, source: HttpSource) -> None:
    body = {"asOf": "{as_of_date}", "ids": "{ids}", "label": "run {as_of_date}", "filter": {"limit": 10, "venues": ["X", "{venue}"]}}
    source.fetch(Http("/v1/search", method="POST", body=body), {"as_of_date": AS_OF_DATE, "ids": ("A", "B"), "venue": "Y"})
    (request,) = server.seen
    assert request.method == "POST"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {"asOf": "2026-12-01", "ids": ["A", "B"], "label": "run 2026-12-01", "filter": {"limit": 10, "venues": ["X", "Y"]}}


def test_a_post_body_keeps_a_whole_number_bind_a_number(server: Server, source: HttpSource) -> None:
    source.fetch(Http("/v1/search", method="POST", body={"top": "{top}", "dates": "{dates}"}), {"top": 7, "dates": (AS_OF_DATE,)})
    assert server.bodies() == [{"top": 7, "dates": ["2026-12-01"]}]


# HttpSource, pages


def test_next_link_pages_until_the_link_is_null(server: Server, source: HttpSource) -> None:
    server.replies = [
        replying(body={"data": [{"id": "A"}], "links": {"next": f"{BASE}/v1/items?page=2"}}),
        replying(body={"data": [{"id": "B"}], "links": {"next": "/v1/items?page=3"}}),
        replying(body={"data": [{"id": "C"}], "links": {"next": None}}),
    ]
    table = source.fetch(Http("/v1/items", params={"size": "1"}, records_path="data", paginate=NextLink("links.next")), {})
    assert table["id"].to_pylist() == ["A", "B", "C"]
    assert [str(request.url) for request in server.seen] == [f"{BASE}/v1/items?size=1", f"{BASE}/v1/items?page=2", f"{BASE}/v1/items?page=3"]


def test_cursor_pages_until_the_cursor_is_missing(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"items": [{"id": "A"}], "meta": {"cursor": "c1"}}), replying(body={"items": [{"id": "B"}], "meta": {"cursor": "c2"}}), replying(body={"items": [], "meta": {}})]
    table = source.fetch(Http("/v1/items", params={"size": "1"}, records_path="items", paginate=Cursor(param="after", path="meta.cursor")), {})
    assert table["id"].to_pylist() == ["A", "B"]
    assert [request.url.params.get("after") for request in server.seen] == [None, "c1", "c2"]
    assert all(request.url.params["size"] == "1" for request in server.seen)


def test_more_pages_than_max_pages_is_invalid_data(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"items": [{"id": "A"}], "next": "c"})]
    with pytest.raises(InvalidData, match="more than 2 pages"):
        source.fetch(Http("/v1/items", records_path="items", paginate=Cursor("after", "next"), max_pages=2), {})
    assert len(server.seen) == 2


def test_pages_stop_once_max_rows_is_passed(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"items": [{"id": str(index)} for index in range(2)], "next": "c"})]
    with pytest.raises(TooManyRowsError):
        source.limited(timeout_s=None, max_rows=3).fetch(Http("/v1/items", records_path="items", paginate=Cursor("after", "next")), {})
    assert len(server.seen) == 2


def test_a_failure_on_a_later_page_is_classified_too(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"items": [{"id": "A"}], "next": "c"}), replying(503, text="down")]
    with pytest.raises(Transient):
        source.fetch(Http("/v1/items", records_path="items", paginate=Cursor("after", "next")), {})


def test_on_404_applies_to_the_first_page_and_a_404_on_a_later_page_is_invalid_data(server: Server, source: HttpSource) -> None:
    query = Http("/v1/items", records_path="items", paginate=Cursor("after", "next"), on_404="empty")
    server.replies = [replying(404, text="none")]
    assert source.fetch(query, {}).num_rows == 0
    server.seen.clear()
    server.replies = [replying(body={"items": [{"id": "A"}, {"id": "B"}], "next": "c"}), replying(404, text="no such page")]
    with pytest.raises(InvalidData, match="no such page"):
        source.fetch(query, {})
    assert len(server.seen) == 2


def test_an_empty_cursor_ends_the_pages(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"items": [{"id": "A"}], "next": ""})]
    table = source.fetch(Http("/v1/items", records_path="items", paginate=Cursor("after", "next")), {})
    assert table["id"].to_pylist() == ["A"]
    assert len(server.seen) == 1


# HttpSource with the loader


class Price(Row):
    item_id: str
    close: Annotated[Decimal, Precision(18, 4)]
    venue: str | None = None


def test_the_loader_retries_a_transient_reply_then_flattens_renames_and_fills_absent_columns(server: Server, source: HttpSource) -> None:
    server.replies = [
        replying(503, text="down"),
        replying(429, text="slow", headers={"Retry-After": "5"}),
        replying(text='{"data": [{"item_id": "A", "quote": {"close": 1.2345}}, {"item_id": "B", "quote": {"close": 99}}]}'),
    ]
    prices = Dataset("prices", Price, providers={"api": Provider("api", Http("/v1/prices/{as_of_date}", records_path="data"), rename={"quote.close": "close"})})
    waits: list[float] = []
    loader = Loader({"api": source}, policies={"api": Policy(retries=2, sparse=True)}, sleep=waits.append, wait=lambda _: 1.0)
    frame = loader.load(prices, as_of_date=AS_OF_DATE)
    assert frame["close"].tolist() == [Decimal("1.2345"), Decimal("99.0000")]
    assert frame["venue"].isna().all()
    assert waits == [1.0, 5.0]


def test_the_loader_gives_up_once_its_retries_are_spent(server: Server, source: HttpSource) -> None:
    server.replies = [replying(503, text="down")]
    prices = Dataset("prices", Price, source="api", query="/v1/prices")
    loader = Loader({"api": source}, policies={"api": Policy(retries=1)}, sleep=lambda _: None)
    with pytest.raises(Unavailable, match="failed 2 times"):
        loader.load(prices)
    assert len(server.seen) == 2


def test_a_fetch_function_reads_through_the_source_as_its_http_client(server: Server, source: HttpSource) -> None:
    server.replies = [replying(body={"rows": [{"item_id": "A", "close": "1.5"}]})]

    def fetch(ctx: FetchContext) -> list[dict[str, object]]:
        response = ctx.http.post("/v1/search", json={"asOf": str(ctx.binds["as_of_date"])})
        assert response.status_code == 200
        return cast("dict[str, list[dict[str, object]]]", response.json())["rows"]  # the reply's shape, as the API documents it

    prices = Dataset("prices", Price, source="api", query=fetch)
    frame = Loader({"api": source}, policies={"api": Policy(sparse=True)}).load(prices, as_of_date=AS_OF_DATE)
    assert frame["close"].tolist() == [Decimal("1.5000")]
    assert server.bodies() == [{"asOf": "2026-12-01"}]
    assert source.client is not None


@pytest.mark.parametrize(("empty", "rows"), [("allow", 0), ("not_ready", None)])
@pytest.mark.parametrize("reply", [replying(body=[]), replying(404, text="none")])
def test_an_empty_reply_to_a_sparse_load_follows_the_datasets_empty_rule(server: Server, source: HttpSource, reply: Reply, empty: Literal["allow", "not_ready"], rows: int | None) -> None:
    server.replies = [reply]
    prices = Dataset("prices", Price, source="api", query=Http("/v1/prices", on_404="empty"), empty=empty)
    loader = Loader({"api": source}, policies={"api": Policy(sparse=True)})
    if rows is None:
        with pytest.raises(NotReady):
            loader.load(prices)
    else:
        assert len(loader.load(prices)) == rows


def test_a_fetch_functions_records_have_a_column_for_a_key_the_first_omits(server: Server, source: HttpSource) -> None:
    def fetch(_: FetchContext) -> list[dict[str, object]]:
        return [{"item_id": "A", "close": "1.5"}, {"item_id": "B", "close": "2", "venue": "X"}]

    prices = Dataset("prices", Price, source="api", query=fetch)
    frame = Loader({"api": source}, policies={"api": Policy(sparse=True)}).load(prices)
    assert (frame["venue"].isna().tolist(), frame["venue"].iloc[1]) == ([True, False], "X")
    assert server.seen == []


def test_get_through_the_source_is_classified(server: Server, source: HttpSource) -> None:
    server.replies = [replying(503, text="down")]
    with pytest.raises(Transient):
        source.get("/v1/ping", params={"x": "1"})
    assert server.seen[0].url.params["x"] == "1"


def test_read_only_is_the_source_itself(source: HttpSource) -> None:
    with source.read_only() as scoped:
        assert scoped is source


# HttpPoster


@pytest.fixture
def waits() -> list[float]:
    return []


def poster(client: httpx.Client, waits: list[float], *, idempotent: bool, **options: object) -> HttpPoster:
    return HttpPoster(client, "/v1/orders", idempotent=idempotent, sleep=waits.append, clock=lambda: NOW, **options)  # ty: ignore[invalid-argument-type] -- options are HttpPoster's own


RECORDS: list[dict[str, object]] = [{"id": "A", "qty": 1}, {"id": "B", "qty": 2}, {"id": "C", "qty": 3}]


def test_poster_sends_records_as_one_json_list(server: Server, client: httpx.Client, waits: list[float]) -> None:
    assert poster(client, waits, idempotent=False).send(RECORDS) == 1
    (request,) = server.seen
    assert (request.method, request.url.path, request.headers["Content-Type"]) == ("POST", "/v1/orders", "application/json")
    assert json.loads(request.content) == RECORDS
    assert "Idempotency-Key" not in request.headers


def test_poster_sends_an_arrow_table_with_decimals_as_text_and_dates_as_iso(server: Server, client: httpx.Client, waits: list[float]) -> None:
    table = pa.table({"id": ["A"], "price": pa.array([Decimal("1.2300")], pa.decimal128(18, 4)), "day": [AS_OF_DATE]})
    poster(client, waits, idempotent=False).send(table)
    assert server.bodies() == [[{"id": "A", "price": "1.2300", "day": "2026-12-01"}]]


def test_poster_batches_and_numbers_its_idempotency_keys(server: Server, client: httpx.Client, waits: list[float]) -> None:
    assert poster(client, waits, idempotent=True, batch_size=2).send(RECORDS, idempotency_key="run-1") == 2
    assert server.bodies() == [RECORDS[:2], RECORDS[2:]]
    assert [request.headers["Idempotency-Key"] for request in server.seen] == ["run-1:0", "run-1:1"]


def test_poster_sends_the_key_itself_for_a_single_request(server: Server, client: httpx.Client, waits: list[float]) -> None:
    poster(client, waits, idempotent=True, batch_size=10).send(RECORDS, idempotency_key="run-1")
    assert server.seen[0].headers["Idempotency-Key"] == "run-1"


def test_poster_formats_each_body_as_told(server: Server, client: httpx.Client, waits: list[float]) -> None:
    assert poster(client, waits, idempotent=False, batch_size=1, format_body=lambda records: records[0]).send(RECORDS) == 3
    assert server.bodies() == RECORDS


def test_poster_sends_nothing_for_no_records_unless_told(server: Server, client: httpx.Client, waits: list[float]) -> None:
    assert poster(client, waits, idempotent=False, batch_size=2).send([]) == 0
    assert server.seen == []
    assert poster(client, waits, idempotent=False, batch_size=2, send_empty=True, format_body=lambda records: {"records": records}).send([]) == 1
    assert server.bodies() == [{"records": []}]


def test_poster_refuses_a_batch_size_below_one(client: httpx.Client, waits: list[float]) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        poster(client, waits, idempotent=False, batch_size=0)


@pytest.mark.parametrize(
    ("first", "wait"),
    [(replying(429, text="slow", headers={"Retry-After": "9"}), 9.0), (replying(500), 1.0), (replying(502), 1.0), (replying(503), 1.0), (replying(504), 1.0), (failing(httpx.ConnectError), 1.0)],
    ids=["429", "500", "502", "503", "504", "connect"],
)
def test_an_idempotent_poster_retries_a_transient_failure(server: Server, client: httpx.Client, waits: list[float], first: Reply, wait: float) -> None:
    server.replies = [first, replying(201, body={"ok": True})]
    assert poster(client, waits, idempotent=True).send(RECORDS, idempotency_key="k") == 1
    assert [request.headers["Idempotency-Key"] for request in server.seen] == ["k", "k"]
    assert waits == [wait]


def test_an_idempotent_poster_waits_longer_each_time_and_gives_up(server: Server, client: httpx.Client, waits: list[float]) -> None:
    server.replies = [replying(503, text="down")]
    with pytest.raises(Unavailable, match="failed 4 times, its retries spent") as caught:
        poster(client, waits, idempotent=True, retries=3).send(RECORDS)
    assert waits == [1.0, 2.0, 4.0]
    assert len(server.seen) == 4
    assert type(caught.value) is Unavailable
    assert isinstance(caught.value.__cause__, Transient)


@pytest.mark.parametrize("first", [replying(429, text="slow"), replying(503), failing(httpx.ConnectError)])
def test_a_poster_that_is_not_idempotent_never_retries(server: Server, client: httpx.Client, waits: list[float], first: Reply) -> None:
    server.replies = [first, replying(201)]
    with pytest.raises(Unavailable, match="not retried, since the endpoint is not declared idempotent"):
        poster(client, waits, idempotent=False).send(RECORDS)
    assert len(server.seen) == 1
    assert waits == []


@pytest.mark.parametrize(("status", "kind"), [(401, RunError), (403, RunError), (400, InvalidData), (422, InvalidData)])
def test_a_poster_raises_a_client_error_without_retrying(server: Server, client: httpx.Client, waits: list[float], status: int, kind: type[RunError]) -> None:
    server.replies = [replying(status, text="refused")]
    with pytest.raises(kind) as caught:
        poster(client, waits, idempotent=True).send(RECORDS)
    assert type(caught.value) is kind
    assert len(server.seen) == 1


def test_a_poster_says_how_many_requests_landed_before_one_failed(server: Server, client: httpx.Client, waits: list[float]) -> None:
    server.replies = [replying(201), replying(422, text="bad record")]
    with pytest.raises(InvalidData) as caught:
        poster(client, waits, idempotent=False, batch_size=2).send(RECORDS)
    assert "1 of 2 requests to /v1/orders had already been sent" in caught.value.__notes__


@pytest.mark.parametrize("value", [float("nan"), float("inf"), pd.NaT])
def test_poster_refuses_a_value_json_cannot_carry_and_sends_nothing(server: Server, client: httpx.Client, waits: list[float], value: object) -> None:
    with pytest.raises(InvalidData):
        poster(client, waits, idempotent=True).send([{"id": "A", "value": value}])
    assert server.seen == []


def test_poster_requires_idempotent_to_be_said(client: httpx.Client) -> None:
    with pytest.raises(TypeError, match="idempotent"):
        HttpPoster(client, "/v1/orders")  # ty: ignore[missing-argument] -- the point of the test


@pytest.mark.parametrize("retries", [0, 3])
def test_build_client_honors_corporate_proxies_and_no_proxy(monkeypatch: pytest.MonkeyPatch, retries: int) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.contoso.com:8080")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.contoso.com:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,.internal.contoso.com,10.0.0.1")

    with build_client(BASE, retries=retries) as built:
        ext_https = built._transport_for_url(httpx.URL("https://api.contoso.com/v1"))  # noqa: SLF001 -- verifying httpx proxy mount selection
        ext_http = built._transport_for_url(httpx.URL("http://api.contoso.com/v1"))  # noqa: SLF001 -- verifying httpx proxy mount selection
        internal = built._transport_for_url(httpx.URL("https://svc.internal.contoso.com/v1"))  # noqa: SLF001 -- verifying NO_PROXY bypass
        local = built._transport_for_url(httpx.URL("http://localhost:8000/v1"))  # noqa: SLF001 -- verifying NO_PROXY bypass
        assert isinstance(ext_https, httpx.HTTPTransport)
        assert isinstance(ext_http, httpx.HTTPTransport)
        assert isinstance(internal, httpx.HTTPTransport)
        assert isinstance(local, httpx.HTTPTransport)
        assert type(ext_https._pool).__name__ == "HTTPProxy"  # noqa: SLF001 -- httpcore proxy pool
        assert type(ext_http._pool).__name__ == "HTTPProxy"  # noqa: SLF001 -- httpcore proxy pool
        assert type(internal._pool).__name__ == "ConnectionPool"  # noqa: SLF001 -- direct pool
        assert type(local._pool).__name__ == "ConnectionPool"  # noqa: SLF001 -- direct pool
        assert getattr(internal._pool, "_retries") == retries  # noqa: B009, SLF001 -- verify configured retries


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "Infinity"])
def test_retry_after_rejects_non_finite_numbers(value: str) -> None:
    assert retry_after(httpx.Response(429, headers={"Retry-After": value}), NOW) is None


def test_retry_after_treats_naive_http_date_as_utc() -> None:
    naive_header = "Tue, 01 Dec 2026 18:01:00 -0000"
    assert retry_after(httpx.Response(429, headers={"Retry-After": naive_header}), NOW) == 60.0


def test_check_strips_query_string_when_logging(server: Server, client: httpx.Client, caplog: pytest.LogCaptureFixture) -> None:
    server.replies = [replying(body={"ok": True})]
    with caplog.at_level(logging.INFO, logger="fi_core.http"):
        client.get("/v1/ping?api_key=SECRET&date=2026-12-01")
    (logged,) = [r for r in caplog.records if r.getMessage() == "http"]
    assert vars(logged)["url"] == f"{BASE}/v1/ping"
    assert "SECRET" not in caplog.text


def test_path_binds_are_percent_encoded_but_params_and_body_stay_raw(server: Server, source: HttpSource) -> None:
    source.fetch(Http("/v1/items/{item_id}", method="POST", params={"q": "{item_id}"}, body={"id": "{item_id}"}), {"item_id": "A/B?x=1#f"})
    (request,) = server.seen
    assert request.url.raw_path.startswith(b"/v1/items/A%2FB%3Fx%3D1%23f")
    assert request.url.params["q"] == "A/B?x=1#f"
    assert server.bodies() == [{"id": "A/B?x=1#f"}]


@pytest.mark.parametrize("bad_link", ["https://evil.example.com/v1/items?page=2", "http://api.contoso.com/v1/items?page=2", "//evil.example.com/v1/items"])
def test_next_link_refuses_cross_origin_and_scheme_downgrade(server: Server, source: HttpSource, bad_link: str) -> None:
    server.replies = [replying(body={"data": [{"id": "A"}], "links": {"next": bad_link}})]
    with pytest.raises(InvalidData, match="leaves the client's origin"):
        source.fetch(Http("/v1/items", records_path="data", paginate=NextLink("links.next")), {})
    assert len(server.seen) == 1


def test_redirect_3xx_is_a_run_error_naming_location(server: Server, source: HttpSource) -> None:
    server.replies = [replying(302, text="", headers={"Location": "https://login.contoso.com/sso"})]
    with pytest.raises(RunError, match=r"unexpected redirect 302.*https://login\.contoso\.com/sso") as caught:
        source.fetch("/v1/prices", {})
    assert type(caught.value) is RunError


def test_poster_validates_retries_caps_retry_after_and_preserves_custom_content_type(server: Server, client: httpx.Client, waits: list[float]) -> None:
    with pytest.raises(ValueError, match="retries"):
        poster(client, waits, idempotent=True, retries=-1)
    with pytest.raises(ValueError, match="retries"):
        poster(client, waits, idempotent=True, retries=True)

    server.replies = [replying(429, text="slow", headers={"Retry-After": "86400"}), replying(200)]
    poster(client, waits, idempotent=True, max_wait_s=60.0).send(RECORDS)
    assert waits == [60.0]

    server.seen.clear()
    server.replies = [replying(200)]
    with open_client(BASE, headers={"content-type": "application/vnd.contoso+json"}, transport=httpx.MockTransport(server)) as custom_client:
        poster(custom_client, [], idempotent=False).send(RECORDS)
    assert server.seen[0].headers["content-type"] == "application/vnd.contoso+json"


def test_open_client_redact_url_path_hides_webhook_secret_token(server: Server, caplog: pytest.LogCaptureFixture) -> None:
    server.replies = [replying(200)]
    with caplog.at_level("INFO", logger="fi_core.http"), open_client("", transport=httpx.MockTransport(server), redact_url_path=True) as webhook_client:
        webhook_client.post("https://hooks.contoso.com/services/T123/B456/TOPSECRETTOKEN", json={"text": "hi"})
    record = next(item for item in caplog.records if item.msg == "http")
    assert getattr(record, "url", "") == "https://hooks.contoso.com/..."
    assert "TOPSECRETTOKEN" not in str(getattr(record, "url", ""))
