"""HTTP, the `http` kind: one client factory for every API, `HttpSource` for JSON APIs that answer with records, and
`HttpPoster`, which delivers records to one.

**The client.** `open_client` sets a deadline on every call, logs each call as an `http` record (`method`, `url`,
`status`, `ms`), and raises `httpx.HTTPStatusError` on any 4xx or 5xx reply, with the server's reply as a note. Its
transport retries only a connection that failed to open (`retries=3`), which is safe for a POST.

**Reading.** `HttpSource` never retries a read: it classifies each failure and the loader retries, within its deadline.

| Failure | Raises |
|---|---|
| connection failed, timed out | `Transient` |
| 429 | `Transient`, waiting `Retry-After` (seconds or an HTTP date) |
| 500, 502, 503, 504 | `Transient` |
| 401, 403 | `RunError` (exit 1): the sign-in is wrong |
| 404 | as `Http.on_404` says: `NotReady` (exit 3), no rows, or `InvalidData` (exit 5) |
| any other 4xx, a reply that is not records | `InvalidData` (exit 5) |
| any other 5xx | `RunError` (exit 1) |

A `str` query is a GET of a path: `{bind}` in it is filled from the binds, and every bind it does not name is sent as a
query parameter, a list repeating its name (`?ids=A&ids=B`). An `Http` query fills `{bind}` in its `path`, its `params`
values and the strings of its `body`; a value that is only `{bind}` becomes the bind itself, so a list is sent as a JSON
array or a repeated parameter. Numbers with a point arrive as exact `Decimal`s. Records become `pa.Table.from_pylist`:
a nested object is a struct column, which the loader flattens to dot-paths, and a key some records omit is null in
them.

**Writing.** `HttpPoster` sends records as a JSON list (or the body `format_body` makes), in batches of `batch_size`.
It retries a failed call only when told the endpoint is `idempotent`; otherwise a write that may have landed is never
sent twice."""

import json
import logging
import string
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from itertools import batched
from typing import Literal, cast

import httpx
import pyarrow as pa
from pydantic import ConfigDict, Field, HttpUrl

from fi_core.data.dataset import Cursor, Http, NextLink
from fi_core.data.source import Bind, SourceConfig, TooManyRowsError, Transient
from fi_core.errors import InvalidData, NotReady, RunError, Unavailable
from fi_core.logs import ms_since, utc_now

log = logging.getLogger(__name__)

TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
"""Replies worth trying again: too many requests, or a server or gateway that failed or is down for now."""
SIGN_IN_STATUS = frozenset({401, 403})
_START = "fi_core_start"
_REPLY_CHARS = 2000


class HttpConfig(SourceConfig):
    model_config = ConfigDict(extra="forbid")

    url: HttpUrl
    """The API's base URL; a dataset's query is a path under it."""
    headers: dict[str, str] = Field(default_factory=dict)
    """Sent with every call, such as an API key: `{ "X-Api-Key" = "${CONTOSO_API_KEY}" }`."""


def build_client(base_url: str, *, headers: Mapping[str, str] | None = None, timeout_s: float = 120.0, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """A client under `base_url` with a deadline on every call, which logs each call and raises on any 4xx or 5xx reply.
    `transport` replaces the one that retries failed connections, as `httpx.MockTransport` in a test. Close it."""
    return httpx.Client(
        base_url=base_url,
        headers=dict(headers or {}),
        timeout=timeout_s,
        transport=transport if transport is not None else httpx.HTTPTransport(retries=3),
        event_hooks={"request": [_start], "response": [_check]},
    )


@contextmanager
def open_client(base_url: str, *, headers: Mapping[str, str] | None = None, timeout_s: float = 120.0, transport: httpx.BaseTransport | None = None) -> Generator[httpx.Client]:
    """`build_client`, closed when the block ends."""
    with build_client(base_url, headers=headers, timeout_s=timeout_s, transport=transport) as client:
        yield client


def _start(request: httpx.Request) -> None:
    request.extensions[_START] = time.perf_counter()


def _check(response: httpx.Response) -> None:
    response.read()  # so `ms` runs to the last byte; the caller gets the same body
    request = response.request
    log.info("http", extra={"method": request.method, "url": str(request.url), "status": response.status_code, "ms": ms_since(request.extensions[_START])})
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        error.add_note(f"the server replied: {response.text[:_REPLY_CHARS]}")  # its reply usually says what was wrong
        raise


def backoff(attempt: int) -> float:
    """Seconds to wait before retry `attempt`, from 0: 1, 2, 4 and so on, to 30 at most, as the loader waits."""
    return float(min(2**attempt, 30))


def retry_after(response: httpx.Response, now: datetime) -> float | None:
    """Seconds `Retry-After` asks a client to wait, as a number of seconds or an HTTP date; None without one, or with
    one that is neither."""
    value = response.headers.get("Retry-After")
    if value is None or not value.strip():
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except TypeError, ValueError:
        return None
    return max((when.astimezone(UTC) - now).total_seconds(), 0.0)


def _send(
    client: httpx.Client, method: str, url: str, *, params: Mapping[str, str | list[str]] | None = None, body: object = None, headers: Mapping[str, str] | None = None, timeout: float | None = None
) -> httpx.Response:
    """One call, its reply whatever its status: a client from `open_client` raises on 4xx and 5xx, a plain one does
    not, and both are classified by `_failure`. A body is JSON, a decimal as text."""
    query = dict(params) if params is not None and len(params) else None
    content, sent = (_dumps(body), {**(headers or {}), "Content-Type": "application/json"}) if body is not None else (None, headers)
    try:
        return client.request(method, url, params=query, content=content, headers=sent, timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT)
    except httpx.HTTPStatusError as error:
        return error.response


def _failure(response: httpx.Response, what: str, *, now: datetime) -> Exception:
    """A failed reply as the error a scheduler acts on. 404 is the caller's to decide first."""
    status = response.status_code
    message = f"{what}: the server replied {status} {response.reason_phrase}: {response.text[:_REPLY_CHARS]}"
    if status in TRANSIENT_STATUS:
        return Transient(message, retry_after_s=retry_after(response, now) if status == 429 else None)  # noqa: PLR2004 -- too many requests
    if status in SIGN_IN_STATUS:
        return RunError(f"{message}: is the source's sign-in (its headers) right, and does it grant this call?")
    if status < 500:  # noqa: PLR2004 -- the client's mistake
        return InvalidData(message)
    return RunError(message)


@dataclass(frozen=True)
class HttpSource:
    """A source for a JSON API under one client's base URL. HTTP has no transactions: in a read-only scope, each call is
    still its own read. A fetch function reads through it with `get` and `post`, classified as `fetch`'s calls are."""

    client: httpx.Client
    max_rows: int = 1_000_000
    timeout_s: float = 120.0
    clock: Callable[[], datetime] = utc_now
    """Now, to read a `Retry-After` date against."""

    def fetch(self, query: str | Http, binds: Mapping[str, Bind], /) -> pa.Table:
        if isinstance(query, str):
            path = _format(query, binds, what=query)
            named = _fields(query)
            spec = Http(path=path)
            params = {name: _param(value) for name, value in binds.items() if name not in named}
        else:
            spec = query
            path = _format(query.path, binds, what=query.path)
            params = {name: _param(_fill(value, binds, what=f"{query.path} params.{name}")) for name, value in query.params.items()}
        body = _filled_body(spec.body, binds, what=path) if spec.body is not None else None
        return self._pages(spec, path, params, body)

    def get(self, url: str, *, params: Mapping[str, str] | None = None) -> httpx.Response:
        return self._call("GET", url, what=url, params=dict(params or {}))

    def post(self, url: str, *, json: object = None, params: Mapping[str, str] | None = None) -> httpx.Response:
        return self._call("POST", url, what=url, params=dict(params or {}), body=json)

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> HttpSource:
        """This source with a dataset's own limits in place of its defaults."""
        return replace(self, timeout_s=timeout_s or self.timeout_s, max_rows=max_rows or self.max_rows)

    def read_only(self) -> nullcontext[HttpSource]:
        return nullcontext(self)

    def _pages(self, spec: Http, path: str, params: dict[str, str | list[str]], body: object) -> pa.Table:
        records: list[dict[str, object]] = []
        url, page = path, 0
        while True:
            page += 1
            response = self._call(spec.method, url, what=path, params=params, body=body, on_404=spec.on_404)
            if response.status_code == 404:  # noqa: PLR2004 -- on_404 says this is no rows
                return pa.table({})
            payload = _json(response, what=path)
            records += _records(payload, spec.records_path, what=path)
            if len(records) > self.max_rows:
                raise TooManyRowsError(path, self.max_rows)
            following = _at(payload, spec.paginate.path) if spec.paginate is not None else None
            if following is None:
                return _table(records, what=path)
            if page >= spec.max_pages:
                msg = f"{path}: more than {spec.max_pages} pages, its max_pages: is a filter missing, or does the limit need raising?"
                raise InvalidData(msg)
            if isinstance(spec.paginate, NextLink):
                url, params = str(following), dict[str, str | list[str]]()  # the link carries the next page's parameters
            else:
                params = params | {cast("Cursor", spec.paginate).param: str(following)}

    def _call(self, method: str, url: str, *, what: str, params: Mapping[str, str | list[str]], body: object = None, on_404: Literal["error", "not_ready", "empty"] = "error") -> httpx.Response:
        try:
            response = _send(self.client, method, url, params=params, body=body, timeout=self.timeout_s)
        except httpx.TransportError as error:
            msg = f"{what}: {type(error).__name__}: {error}"
            raise Transient(msg) from error
        if response.is_success:
            return response
        if response.status_code == 404 and on_404 != "error":  # noqa: PLR2004 -- not found
            if on_404 == "empty":
                return response
            msg = f"{what}: the server replied 404: has its data landed?"
            raise NotReady(msg)
        raise _failure(response, what, now=self.clock())


def _fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def _format(text: str, binds: Mapping[str, Bind], *, what: str) -> str:
    """`text` with each `{bind}` (and `{bind:spec}`) filled: a date as ISO 8601. A list cannot fill part of a string."""
    out = []
    for literal, name, spec, _ in string.Formatter().parse(text):
        out.append(literal)
        if name is None:
            continue
        if name not in binds:
            msg = f"{what} names {{{name}}}, and its binds are {sorted(binds) or 'none'}"
            raise LookupError(msg)
        value = binds[name]
        if isinstance(value, tuple):
            msg = f"{what}: {{{name}}} is a list, which fills a whole parameter or body value, not part of a string"
            raise TypeError(msg)
        out.append(format(value, spec) if spec is not None and spec != "" else _text(value))
    return "".join(out)


def _fill(text: str, binds: Mapping[str, Bind], *, what: str) -> Bind:
    """A value that is only `{bind}` is the bind itself; any other is formatted."""
    match list(string.Formatter().parse(text)):
        case [("", str() as name, "" | None, None)] if name in binds:
            return binds[name]
        case _:
            pass
    return _format(text, binds, what=what)


def _filled_body(body: object, binds: Mapping[str, Bind], *, what: str) -> object:
    match body:
        case str():
            filled = _fill(body, binds, what=f"{what} body")
            return [_json_value(item) for item in filled] if isinstance(filled, tuple) else _json_value(filled)
        case Mapping():
            return {str(key): _filled_body(value, binds, what=what) for key, value in cast("Mapping[object, object]", body).items()}
        case list() | tuple():
            return [_filled_body(item, binds, what=what) for item in cast("Sequence[object]", body)]
        case _:
            return body


def _text(value: object) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)


def _json_value(value: object) -> object:
    return value.isoformat() if isinstance(value, date) else value


def _param(value: Bind) -> str | list[str]:
    return [_text(item) for item in value] if isinstance(value, tuple) else _text(value)


def _dumps(body: object) -> bytes:
    return json.dumps(body, default=_json_default, separators=(",", ":")).encode()


def _json_default(value: object) -> object:
    """A decimal as text, so no reader rounds it; a date or datetime as ISO 8601."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    msg = f"{type(value).__name__} is not JSON: {value!r}"
    raise TypeError(msg)


def _json(response: httpx.Response, *, what: str) -> object:
    try:
        return json.loads(response.content, parse_float=Decimal)
    except ValueError as error:  # JSONDecodeError and UnicodeDecodeError both
        msg = f"{what}: the reply is not JSON: {error}"
        raise InvalidData(msg) from error


def _at(payload: object, path: str) -> object:
    """The value at a dot-path, or None where any step is missing."""
    current = payload
    for step in path.split("."):
        if not isinstance(current, Mapping) or step not in current:
            return None
        current = cast("Mapping[str, object]", current)[step]
    return current


def _records(payload: object, records_path: str | None, *, what: str) -> list[dict[str, object]]:
    found = payload
    if records_path is not None:
        for step in records_path.split("."):
            if not isinstance(found, Mapping) or step not in found:
                msg = f"{what}: the reply has no {records_path!r}, its records_path (no {step!r})"
                raise InvalidData(msg)
            found = cast("Mapping[str, object]", found)[step]
    if not isinstance(found, list):
        where = f"at {records_path!r}" if records_path is not None else "the reply"
        msg = f"{what}: {where} is a {type(found).__name__}, not a list of records: is records_path right?"
        raise InvalidData(msg)
    items = cast("list[object]", found)
    if bad := [index for index, item in enumerate(items) if not isinstance(item, dict)]:
        msg = f"{what}: records {bad[:3]} are not JSON objects"
        raise InvalidData(msg)
    return [cast("dict[str, object]", item) for item in items]


def _table(records: list[dict[str, object]], *, what: str) -> pa.Table:
    """Records as Arrow, with a column for every key any record has: null where a record omits it."""
    names = dict.fromkeys(name for record in records for name in record)
    return pa.table({name: _column([record.get(name) for record in records], name, what=what) for name in names})


def _column(values: list[object], name: str, *, what: str) -> pa.Array:
    try:
        return pa.array(values)
    except pa.ArrowInvalid, pa.ArrowTypeError:
        pass
    try:  # JSON writes a whole price as 99 among prices as 1.2345: one decimal column, not a clash
        return pa.array(_unified(values))
    except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
        msg = f"{what}: field {name!r} holds values of more than one type: {error}"
        raise InvalidData(msg) from error


def _unified(values: Sequence[object]) -> list[object]:
    """`values` with each whole number a `Decimal` where others beside it, at the same path, are decimals."""
    present = [value for value in values if value is not None]
    if present and all(isinstance(value, dict) for value in present):
        mappings = cast("Sequence[dict[str, object] | None]", values)
        keys = dict.fromkeys(key for mapping in mappings if mapping is not None for key in mapping)
        columns = {key: _unified([mapping.get(key) if mapping is not None else None for mapping in mappings]) for key in keys}
        return [None if mapping is None else {key: columns[key][index] for key in keys} for index, mapping in enumerate(mappings)]
    if present and all(isinstance(value, list) for value in present):
        lists = cast("Sequence[list[object] | None]", values)
        flat = iter(_unified([item for items in lists if items is not None for item in items]))
        return [None if items is None else [next(flat) for _ in items] for items in lists]
    if any(isinstance(value, Decimal) for value in present):
        return [Decimal(value) if isinstance(value, int) and not isinstance(value, bool) else value for value in values]
    return list(values)


@dataclass(frozen=True)
class HttpPoster:
    """Sends records to one endpoint with a pooled client, such as one from `open_client`.

    `idempotent` is required: say whether the endpoint applies a request sent twice once. Only then is a failure worth
    retrying (429, 500, 502, 503, 504, a failed connection) retried, waiting 1, 2, 4 seconds and so on (at least
    `Retry-After`), `retries` times; spent, it raises `Unavailable`. Otherwise the first such failure raises
    `Unavailable`, since the write may have landed. 401 and 403 raise `RunError`, any other 4xx `InvalidData`."""

    client: httpx.Client
    url: str
    _: KW_ONLY
    idempotent: bool
    batch_size: int | None = None
    """Records per request; None sends them all in one."""
    send_empty: bool = False
    """Send a request for no records; otherwise none is sent."""
    format_body: Callable[[list[dict[str, object]]], object] | None = None
    """One request's body from its records; None sends them as a JSON list. A single-record API takes `batch_size=1`
    and `lambda records: records[0]`."""
    retries: int = 3
    wait: Callable[[int], float] = backoff
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], datetime] = utc_now

    def __post_init__(self) -> None:
        if self.batch_size is not None and self.batch_size < 1:
            msg = f"HttpPoster({self.url}): batch_size is at least 1, not {self.batch_size}"
            raise ValueError(msg)

    def send(self, records: pa.Table | Sequence[Mapping[str, object]], *, idempotency_key: str | None = None) -> int:
        """Send `records`; returns the number of requests sent. With `idempotency_key`, each request carries an
        `Idempotency-Key` header: the key itself for one request, `KEY:i` for request `i` of several."""
        rows = records.to_pylist() if isinstance(records, pa.Table) else [dict(record) for record in records]
        if not rows and not self.send_empty:
            log.info("nothing to send", extra={"url": self.url})
            return 0
        chunks = [list(chunk) for chunk in batched(rows, self.batch_size, strict=False)] if self.batch_size is not None and rows else [rows]
        for index, chunk in enumerate(chunks):
            headers = {}
            if idempotency_key is not None:
                headers["Idempotency-Key"] = idempotency_key if len(chunks) == 1 else f"{idempotency_key}:{index}"
            body = self.format_body(chunk) if self.format_body is not None else chunk
            try:
                self._post(body, headers, what=f"{self.url} (request {index + 1} of {len(chunks)})")
            except Exception as error:
                if index:
                    error.add_note(f"{index} of {len(chunks)} requests to {self.url} had already been sent")
                raise
        return len(chunks)

    def _post(self, body: object, headers: Mapping[str, str], *, what: str) -> None:
        attempt = 0
        while True:
            try:
                response = _send(self.client, "POST", self.url, body=body, headers=headers)
            except httpx.TransportError as error:
                failure: Exception = Transient(f"{what}: {type(error).__name__}: {error}")
                failure.__cause__ = error
            else:
                if response.is_success:
                    return
                failure = _failure(response, what, now=self.clock())
            if not isinstance(failure, Transient):
                raise failure
            if not self.idempotent:
                msg = f"{failure}: not retried, since the endpoint is not declared idempotent and the write may have landed"
                raise Unavailable(msg) from failure
            if attempt >= self.retries:
                msg = f"{what}: failed {attempt + 1} times, its retries spent: {failure}"
                raise Unavailable(msg) from failure
            pause = max(self.wait(attempt), failure.retry_after_s or 0.0)
            log.warning("http post failed transiently; retrying", extra={"url": self.url, "attempt": attempt + 1, "wait_s": pause, "error": str(failure)})
            self.sleep(pause)
            attempt += 1
