"""The `Loader`, which fetches datasets through their sources and validates them, and `load_all`, which loads a run's
datasets as a graph. Loading is raw acquisition: a frame holds what its source returned, held to its row and nothing
more.

The loader is scope-agnostic: a run's scope is a mapping of binds, as `{"as_of_date": d}`, or `interval_start` and
`interval_end`, and a query takes the ones it names. `portfolios` is the one reserved list bind: the ids a dataset
with `per` is read in batches of. Which portfolios a run reads is its framework's business, and so is any dataset that
lists them: a framework loads it first and passes it as `loaded`.

There is one retry loop, here: a source raises `Transient` for a failure worth retrying, and the loader waits (at
least the source's `retry_after_s`) and tries again as its source's `Policy` says, within the load's deadline. A
`Cache`, given to a loader, may answer a `cacheable` dataset by its `Dataset.cache_key`, after its layers and before
its source; it keeps only loads that passed validation and `check`."""

import contextvars
import hashlib
import logging
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from itertools import batched
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, Self, cast, runtime_checkable

import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from fi_core import _arrow
from fi_core.data._records import records_table
from fi_core.data.dataset import Cursor, Dataset, Http, HttpClient, NextLink, Part, Provider, Query, TablePart
from fi_core.data.graph import checked
from fi_core.data.layers import Layer, Patched, Patches, TableFetch, answering, select_portfolios
from fi_core.data.row import columns, convert_column, empty_table, frame, table_from_conformed
from fi_core.data.shadow import ShadowReport, ShadowRoute, failed, reconcile
from fi_core.data.source import Bind, Columns, Source, TooManyRowsError, Transient
from fi_core.errors import InvalidData, SchemaError, Unavailable
from fi_core.logs import brief, ms_since, timed, to_json, utc_now

__all__ = ["PORTFOLIOS", "Cache", "DatasetRead", "Limited", "LoadBind", "Loaded", "Loader", "Policy", "Reads", "Skipped", "TaskGroup", "backoff", "load_all"]

log = logging.getLogger(__name__)
_stop: ContextVar[threading.Event | None] = ContextVar("_stop", default=None)  # set when a call in a `TaskGroup` fails

PORTFOLIOS = "portfolios"
"""The reserved list bind: the portfolio ids a dataset with `per` is read in batches of."""
_MAX_BATCH_WORKERS = 32

type LoadBind = Bind | list[str] | list[int] | list[float] | list[date] | list[datetime]
"""A value given to `Loader.load`: a bind, or a list where a tuple is meant."""
type _LandedPart = tuple[pa.Table, pd.DataFrame, pd.DataFrame]
"""Canonical Arrow table, its single pandas view, and dropped rows."""


@runtime_checkable
class _TableLayer(Protocol):
    def read_table(self, dataset: Dataset, fetch: TableFetch, *, portfolios: Sequence[str] | None = None, as_of_date: date | None = None) -> TablePart: ...


class Skipped(Exception):  # noqa: N818 -- not an error: the call was never made
    """A load that never reached its source, because another load in its `TaskGroup` had already failed."""


class TaskGroup:
    """Runs each submitted call in a thread and waits for them all on exit. The first failure stops the rest: loads
    waiting for a source's slot are skipped, and those already running end at their source's timeout. Nested groups
    share the stop. Given `end`, a `time.monotonic()` reading, the group stops waiting then and raises `Unavailable`;
    the calls in flight end by then too, since each call's timeout is at most what is left of the deadline. One
    exception: a SQL statement in a read-only transaction keeps its connection's timeout."""

    def __init__(self, *, end: float | None = None, deadline_s: float | None = None, max_workers: int | None = None) -> None:
        self._stop = _stop.get() or threading.Event()
        self._lock = threading.Lock()
        self._errors: list[BaseException] = []
        self._futures: list[Future[object]] = []
        self._end, self._deadline_s = end, deadline_s
        workers = max(1, max_workers) if max_workers is not None else sys.maxsize
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        ctx = contextvars.copy_context()

        def run() -> T:
            def inner() -> T:
                _stop.set(self._stop)
                return fn(*args, **kwargs)

            try:
                return ctx.run(inner)
            except BaseException as error:
                with self._lock:
                    self._errors.append(error)
                self._stop.set()
                raise

        future = self._pool.submit(run)
        self._futures.append(cast("Future[object]", future))
        return future

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, _exc_val: BaseException | None, _exc_tb: object) -> None:
        if exc_type is not None:
            self._stop.set()
            self._pool.shutdown(wait=False, cancel_futures=True)
            return
        if self._end is not None:
            pending = wait(self._futures, timeout=max(0.0, self._end - time.monotonic())).not_done
            if pending:
                self._stop.set()
                self._pool.shutdown(wait=False, cancel_futures=True)
                with self._lock:
                    errors = list(self._errors)
                if errors:
                    raise next((error for error in errors if not isinstance(error, Skipped)), errors[0])
                msg = f"the load passed its deadline{_format_deadline(self._deadline_s)} with {len(pending)} loads unfinished"
                raise Unavailable(msg)
        self._pool.shutdown()
        with self._lock:
            errors = list(self._errors)
        if errors:
            raise next((error for error in errors if not isinstance(error, Skipped)), errors[0])


def _format_deadline(deadline_s: float | None) -> str:
    return f" of {deadline_s:g} seconds" if deadline_s is not None else ""


class Cache(Protocol):
    """Where a `Loader` keeps frames of cacheable datasets between loads, by `Dataset.cache_key`. It decides nothing
    about freshness: a load with `fresh=True` bypasses it."""

    @property
    def name(self) -> str: ...

    def get(self, key: str, dataset: Dataset) -> pd.DataFrame | None: ...

    def put(self, key: str, dataset: Dataset, frame: pd.DataFrame) -> None: ...


@runtime_checkable
class Limited(Protocol):
    """A source that takes a dataset's own limits, which override its defaults."""

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> Source: ...


class DatasetRead(BaseModel):
    """How a run got one dataset, as its record keeps it."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    source: str | None = None
    """The source it was read from, or for a file, `file:` and its path; None where a layer or a cache answered it."""
    provider: str | None = None
    layer: str = "source"
    """What answered it: `source`, a layer (`folder:PATH`, `run:RUN_ID`) or a cache (`cache:NAME`)."""
    rows: int | None = None
    dropped: int = 0
    seconds: float | None = None
    """From when what it needs had loaded to when it landed."""
    retries: int = 0
    fetched_at: datetime | None = None
    """When its source was first asked for it; None where a layer or a cache answered it."""
    shadow_diffs: int | None = None
    shadow_error: str | None = None
    """Why its shadow failed to load; None when it loaded, or has no shadow."""


def _earlier(a: datetime | None, b: datetime | None) -> bool:
    if a is None:
        return False
    if b is None:
        return True
    if (a.tzinfo is None) != (b.tzinfo is None):
        return a.replace(tzinfo=UTC) < b.replace(tzinfo=UTC)
    return a < b


class Reads:
    """Each dataset's source calls, as they finish: concurrently, so thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_dataset: dict[str, DatasetRead] = {}

    def add(self, dataset: str, read: DatasetRead) -> None:
        """A dataset loaded in several calls keeps its oldest call's time, and the retries of all of them."""
        with self._lock:
            if (seen := self._by_dataset.get(dataset)) is None:
                self._by_dataset[dataset] = read
            else:
                oldest = read if _earlier(read.fetched_at, seen.fetched_at) else seen
                self._by_dataset[dataset] = oldest.model_copy(update={"retries": seen.retries + read.retries})

    def set(self, dataset: str, read: DatasetRead) -> None:
        with self._lock:
            self._by_dataset[dataset] = read

    def get(self, dataset: str) -> DatasetRead | None:
        with self._lock:
            return self._by_dataset.get(dataset)


@dataclass(frozen=True)
class Policy:
    """How the loader treats one source."""

    retries: int = 0
    """How often a `Transient` failure is retried."""
    batch_size: int = 1000
    whole: bool = False
    """It returns every row whatever a call binds, as a file does: a dataset from it is read in one call, and cut to
    the batch's portfolios where it has `per`."""
    sparse: bool = False
    """A declared nullable column it does not return is null, as for a JSON API that omits null fields; otherwise a
    missing column fails, as it must for SQL."""
    timeout_s: float | None = None
    """The source's own timeout on a call, which a dataset's `timeout` and the load's deadline shorten."""


def backoff(attempt: int) -> float:
    """Seconds to wait before retry `attempt`, from 0: 1, 2, 4 and so on, to 30 at most."""
    return float(min(2**attempt, 30))


@dataclass(frozen=True)
class _Context:
    binds: Mapping[str, Bind]
    http: HttpClient


def _missing(name: str, reader: str) -> str:
    return f"{reader} reads from {name}, which is not defined: define it in the environments file"


@dataclass(frozen=True)
class Loader:
    """Fetches datasets through their sources, by name. Thread-safe."""

    sources: Mapping[str, Source]
    limits: Mapping[str, threading.Semaphore] = field(default_factory=dict)
    """Calls each source may serve at once; none: unbounded."""
    policies: Mapping[str, Policy] = field(default_factory=dict)
    reads: Reads | None = None
    """Set for a run: how each load got its data."""
    clock: Callable[[], datetime] = utc_now
    deadline_s: float | None = None
    """The most a whole `load_all` or `load` may take."""
    end: float | None = None
    """Set for a run: when its deadline passes, as a `time.monotonic()` reading."""
    wait: Callable[[int], float] = backoff
    sleep: Callable[[float], None] = time.sleep
    scoped: Mapping[str, Source] = field(default_factory=dict)
    """Sources in a read-only transaction, by name."""
    missing: Callable[[str, str], str] = _missing
    layers: Sequence[Layer] = ()
    """The environment's data folders, which answer a dataset after a load's own layers and before its source."""
    default_provider: str | None = None
    providers: Mapping[str, str | ShadowRoute] = field(default_factory=dict)
    """Per-dataset provider choices, or shadow routes."""
    on_shadow: Callable[[ShadowReport], None] | None = None
    cache: Cache | None = None
    environment: str | None = None
    """Optional environment name, included in `Dataset.cache_key` so environments never collide."""

    def _with_deadline(self) -> Loader:
        if self.end is not None or self.deadline_s is None:
            return self
        return replace(self, end=time.monotonic() + self.deadline_s)

    def resolve_with_reason(self, dataset: Dataset, provider: str | None = None) -> tuple[str | None, Provider, str]:
        """The provider that answers `dataset`, plus which rule chose it."""
        if provider is not None:
            return provider, dataset.provider(provider), "explicit override"
        if dataset.pinned or not dataset.providers:
            reason = "dataset pinned provider" if dataset.pinned else "single-source dataset"
            return (dataset.default_provider if dataset.pinned else None), dataset.provider(), reason
        if (route := self.providers.get(dataset.name)) is not None:
            if isinstance(route, ShadowRoute):
                dataset.provider(route.shadow)  # a missing shadow fails now, not at the first load
                return route.primary, dataset.provider(route.primary), f"environment shadow route ({route.primary} vs {route.shadow})"
            return route, dataset.provider(route), "environment per-dataset override"
        if self.default_provider is not None and self.default_provider in dataset.providers:
            return self.default_provider, dataset.providers[self.default_provider], "environment default provider"
        return dataset.default_provider, dataset.provider(), "dataset default provider"

    def resolve(self, dataset: Dataset, provider: str | None = None) -> tuple[str | None, Provider]:
        """The provider that answers `dataset`: `provider`, else its route here, else the environment's default where
        the dataset has it, else its own default."""
        name, spec, _ = self.resolve_with_reason(dataset, provider)
        return name, spec

    def shadow_route(self, dataset: Dataset) -> ShadowRoute | None:
        if dataset.pinned or not dataset.providers:
            return None
        route = self.providers.get(dataset.name)
        return route if isinstance(route, ShadowRoute) else None

    def load_arrow(self, dataset: Dataset, /, *, fresh: bool = False, **binds: LoadBind) -> pa.Table:
        """One dataset as a canonical Arrow table (`arrow_schema(dataset.row)`), held to all its rules, from the first
        of `self.layers` that has it, else the cache, else its provider (reconciling a shadow where one is routed)."""
        active = self._with_deadline()
        plain = _plain_binds(dataset, binds)
        if (layer := next((entry for entry in active.layers if entry.answers(dataset)), None)) is not None:
            raw_portfolios = plain.get(PORTFOLIOS)
            portfolio_ids = [str(item) for item in raw_portfolios] if isinstance(raw_portfolios, tuple) else None
            table, _ = _read_layer_table(layer, dataset, active, plain, portfolio_ids)
            table = select_portfolios(table, dataset, raw_portfolios) if dataset.per is not None else table
            if active.reads is not None:
                called = active.reads.get(dataset.name)
                source = called.source if called is not None and called.source is not None and called.source.startswith("file:") else None
                active.reads.set(dataset.name, DatasetRead(source=source, provider=None, layer=layer.name, rows=table.num_rows))
            return table
        table, _ = active._cached_table(dataset, plain, lambda: active._load_resolved_table(dataset, plain, provider=None, record=True), fresh=fresh)  # noqa: SLF001 -- same class
        if (route := active.shadow_route(dataset)) is not None:
            report = active._reconcile(dataset, frame(table), plain, route)  # noqa: SLF001 -- same class
            if active.on_shadow is not None:
                active.on_shadow(report)
        return table

    def load(self, dataset: Dataset, /, *, fresh: bool = False, **binds: LoadBind) -> pd.DataFrame:
        """One dataset, held to all its rules, from the first of `self.layers` that has it, else the cache, else its
        provider (reconciling a shadow where one is routed). Lists may be given where tuples are meant."""
        return frame(self.load_arrow(dataset, fresh=fresh, **binds))

    def caches(self, dataset: Dataset, *, fresh: bool = False) -> bool:
        return self.cache is not None and dataset.cacheable and not fresh

    def _cached_table(self, dataset: Dataset, binds: Mapping[str, Bind], load: Callable[[], TablePart], *, fresh: bool = False) -> TablePart:
        """Arrow-native `cached`: avoids pandas projection unless populating/reading the `Cache` protocol."""
        if self.cache is None or not self.caches(dataset, fresh=fresh):
            return load()
        provider, spec = self.resolve(dataset)
        key = dataset.cache_key(provider, binds, environment=self.environment, query_hash=_query_hash(spec))
        if (rows := self.cache.get(key, dataset)) is not None:
            log.info("answered from cache", extra={"dataset": dataset.name, "cache": self.cache.name, "provider": provider, "rows": len(rows)})
            if self.reads is not None:
                self.reads.add(dataset.name, DatasetRead(provider=provider, layer=f"cache:{self.cache.name}", rows=len(rows)))
            return table_from_conformed(rows, dataset.row, name=dataset.name), _no_drops()
        part = load()
        self.cache.put(key, dataset, frame(part[0]))
        return part

    def cached(self, dataset: Dataset, binds: Mapping[str, Bind], load: Callable[[], Part], *, fresh: bool = False) -> Part:
        """`load()` through the cache where `caches` says: a hit skips the source; a miss keeps the frame once `load`
        returns, after validation and `check` passed."""
        if self.cache is None or not self.caches(dataset, fresh=fresh):
            return load()
        provider, spec = self.resolve(dataset)
        key = dataset.cache_key(provider, binds, environment=self.environment, query_hash=_query_hash(spec))
        if (rows := self.cache.get(key, dataset)) is not None:
            log.info("answered from cache", extra={"dataset": dataset.name, "cache": self.cache.name, "provider": provider, "rows": len(rows)})
            if self.reads is not None:
                self.reads.add(dataset.name, DatasetRead(provider=provider, layer=f"cache:{self.cache.name}", rows=len(rows)))
            return rows, _no_drops()
        part = load()
        self.cache.put(key, dataset, part[0])
        return part

    def compare(self, dataset: Dataset, route: ShadowRoute, **binds: LoadBind) -> ShadowReport:
        """Two providers of `dataset`, loaded with the same binds, compared by key."""
        active = self._with_deadline()
        plain = _plain_binds(dataset, binds)
        primary, _ = active._load_resolved_table(dataset, plain, provider=route.primary, record=False)  # noqa: SLF001 -- same class
        shadow, _ = active._load_resolved_table(dataset, plain, provider=route.shadow, record=False)  # noqa: SLF001 -- same class
        return reconcile(frame(primary), frame(shadow), dataset=dataset.name, route=route, key=dataset.key, as_of_date=_as_of(plain))

    def fetch_table(self, dataset: Dataset, binds: Mapping[str, Bind], *, provider: str | None = None, record: bool = True) -> TablePart:
        """One call of a dataset as a validated Arrow table. Rules across the calls of one load are `Dataset.finish_table`'s."""
        name, spec = self.resolve(dataset, provider)
        try:
            with timed(log, "loaded", dataset=dataset.name, provider=name, binds=brief(binds)) as logged:
                (table, dropped), read = self._fetch_table(dataset, name, spec, binds, logged)
                logged["rows"], logged["dropped"], logged["retries"] = table.num_rows, len(dropped), read.retries
        except Exception as error:
            tag = f" [provider={name}]" if name is not None else ""
            error.add_note(f"while loading dataset {dataset.name!r}{tag} ({_label(spec)}) from {spec.source} with {to_json(brief(binds))}")
            raise
        if record and self.reads is not None:
            self.reads.add(dataset.name, read)
        return table, dropped

    def fetch(self, dataset: Dataset, binds: Mapping[str, Bind], *, provider: str | None = None, record: bool = True) -> Part:
        """One call of a dataset, its rows validated. Rules across the calls of one load are `Dataset.finish`'s."""
        table, dropped = self.fetch_table(dataset, binds, provider=provider, record=record)
        return frame(table), dropped

    def batch_size(self, dataset: Dataset, *, provider: str | None = None) -> int | None:
        """How many values one call sends: its provider's, its own, or its source's; None (all at once) for a source
        that returns its whole table."""
        _, spec = self.resolve(dataset, provider)
        if self.whole(spec.source):
            return None
        return spec.batch_size or dataset.batch_size or self.policies.get(spec.source, Policy()).batch_size

    def batches[T](self, dataset: Dataset, values: tuple[T, ...], *, provider: str | None = None) -> list[tuple[T, ...]]:
        if not values:
            return []
        size = self.batch_size(dataset, provider=provider)
        return [values] if size is None else list(batched(values, size, strict=False))

    def whole(self, source: str) -> bool:
        return source == "file" or self.policies.get(source, Policy()).whole

    @contextmanager
    def _slot(self, source: str) -> Generator[None]:
        limit = self.limits.get(source)
        if limit is not None:
            # A sibling can cancel the group while we wait for another task's slot.
            while not limit.acquire(timeout=min(self._left() or 0.1, 0.1)):
                _skip_if_stopped()
        try:
            _skip_if_stopped()
            self._left()
            yield
        finally:
            if limit is not None:
                limit.release()

    @contextmanager
    def read_only(self, source: str) -> Generator[Loader]:
        """Hold a slot for a real transaction. A no-op context still needs one slot per fetch."""
        if source in self.scoped:
            yield self
            return
        with self._with_deadline()._transaction(source) as scoped:  # noqa: SLF001 -- same class
            yield scoped

    @contextmanager
    def _transaction(self, source: str) -> Generator[Loader]:
        policy = self.policies.get(source, Policy())
        start = time.perf_counter()
        with ExitStack() as stack:
            slots = stack.enter_context(ExitStack())
            for attempt in range(policy.retries + 1):
                try:
                    slots.enter_context(self._slot(source))
                    original = self._source(source, "a read-only transaction")
                    transaction = stack.enter_context(original.read_only())
                    break
                except Transient as error:
                    slots.close()
                    if attempt >= policy.retries:
                        msg = f"{source} failed {attempt + 1} times opening a read-only transaction: {error}"
                        raise Unavailable(msg) from error
                    self._pause(max(self.wait(attempt), error.retry_after_s or 0.0))
            else:
                msg = "retries must be non-negative"
                raise ValueError(msg)
            self._left()
            log.info("began read-only transaction", extra={"source": source, "wait_ms": ms_since(start)})
            limits = self.limits
            if transaction is original:
                slots.close()
            else:
                limits = {name: limit for name, limit in self.limits.items() if name != source}
            yield replace(self, scoped={**self.scoped, source: transaction}, limits=limits)

    def _load_resolved_table(self, dataset: Dataset, binds: Mapping[str, Bind], *, provider: str | None, record: bool) -> TablePart:
        """Every batch of `dataset` for `binds` as Arrow, then `Dataset.finish_table`."""
        if dataset.per is not None and binds.get(PORTFOLIOS) == ():
            return empty_table(dataset.row), _no_drops()
        listed = binds.get(dataset.batch_on) if dataset.batch_on is not None else None
        if not isinstance(listed, tuple):
            return dataset.finish_table([self.fetch_table(dataset, binds, provider=provider, record=record)], _as_of(binds))
        if not listed:
            log.info("%s needs no rows: its %s is empty", dataset.name, dataset.batch_on)
            return empty_table(dataset.row), _no_drops()
        chunks = self.batches(dataset, listed, provider=provider)
        if len(chunks) == 1:
            return dataset.finish_table([self.fetch_table(dataset, {**binds, str(dataset.batch_on): cast("Bind", chunks[0])}, provider=provider, record=record)], _as_of(binds))
        with TaskGroup(end=self.end, deadline_s=self.deadline_s, max_workers=min(len(chunks), _MAX_BATCH_WORKERS)) as group:
            calls = [group.submit(self.fetch_table, dataset, {**binds, str(dataset.batch_on): cast("Bind", chunk)}, provider=provider, record=record) for chunk in chunks]
        return dataset.finish_table([call.result() for call in calls], _as_of(binds))

    def _reconcile(self, dataset: Dataset, primary: pd.DataFrame, binds: Mapping[str, Bind], route: ShadowRoute) -> ShadowReport:
        """The shadow, loaded and compared with `primary`. Its failure is logged and reported, never raised, and
        isolated from the outer `TaskGroup` stop signal so a shadow failure never cancels sibling primary loads."""
        as_of_date = _as_of(binds)
        token = _stop.set(None)
        try:
            shadow, _ = self._load_resolved_table(dataset, binds, provider=route.shadow, record=False)
            report = reconcile(primary, frame(shadow), dataset=dataset.name, route=route, key=dataset.key, as_of_date=as_of_date)
        except Exception as error:  # noqa: BLE001 -- a shadow's failure is isolated from the primary load, and reported
            log.warning("shadow provider %s failed for %s: %s", route.shadow, dataset.name, error, extra={"dataset": dataset.name, "primary": route.primary, "shadow": route.shadow})
            return failed(primary, dataset=dataset.name, route=route, error=error, as_of_date=as_of_date)
        finally:
            _stop.reset(token)
        if report.ok:
            log.info("shadow matched", extra={"dataset": dataset.name, "primary": route.primary, "shadow": route.shadow, "rows": report.primary_rows})
        else:
            log.warning(
                "shadow found %d differences for %s (%s vs %s)",
                len(report.diffs),
                dataset.name,
                route.primary,
                route.shadow,
                extra={"only_in_primary": report.only_in_primary, "only_in_shadow": report.only_in_shadow, "value_diffs": report.value_diffs},
            )
        return report

    def _source(self, name: str, reader: str) -> Source:
        if (found := self.scoped.get(name)) is not None:
            return found
        if name not in self.sources:
            raise LookupError(self.missing(name, reader))
        return self.sources[name]

    def _fetch_table(self, dataset: Dataset, provider: str | None, spec: Provider, binds: Mapping[str, Bind], logged: dict[str, object]) -> tuple[TablePart, DatasetRead]:
        """The validated Arrow table and how it was read, once a slot was free, retrying a `Transient` failure as the
        source's policy says."""
        policy = self.policies.get(spec.source, Policy())
        own_timeout = spec.timeout or dataset.timeout or policy.timeout_s
        max_rows = spec.max_rows if spec.max_rows is not None else dataset.max_rows
        keep = _kept_input_columns(dataset, spec)
        attempt = 0
        fetched_at: datetime | None = None
        while True:
            start = time.perf_counter()
            with self._slot(spec.source):
                logged["wait_ms"] = ms_since(start)
                _skip_if_stopped()
                if fetched_at is None:
                    fetched_at = self.clock()
                source = self._source(spec.source, f"dataset {dataset.name}")
                timeout = min((limit for limit in (own_timeout, self._left()) if limit is not None), default=None)  # after the slot: waiting for it counts
                if (timeout is not None or max_rows is not None) and isinstance(source, Limited):
                    source = source.limited(timeout_s=timeout, max_rows=max_rows)
                try:
                    table = _as_arrow(_call(source, spec.query, binds, spec.source), what=_label(spec), dataset=dataset, keep=keep)
                    break
                except Transient as error:
                    if attempt >= policy.retries:
                        msg = f"{spec.source} failed {attempt + 1} times, its retries spent, loading {dataset.name}: {error}"
                        raise Unavailable(msg) from error
                    pause, reason = max(self.wait(attempt), error.retry_after_s or 0.0), str(error)
            self._pause(pause)  # raises once the run has stopped or the deadline would pass, so a retry is logged only when it happens
            attempt += 1
            log.warning("%s failed transiently; retrying", spec.source, extra={"dataset": dataset.name, "provider": provider, "attempt": attempt, "wait_s": pause, "error": reason})
        if max_rows is not None and table.num_rows > max_rows:
            raise TooManyRowsError(_label(spec), max_rows)
        table = spec.prepare(_flattened(table), name=dataset.name)
        defer_cut = False
        batch = binds.get(PORTFOLIOS)
        if self.whole(spec.source) and dataset.per is not None and isinstance(batch, tuple) and dataset.per in table.column_names:
            table, defer_cut = _filter_whole_per(table, dataset, batch)
        if policy.sparse:
            table = _with_absent_nulls(table, dataset)
        read = DatasetRead(source=f"file:{spec.query}" if spec.source == "file" else spec.source, provider=provider, fetched_at=fetched_at, retries=attempt)
        with timed(log, "validated", dataset=dataset.name):
            validated, dropped = dataset.validate_table(table)
        if defer_cut or not self.whole(spec.source):
            validated = select_portfolios(validated, dataset, batch)
        return (validated, dropped), read

    def _left(self) -> float | None:
        """Seconds until the load's deadline; None without one."""
        if self.end is None:
            return None
        if (left := self.end - time.monotonic()) <= 0:
            msg = f"the load passed its deadline{_format_deadline(self.deadline_s)}"
            raise Unavailable(msg)
        return left

    def _pause(self, seconds: float) -> None:
        """Wait before a retry, unless the load's deadline would pass first, or another load has failed."""
        if self.end is not None and time.monotonic() + seconds > self.end:
            msg = f"the load would pass its deadline{_format_deadline(self.deadline_s)} before its next retry"
            raise Unavailable(msg)
        if (stop := _stop.get()) is not None:
            if stop.wait(seconds):
                raise Skipped
        elif seconds:
            self.sleep(seconds)


def _call(source: Source, query: Query, binds: Mapping[str, Bind], name: str) -> pa.Table | Columns | pd.DataFrame | list[dict[str, object]]:
    """Ask `source` for `query`; a fetch function is called with the source, opened, instead."""
    if isinstance(query, Path):
        return source.fetch(str(query), binds)
    if isinstance(query, str | Http):
        return source.fetch(query, binds)
    if not isinstance(source, HttpClient):
        msg = f"a fetch function reads through an HTTP client, and source {name} is a {type(source).__name__}"
        raise TypeError(msg)
    return query(_Context(binds=MappingProxyType(dict(binds)), http=source))


def _kept_input_columns(dataset: Dataset, spec: Provider) -> frozenset[str] | None:
    """When extra columns are ignored and no transform reads raw inputs, only convert columns that map to row fields."""
    if dataset.extra_columns != "ignore" or spec.transform is not None:
        return None
    fields = set(dataset.row.model_fields)
    needed = set(fields)
    for src, dst in spec.rename.items():
        if dst in fields:
            needed.add(src)
            needed.add(src.split(".", 1)[0])
    return frozenset(needed)


def _as_arrow(result: pa.Table | Columns | pd.DataFrame | list[dict[str, object]], *, what: str, dataset: Dataset, keep: frozenset[str] | None) -> pa.Table:
    if isinstance(result, pa.Table):
        return result
    if isinstance(result, list):
        return records_table(result, what=what)
    if isinstance(result, pd.DataFrame):
        return _dataframe_to_arrow(result, what=what, dataset=dataset, keep=keep)
    return _columns_to_arrow(result, what=what, dataset=dataset, keep=keep)


def _dataframe_to_arrow(data: pd.DataFrame, *, what: str, dataset: Dataset, keep: frozenset[str] | None) -> pa.Table:
    if not len(data.columns) and not len(data):
        return pa.table({})
    selected = [(column, str(column)) for column in data.columns if keep is None or str(column) in keep]
    names = [label for _, label in selected]
    if repeated := sorted({column for column in names if names.count(column) > 1}):
        msg = f"{what}: columns repeated: {', '.join(repeated)}"
        raise SchemaError(msg, reasons=(msg,))
    if not selected and len(data.columns):
        missing = [col.name for col in columns(dataset.row)]
        msg = f"{dataset.name} does not match {dataset.row.__name__}: missing columns {', '.join(missing)}"
        raise SchemaError(msg, reasons=tuple(f"{name}: missing, and {dataset.row.__name__} has no default for it" for name in missing))
    arrays: dict[str, pa.Array] = {}
    problems: list[str] = []
    for column, label in selected:
        try:
            arrays[label] = pa.array(data[column], from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            problems.append(f"{label}: {_first_line(error)}")
    if problems:
        msg = f"{what} cannot convert to Arrow:\n" + "\n".join(f"  - {problem}" for problem in problems)
        raise SchemaError(msg, reasons=tuple(problems))
    return pa.table(arrays)


def _columns_to_arrow(data: Columns, *, what: str, dataset: Dataset, keep: frozenset[str] | None) -> pa.Table:
    if not data:
        return pa.table({})
    lengths = {name: len(values) for name, values in data.items()}
    if len(set(lengths.values())) > 1:
        msg = f"{what}: columns have mismatched lengths: {lengths}"
        raise InvalidData(msg)
    selected = [(name, values) for name, values in data.items() if keep is None or name in keep]
    if not selected:
        missing = [col.name for col in columns(dataset.row)]
        msg = f"{dataset.name} does not match {dataset.row.__name__}: missing columns {', '.join(missing)}"
        raise SchemaError(msg, reasons=tuple(f"{name}: missing, and {dataset.row.__name__} has no default for it" for name in missing))
    arrays: dict[str, pa.Array] = {}
    problems: list[str] = []
    for name, values in selected:
        try:
            arrays[name] = pa.array(values)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            problems.append(f"{name}: {_first_line(error)}")
    if problems:
        msg = f"{what} cannot convert to Arrow:\n" + "\n".join(f"  - {problem}" for problem in problems)
        raise SchemaError(msg, reasons=tuple(problems))
    return pa.table(arrays)


def _first_line(error: BaseException) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


def _flattened(table: pa.Table) -> pa.Table:
    """Struct columns as their fields, named by dot-path, as `quote.close`, at every depth."""
    while any(pa.types.is_struct(item.type) for item in table.schema):
        table = table.flatten()
    return table


def _with_absent_nulls(table: pa.Table, dataset: Dataset) -> pa.Table:
    """A sparse source's reply with a null column for each nullable column its records omit, with a default or not. A
    reply with no columns is no rows, left so, for the dataset's `empty` rule to judge."""
    if not table.num_columns:
        return table
    for column in columns(dataset.row):
        if column.nullable and column.name not in table.column_names:
            table = table.append_column(column.name, pa.nulls(table.num_rows))
    return table


def _label(spec: Provider) -> str:
    query = spec.query
    return str(query) if isinstance(query, str | Path | Http) else f"fetch {getattr(query, '__qualname__', repr(query))}"


def _no_drops() -> pd.DataFrame:
    return pd.DataFrame({"reason": pd.Series([], dtype="str")})


def _filter_whole_per(table: pa.Table, dataset: Dataset, batch: tuple[object, ...]) -> tuple[pa.Table, bool]:
    """Filter a whole-source table on `dataset.per` using coerced portfolio ids. If the raw column has values that do
    not cast yet (e.g. malformed rows to be reported/dropped by `validate_table`), defer filtering until after validation."""
    if dataset.per is None:
        return table, False
    if not batch:
        return table.slice(0, 0), False
    wanted = convert_column(dataset.row, dataset.per, pa.array(list(batch)), name=dataset.name)
    is_dict = pa.types.is_dictionary(wanted.type)
    target_type = pa.string() if is_dict else wanted.type
    wanted_cmp: pa.Array = cast("pa.Array", _arrow.cast_to(wanted, pa.string())) if is_dict else wanted
    col = table.column(dataset.per)
    try:
        plain_col = _arrow.cast_to(col, col.type.value_type) if pa.types.is_dictionary(col.type) else col
        typed_col = _arrow.cast_to(plain_col, target_type)
    except pa.ArrowInvalid, pa.ArrowNotImplementedError:
        return table, True
    mask = _arrow.fill_null(_arrow.is_in(typed_col, wanted_cmp), value=False)
    return table.filter(mask), False


def _read_layer_table(layer: Layer, dataset: Dataset, loader: Loader, binds: Mapping[str, Bind], portfolios: Sequence[str] | None) -> TablePart:
    """Read `dataset` from `layer` Arrow-natively when supported, keeping `FolderLayer` whole-file validation before slicing."""
    layer_binds = {key: value for key, value in binds.items() if key != PORTFOLIOS}
    as_of = _as_of(binds)
    if isinstance(layer, _TableLayer):
        return layer.read_table(dataset, lambda filed: filed.finish_table([loader.fetch_table(filed, layer_binds)], as_of), portfolios=portfolios, as_of_date=as_of)
    rows, dropped = layer.read(dataset, lambda filed: filed.finish([loader.fetch(filed, layer_binds)], as_of), portfolios=portfolios)
    return table_from_conformed(rows, dataset.row, name=dataset.name), dropped


def _plain_binds(dataset: Dataset, binds: Mapping[str, LoadBind]) -> dict[str, Bind]:
    """Binds given to `Loader.load`: each need checked against its type, and lists as tuples."""
    plain: dict[str, Bind] = {}
    for need, annotation in dataset.needs.items():
        if need not in binds:
            msg = f"dataset {dataset.name}: missing its need {need!r} ({annotation!r})"
            raise TypeError(msg)
        plain[need] = cast("Bind", checked(need, annotation, binds[need], dataset=dataset.name))
    for name, value in binds.items():
        if name not in plain:
            plain[name] = cast("Bind", tuple(value)) if isinstance(value, list) else value
    return plain


def _as_of(binds: Mapping[str, object]) -> date | None:
    found = binds.get("as_of_date")
    if isinstance(found, datetime):
        return found.date()
    if isinstance(found, date):
        return found
    return date.fromisoformat(found) if isinstance(found, str) else None


def _skip_if_stopped() -> None:
    if (stop := _stop.get()) and stop.is_set():
        raise Skipped


@dataclass(frozen=True)
class Loaded:
    """Every dataset of one run's load. Holds frames, canonical Arrow tables, and records, never a `Dataset`, so it pickles."""

    frames: dict[str, pd.DataFrame]
    reads: dict[str, DatasetRead]
    portfolios: list[str]
    dropped: dict[str, pd.DataFrame]
    """The rows each dataset dropped, as text with their reasons, for a dataset that dropped any."""
    patches: list[Patched] = field(default_factory=list)
    shadow: dict[str, ShadowReport] = field(default_factory=dict)
    tables: dict[str, pa.Table] = field(default_factory=dict)
    """Canonical Arrow tables (`arrow_schema(dataset.row)`) for every loaded dataset."""


def _validate_datasets(datasets: Mapping[str, Dataset]) -> dict[str, Dataset]:
    by_name: dict[str, Dataset] = {}
    for key, dataset in datasets.items():
        if not dataset.name:
            msg = f"dataset under key {key!r} has an empty name"
            raise ValueError(msg)
        if key != dataset.name:
            msg = f"dataset mapping key {key!r} does not match dataset.name {dataset.name!r}"
            raise ValueError(msg)
        if dataset.name in by_name:
            msg = f"duplicate dataset name {dataset.name!r}"
            raise ValueError(msg)
        by_name[dataset.name] = dataset
    return by_name


def load_all(
    loader: Loader,
    datasets: Mapping[str, Dataset],
    scope: Mapping[str, Bind],
    *,
    portfolios: Sequence[str] | None = None,
    loaded: Mapping[str, Part] = MappingProxyType({}),
    layers: Sequence[Layer] = (),
    patches: Patches | None = None,
    fresh: bool = False,
) -> Loaded:
    """Every dataset, by name, each starting as soon as the datasets its needs read have landed, independent ones at
    once, within each source's limit, and the whole within the loader's `deadline_s`. `scope` is the run's binds;
    `portfolios`, the ids datasets with `per` are read in batches of (`None` leaves reads unfiltered, `()` asks
    for zero portfolios); `loaded`, datasets already landed, which are not read again. A dataset a layer has is read
    from the first that has it, whole; `patches` apply to each dataset as it lands.

    Datasets with `per` and no needs, from one source with one batch size, share one read-only transaction per batch,
    so a portfolio's rows of each are from one moment. Every other dataset is its own calls, its `batch_on` list sent
    in batches. A framework that needs one moment across all of a database's datasets enters `loader.read_only(source)`
    for it and passes the scoped loader."""
    by_name = _validate_datasets(datasets)
    _check_scope(by_name, scope)
    order = _load_order(by_name)
    if patches is not None:
        patches.check(list(by_name))
    layered = answering([*layers, *loader.layers], {name: dataset for name, dataset in by_name.items() if name not in loaded})
    end = loader._with_deadline().end  # noqa: SLF001 -- loader implementation
    loader = replace(loader, reads=Reads(), end=end)
    portfolio_filter: tuple[str, ...] | None = tuple(dict.fromkeys(portfolios)) if portfolios is not None else None
    ids: tuple[str, ...] = portfolio_filter if portfolio_filter is not None else ()
    land = _Landing(loader, patches, layered, dict(scope), portfolio_filter, fresh=fresh)
    shared = [
        d for d in by_name.values() if d.name not in loaded and portfolio_filter is not None and d.per is not None and not d.needs and d.name not in layered and not loader.caches(d, fresh=fresh)
    ]
    groups: dict[tuple[str, int | None], list[Dataset]] = {}
    for dataset in shared:
        groups.setdefault((loader.resolve(dataset)[1].source, loader.batch_size(dataset)), []).append(dataset)
    batch_specs = [(members, batch) for members in groups.values() for batch in loader.batches(members[0], ids)]
    pool_size = max(1, len(by_name) + min(len(batch_specs), _MAX_BATCH_WORKERS))
    with timed(log, "loaded data", scope=brief(scope), portfolios=len(ids)), TaskGroup(end=end, deadline_s=loader.deadline_s, max_workers=pool_size) as group:
        futures: dict[str, Future[_LandedPart]] = {}
        for name, (original, dropped_rows) in loaded.items():
            rows = original
            if name in by_name:
                dataset = by_name[name]
                table = table_from_conformed(rows, dataset.row, name=name)
                if dataset.per is not None and portfolio_filter is not None:
                    table = select_portfolios(table, dataset, portfolio_filter)
                    rows = frame(table)
            else:
                table = pa.Table.from_pandas(rows, preserve_index=False)
            futures[name] = _done((table, rows, dropped_rows))
        batches = [(members, group.submit(_load_batch, loader, members, {**scope, PORTFOLIOS: batch})) for members, batch in batch_specs]
        for dataset in shared:
            futures[dataset.name] = group.submit(land.assembled, dataset, [future for members, future in batches if dataset in members])
        for name in order:
            if name not in futures:
                dataset = by_name[name]
                needed = {} if name in layered else {dependency: futures[dependency] for dependency in dataset.depends_on()}
                futures[name] = group.submit(land.needing, dataset, needed)
    finished = {name: future.result() for name, future in futures.items()}
    dropped = {name: rows for name, (_, _, rows) in finished.items() if len(rows)}
    for name, rows in dropped.items():
        log.warning("%s dropped %d rows that fail validation", name, len(rows), extra={"examples": rows["reason"].head(5).tolist()})
    return Loaded(
        frames={name: rows for name, (_, rows, _) in finished.items()},
        reads=dict(sorted(land.records.items())),
        portfolios=list(ids),
        dropped=dropped,
        patches=list(patches.applied) if patches else [],
        shadow=dict(sorted(land.shadow.items())),
        tables={name: table for name, (table, _, _) in finished.items()},
    )


def _check_scope(datasets: Mapping[str, Dataset], scope: Mapping[str, Bind]) -> None:
    for dataset in datasets.values():
        if clash := sorted(set(dataset.needs) & set(scope)):
            msg = f"dataset {dataset.name}: its needs {clash} are binds the run's scope gives: name them otherwise"
            raise TypeError(msg)
        if missing := sorted(set(dataset.needs) - set(dataset.fills)):
            msg = f"dataset {dataset.name}: its needs {missing} are not filled: give them with .given(...)"
            raise TypeError(msg)


def _load_order(datasets: Mapping[str, Dataset]) -> list[str]:
    """The datasets in an order where each comes after those its fills read. A fill naming no dataset of the run, or a
    cycle, raises `TypeError`."""
    order: list[str] = []
    state: dict[str, str] = {}

    def visit(name: str, path: tuple[str, ...]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            msg = f"datasets depend on each other in a cycle: {' -> '.join((*path, name))}"
            raise TypeError(msg)
        state[name] = "visiting"
        for dependency in datasets[name].depends_on():
            if dependency not in datasets:
                msg = f"dataset {name} reads {dependency}, which the run does not load"
                raise TypeError(msg)
            visit(dependency, (*path, name))
        state[name] = "done"
        order.append(name)

    for name in datasets:
        visit(name, ())
    return order


@dataclass
class _Landing:
    """Each dataset as it lands: read from its layer or its source, patched, reconciled where shadowed, and recorded."""

    loader: Loader
    patches: Patches | None
    layered: Mapping[str, Layer]
    scope: dict[str, Bind]
    portfolios: tuple[str, ...] | None
    fresh: bool = False
    records: dict[str, DatasetRead] = field(default_factory=dict)
    shadow: dict[str, ShadowReport] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def assembled(self, dataset: Dataset, batches: Sequence[Future[dict[str, TablePart]]]) -> _LandedPart:
        start = time.perf_counter()
        part = dataset.finish_table([batch.result()[dataset.name] for batch in batches], _as_of(self.scope))
        ids = self.portfolios if self.portfolios is not None else ()
        return self._landed(dataset, part, start, shadow_binds={**self.scope, PORTFOLIOS: ids})

    def needing(self, dataset: Dataset, needed: Mapping[str, Future[_LandedPart]]) -> _LandedPart:
        frames = {name: future.result()[1] for name, future in needed.items()}
        start = time.perf_counter()
        if dataset.name in self.layered:
            table, dropped = _read_layer_table(self.layered[dataset.name], dataset, self.loader, self.scope, self.portfolios)
            return self._landed(dataset, (select_portfolios(table, dataset, self.portfolios), dropped), start)
        binds: dict[str, Bind] = dict(self.scope)
        for need, fill in dataset.fills.items():
            try:
                binds[need] = cast("Bind", checked(need, dataset.needs[need], fill.value(frames, self.scope), dataset=dataset.name))
            except Exception as error:
                error.add_note(f"while filling need {need} of dataset {dataset.name} from {fill!r}")
                raise
        if dataset.per is not None and self.portfolios is not None:
            binds[PORTFOLIOS] = self.portfolios
        part = self.loader._cached_table(dataset, binds, lambda: self.loader._load_resolved_table(dataset, binds, provider=None, record=True), fresh=self.fresh)  # noqa: SLF001 -- the module's own helper
        return self._landed(dataset, part, start, shadow_binds=binds)

    def _shadowed(self, dataset: Dataset, primary: pd.DataFrame, binds: Mapping[str, Bind]) -> ShadowReport | None:
        if (route := self.loader.shadow_route(dataset)) is None:
            return None
        report = self.loader._reconcile(dataset, primary, binds, route)  # noqa: SLF001 -- the module's own helper
        if self.loader.on_shadow is not None:
            self.loader.on_shadow(report)
        return report

    def _landed(self, dataset: Dataset, part: TablePart, start: float, *, shadow_binds: Mapping[str, Bind] | None = None) -> _LandedPart:
        table, dropped = part
        as_of = _as_of(self.scope)
        shadow: ShadowReport | None = None
        if shadow_binds is not None and self.loader.shadow_route(dataset) is not None:
            shadow = self._shadowed(dataset, frame(table), shadow_binds)
        if self.patches is not None:
            table = self.patches.apply_table(dataset, table, as_of_date=as_of, portfolios=self.portfolios)
        rows = frame(table)
        layer = self.layered.get(dataset.name)
        called = self.loader.reads.get(dataset.name) if self.loader.reads else None
        diffs = len(shadow.diffs) if shadow is not None and shadow.error is None else None
        error = shadow.error if shadow is not None else None
        record = (called or DatasetRead()).model_copy(
            update={"rows": table.num_rows, "dropped": len(dropped), "seconds": round(time.perf_counter() - start, 3), "shadow_diffs": diffs, "shadow_error": error}
        )
        if layer is not None:
            record = record.model_copy(update={"layer": layer.name, "provider": None, "source": record.source if record.source is not None and record.source.startswith("file:") else None})
        with self._lock:
            self.records[dataset.name] = record
            if shadow is not None:
                self.shadow[dataset.name] = shadow
        return table, rows, dropped


def _query_hash(spec: Provider) -> str:
    """Stable hash of a provider's source, query, rename and transform so edited queries or providers invalidate caches."""
    query = spec.query
    if isinstance(query, Path):
        query_part: object = query.read_text(encoding="utf-8") if query.suffix.lower() == ".sql" and query.is_file() else str(query)
    elif isinstance(query, str):
        path = Path(query)
        query_part = path.read_text(encoding="utf-8") if query.lower().endswith(".sql") and path.is_file() else query
    elif isinstance(query, Http):
        paginate: object
        if isinstance(query.paginate, NextLink):
            paginate = {"kind": "next_link", "path": query.paginate.path}
        elif isinstance(query.paginate, Cursor):
            paginate = {"kind": "cursor", "param": query.paginate.param, "path": query.paginate.path}
        else:
            paginate = None
        query_part = {
            "path": query.path,
            "method": query.method,
            "params": sorted(query.params.items()),
            "body": query.body,
            "records_path": query.records_path,
            "paginate": paginate,
            "max_pages": query.max_pages,
            "on_404": query.on_404,
        }
    else:
        query_part = f"{getattr(query, '__module__', '')}.{getattr(query, '__qualname__', type(query).__name__)}"
    transform_part = f"{getattr(spec.transform, '__module__', '')}.{getattr(spec.transform, '__qualname__', type(spec.transform).__name__)}" if spec.transform is not None else None
    payload = {"source": spec.source, "query": query_part, "rename": sorted(spec.rename.items()), "transform": transform_part}
    return hashlib.sha256(to_json(payload).encode("utf-8")).hexdigest()[:16]


def _done(part: _LandedPart) -> Future[_LandedPart]:
    future: Future[_LandedPart] = Future()
    future.set_result(part)
    return future


def _load_batch(loader: Loader, datasets: Sequence[Dataset], binds: Mapping[str, Bind]) -> dict[str, TablePart]:
    """One batch of portfolios of datasets from one source, in one read-only transaction."""
    with loader.read_only(loader.resolve(datasets[0])[1].source) as scoped:
        return {dataset.name: scoped.fetch_table(dataset, binds) for dataset in datasets}
