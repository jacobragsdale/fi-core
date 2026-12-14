"""What a source is: the protocol every backend meets, and its vocabulary. Pure: the drivers that implement it live in
`fi_core.drivers` and `fi_core.files`.

A source answers `fetch(query, binds)` with an Arrow table (or, from an older custom adapter, raw columns), and
`fi_core.data` validates it, so every source is held to the same rows. A query a source does not read (a `FileQuery`
to a SQL source) raises `TypeError`. `read_only()` scopes several fetches to one
read-only transaction, so reads that depend on each other see one moment of the source. A source classifies its own
failures: one worth retrying raises `Transient`, and only the loader retries, so its deadline holds; a source never
retries a read itself."""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import date, datetime
from typing import TYPE_CHECKING, Annotated, Protocol, override

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field

from fi_core.errors import Unavailable

if TYPE_CHECKING:
    from fi_core.data.dataset import FileQuery

__all__ = ["Bind", "Columns", "Source", "SourceConfig", "TooManyRowsError", "Transient"]

type Bind = str | int | float | date | datetime | tuple[str, ...] | tuple[int, ...] | tuple[float, ...] | tuple[date, ...] | tuple[datetime, ...]
"""A value a query takes: a scope bind such as `as_of_date`, a need, or a batch of ids."""
type Columns = dict[str, list[object]]
"""Raw columns, as an older custom adapter returns them; the loader converts them to Arrow once."""


class Source(Protocol):
    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table | Columns: ...

    def read_only(self) -> AbstractContextManager[Source]:
        """A source whose fetches share one read-only transaction until the block ends. Its fetches may come from several
        threads: it takes them one at a time."""
        ...


class Transient(Unavailable):
    """A failure worth retrying, such as a connection that failed, a call that timed out, or an HTTP 429 or 503. A
    source raises it from the error it wraps; the loader retries it, waiting at least `retry_after_s` where the source
    says (as from `Retry-After`), and exits 4 once its retries are spent. Every other error fails the load at once."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return (_transient, (type(self), str(self), self.retry_after_s), vars(self))  # the state keeps notes


def _transient(kind: type[Transient], message: str, retry_after_s: float | None) -> Transient:
    return kind(message, retry_after_s=retry_after_s)


class TooManyRowsError(ValueError):
    """A call returned more rows than its `max_rows`: a filter is missing, or the limit needs raising."""

    def __init__(self, query: str, max_rows: int) -> None:
        super().__init__(query, max_rows)  # in `args`, so it pickles
        self.query = query
        self.max_rows = max_rows

    @override
    def __str__(self) -> str:
        return f"{self.query} returned more than {self.max_rows} rows, the most it may return: is a filter missing, or does the limit need raising?"


class SourceConfig(BaseModel):
    """What every source's definition carries, besides its kind's own fields."""

    # a kind's own fields are extra; `hide_input_in_errors`, since an error would otherwise print a password
    model_config = ConfigDict(extra="allow", frozen=True, validate_default=True, allow_inf_nan=False, use_attribute_docstrings=True, hide_input_in_errors=True)

    kind: str
    """`oracle`, `mssql`, `file`, `parquet-table`, or an adapter class's import path, `package.module:ClassName`."""
    max_concurrent: Annotated[int, Field(ge=1)] = 4
    """Calls this process has open to the source at once; the loader holds the rest."""
    timeout_s: Annotated[float, Field(gt=0)] = 120.0
    """The deadline on every call that crosses the network, a login included."""
    max_rows: Annotated[int, Field(ge=1)] = 1_000_000
    """A call that returns more fails, rather than filling the run's memory."""
    batch_size: Annotated[int, Field(ge=1)] = 1000
    """How many values of a list one call sends, such as portfolio ids."""
    retries: Annotated[int, Field(ge=0)] = 2
    """How often the loader retries a `Transient` failure, waiting 1, 2, 4 seconds and so on, to 30 at most."""
