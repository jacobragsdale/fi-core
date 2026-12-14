"""Oracle through python-oracledb: the `oracle` kind, a `Source` and a `Destination`. A query binds `:name`; a tuple
binds as one JSON array, which the SQL unpacks with `JSON_TABLE`.

**Logins.** Thin mode, the default, needs no client libraries. Thick mode loads Oracle Client, which native network
encryption and older servers need: install Instant Client in the image, set `mode = "thick"`, and `client_lib_dir`
where it is not on the library path. Oracle Client loads once per process, however many threads connect at once. Thin
mode bounds only the TCP connect, so a login runs in a thread that the caller stops waiting for after `timeout_s` (at
most `CONNECT_TIMEOUT_S`), and a login that answers after that is closed, not leaked. Every round trip is bounded by
`timeout_s`. The `write` table names the login that writes (`user`, `password`, and `dsn` where it differs), left as
written, `${VAR}`s and all, until a write begins.

**Reads** arrive as Arrow with lower-case names, `NUMBER(p,s)` as decimals. An unconstrained `NUMBER` arrives as a
float, so a query that needs one exact casts it, as `CAST(x AS NUMBER(18,4))`, and a read of one holding a whole number
beyond 2^53, which a float holds only roughly, fails rather than lose its digits. A bind longer than 4,000 bytes in
UTF-8, as a JSON array of a thousand ids makes, binds as a CLOB, which `JSON_TABLE` reads: a `VARCHAR2` bind longer
than that fails with ORA-01460 where `MAX_STRING_SIZE` is `STANDARD`. `read_only()` runs `SET TRANSACTION READ ONLY`
(under `isolation = "read_only"`), so every query in it sees the database as the transaction began, and rolls back at
its end; a failed rollback is logged and never hides the error that ended the block. Under `read_committed` each query
sees its own moment however it is run, so `read_only()` holds no connection: its fetches each open one, and run at once. A read-only transaction that a
table's TRUNCATE, or other DDL, just preceded fails with ORA-01466: run again, or set `isolation = "read_committed"`.
A failure worth retrying (a connection that failed or dropped, a call timeout, a deadlock) raises `Transient`; the
loader retries it, never this module.

**Writes** bind each chunk of rows to one batched statement, with no staging table: an upsert and an insert of new
rows are a `MERGE` per row, from `dual`, and a delete by values a `DELETE` per row. A string longer than 4,000 bytes
binds as a CLOB. A boolean binds as 0 or 1 where its column is a `NUMBER`. A table's `VARCHAR2(n BYTE)` and `CHAR(n
BYTE)` columns describe their length in bytes; a `TIMESTAMP WITH LOCAL TIME ZONE` describes as its own type, which no
kind of column takes, since its instants follow the session's zone. Writes are never retried."""

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, wait
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, Protocol, TypeGuard

import oracledb
import pyarrow as pa
from pydantic import ConfigDict, SecretStr, field_validator

from fi_core import _arrow
from fi_core._vars import substitute
from fi_core.data.dataset import FileQuery
from fi_core.data.row import Column, Row, columns, conform
from fi_core.data.source import Bind, SourceConfig, TooManyRowsError, Transient
from fi_core.data.table import DestColumn, TableSpec, Within, quoted
from fi_core.drivers import _sql
from fi_core.drivers._sql import binds_named
from fi_core.errors import InvalidData
from fi_core.logs import ms_since

__all__ = ["CONNECT_TIMEOUT_S", "OracleClient", "OracleConfig", "OracleDatabase", "OracleTable", "OracleTransaction", "OracleWriter", "binds_named", "open_database"]

log = logging.getLogger(__name__)
CONNECT_TIMEOUT_S = 30
"""The longest a login waits, however long its round trips may take."""
VARCHAR2_BYTES = 4_000
"""The longest string a statement binds as `VARCHAR2` where `MAX_STRING_SIZE` is `STANDARD`; a longer one binds as a CLOB."""
WHOLE = 2**53
"""The largest whole number a float holds exactly, and every one below it."""
_NO_SCALE = -127
"""The scale the driver describes an unconstrained `NUMBER` with, its precision 0."""
_LOGIN_KEYS = ("dsn", "user", "password")


class OracleConfig(SourceConfig):
    model_config = ConfigDict(extra="forbid")

    dsn: str
    user: str
    password: SecretStr
    mode: Literal["thin", "thick"] = "thin"
    client_lib_dir: str | None = None
    """Thick mode: where Oracle Client is, if not on the library path."""
    isolation: Literal["read_only", "read_committed"] = "read_only"
    """How a read-only transaction reads: as of the moment it began, or each statement as of its own."""
    write: Mapping[str, object] | None = None
    """The login that writes (`user`, `password`, and `dsn` where it differs), as written, `${VAR}`s and all: resolved
    only when a write begins. Without one, the database's own login writes. Other keys, such as a framework's
    `ledger`, are the framework's."""

    @field_validator("dsn", "user")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value.strip()

    @field_validator("password")
    @classmethod
    def _non_empty_password(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            msg = "password must not be empty"
            raise ValueError(msg)
        return value

    def write_login(self, environ: Mapping[str, str] | None = None) -> OracleConfig:
        """The config a write connects with: the `write` table's login, its `${VAR}`s replaced from `environ` (default
        `os.environ`); or this config, where there is no `write` table or it names no login. A login's `user` and
        `password` come together whenever any login key is overridden: a credential is never inherited."""
        if self.write is None or not {str(key) for key in self.write} & set(_LOGIN_KEYS):
            return self
        where = f"the write login of Oracle at {self.dsn}"
        block = substitute({str(key): value for key, value in self.write.items() if key in _LOGIN_KEYS}, where=where, environ=environ)
        if not isinstance(block, Mapping):  # pragma: no cover -- a mapping substitutes to a mapping
            raise TypeError(where)
        login = {str(key): value for key, value in block.items()}
        if ("user" in login) != ("password" in login):
            msg = f"{where} names {'a user' if 'user' in login else 'a password'} alone: give it both user and password"
            raise ValueError(msg)
        if "user" not in login:
            msg = f"{where} overrides dsn without credentials: give it both user and password"
            raise ValueError(msg)
        values = self.model_dump(exclude={"write", "password"}) | {"password": self.password.get_secret_value()} | login
        return OracleConfig.model_validate(values)


class ArrowStream(Protocol):
    def __arrow_c_stream__(self, requested_schema: object = None) -> object: ...


class Described(Protocol):
    """A query's column, as python-oracledb's `FetchInfo` describes it."""

    @property
    def name(self) -> str: ...
    @property
    def type_code(self) -> object: ...
    @property
    def precision(self) -> int | None: ...
    @property
    def scale(self) -> int | None: ...


class Cursor(Protocol):
    """What this module asks of a python-oracledb cursor."""

    @property
    def rowcount(self) -> int: ...
    @property
    def description(self) -> Sequence[Described] | None: ...
    def execute(self, statement: str, parameters: list[object] | dict[str, object] | None = None, /) -> object: ...
    def executemany(self, statement: str, rows: list[tuple[object, ...]], /) -> None: ...
    def setinputsizes(self, *sizes: object) -> object: ...
    def fetchall(self) -> list[tuple[object, ...]]: ...
    def close(self) -> None: ...


class Connection(Protocol):
    """What this module asks of a python-oracledb connection."""

    call_timeout: int

    def cursor(self) -> Cursor: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...
    def createlob(self, lob_type: oracledb.DbType, data: str, /) -> object: ...
    def fetch_df_batches(self, statement: str, parameters: list[object] | dict[str, object] | None = None, size: int | None = None, *, fetch_decimals: bool | None = None) -> Iterator[ArrowStream]: ...


class OracleClient:
    """The process's one Oracle Client, which thick mode loads before its first connection, once, however many
    threads connect at once."""

    def __init__(self, init: Callable[..., None] = oracledb.init_oracle_client) -> None:
        self._init = init
        self._lock = threading.Lock()
        self._ready = False

    def load(self, lib_dir: str | None) -> None:
        with self._lock:
            if not self._ready:
                self._init(lib_dir=lib_dir)
                self._ready = True


CLIENT = OracleClient()


def login(config: OracleConfig) -> Connection:
    deadline = min(CONNECT_TIMEOUT_S, config.timeout_s)
    return oracledb.connect(user=config.user, password=config.password.get_secret_value(), dsn=config.dsn, tcp_connect_timeout=deadline)


def connect_to(config: OracleConfig, /, *, log_in: Callable[[OracleConfig], Connection] = login, client: OracleClient = CLIENT) -> Connection:
    """A connection with a deadline on its login, `timeout_s` and at most `CONNECT_TIMEOUT_S`, and on every round trip.
    Thin mode bounds only the TCP connect: a database that accepts TCP but never answers the login would hang the run,
    so the login runs in a thread that the caller stops waiting for, and that closes the connection if the login
    answers after all."""
    if config.mode == "thick":
        client.load(config.client_lib_dir)
    connected: Future[Connection] = Future()
    threading.Thread(target=_resolve, args=(connected, lambda: log_in(config)), daemon=True).start()
    if not wait([connected], timeout=(deadline := min(CONNECT_TIMEOUT_S, config.timeout_s))).done:
        connected.add_done_callback(_close_late)  # a login that answers after all is no one's: close its session
        msg = f"Oracle at {config.dsn} accepted a connection but did not log in within {deadline:g}s: the listener or the database is hung"
        raise TimeoutError(msg)
    connection = connected.result()
    connection.call_timeout = _milliseconds(config.timeout_s)
    return connection


def _milliseconds(timeout_s: float) -> int:
    """A deadline as `call_timeout` takes it: milliseconds per round trip, at least 1, since 0 disables it."""
    return max(1, math.ceil(timeout_s * 1000))


def _resolve[T](future: Future[T], call: Callable[[], T]) -> None:
    try:
        future.set_result(call())
    except Exception as error:  # noqa: BLE001 -- handed to the waiting caller, which raises it
        future.set_exception(error)


def _close_late(connected: Future[Connection]) -> None:
    """Close a connection whose login finished after its caller stopped waiting, so its session does not stay open."""
    if connected.exception() is not None:
        return
    try:
        connected.result().close()
    except Exception:  # logged: the session ends when the process does
        log.warning("could not close a connection whose login finished after its deadline", exc_info=True)


_TRANSIENT_CODES = frozenset(
    {
        "DPY-4011",  # thin: the database or network closed the connection
        "DPY-4024",  # thin: the call timed out
        "ORA-00060",  # a deadlock: this session was its victim
        "ORA-01013",  # thick: the call was cancelled, as its timeout cancels it
        "ORA-03113",  # end-of-file on the communication channel
        "ORA-03114",  # not connected
        "ORA-03135",  # the connection lost contact
        "ORA-03156",  # the call timed out
        "ORA-12170",  # the connect timed out
        "ORA-12514",  # the listener does not know the service yet, as while the database starts
        "ORA-12541",  # no listener
    }
)


_CODE = re.compile(r"(?:ORA|DPY|DPI)-\d{4,5}")


def _code(error: BaseException) -> str:
    """A python-oracledb error's code, as `ORA-03113` or `DPY-6005`, which its message begins with; empty for any
    other error."""
    found = _CODE.match(str(error)) if isinstance(error, oracledb.Error) else None
    return found.group(0) if found is not None else ""


def transient(error: BaseException) -> bool:
    """Whether a failure is one a retry may get past: a timeout, a connection that failed or dropped (every DPY-6xxx is
    a connection thin mode could not make), a deadlock."""
    if isinstance(error, TimeoutError | ConnectionError):
        return True
    if not isinstance(error, oracledb.Error):
        return False
    code = _code(error)
    info = error.args[0] if error.args else None
    return code.startswith("DPY-6") or code in _TRANSIENT_CODES or getattr(info, "isrecoverable", False) is True


@dataclass(frozen=True)
class OracleDatabase:
    """An Oracle database: a `Source`, whose fetches each open a connection, and a `Destination`. Opening one
    connects to nothing. Not a pool: its background thread joins a connection attempt that never ends, so a hung
    database would keep the process from exiting."""

    config: OracleConfig
    write_config: OracleConfig | None = None
    """The login that writes, resolved; None: `config.write_login(environ)` resolves it as a write begins."""
    connect: Callable[[OracleConfig], Connection] = connect_to
    environ: Mapping[str, str] | None = None
    """Where a write login's `${VAR}`s are looked up as a write begins; None: `os.environ`."""

    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table:
        sql = _sql.statement(query)
        values = _sql.bound(sql, binds, "oracle", what=_sql.label(query))
        with closing(self._open(self.config, access="read")) as connection:
            return _fetch(connection, sql, values, query=query, max_rows=self.config.max_rows)

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> OracleDatabase:
        """This database with a dataset's own limits in place of its defaults."""
        limits = {name: value for name, value in (("timeout_s", timeout_s), ("max_rows", max_rows)) if value is not None}
        return replace(self, config=self.config.model_copy(update=limits)) if limits else self

    @contextmanager
    def read_only(self) -> Generator[OracleDatabase | OracleTransaction]:
        """Under `read_only`, one connection's read-only transaction, which every fetch in the block reads at one
        moment; under `read_committed`, this database, whose fetches open connections of their own and run at once."""
        if self.config.isolation != "read_only":
            yield self
            return
        with closing(self._open(self.config, access="read")) as connection:
            try:
                with closing(connection.cursor()) as cursor:
                    cursor.execute("SET TRANSACTION READ ONLY")
            except Exception as error:
                if transient(error):
                    msg = f"starting read-only transaction on Oracle at {self.config.dsn} failed: {error}"
                    raise Transient(msg) from error
                raise
            try:
                yield OracleTransaction(connection, self.config.max_rows)
            finally:
                _sql.quietly("roll back a read-only transaction", connection.rollback, dsn=self.config.dsn)

    @contextmanager
    def writing(self) -> Generator[OracleWriter]:
        login = self.write_config or self.config.write_login(self.environ)
        with closing(self._open(login, access="write")) as connection:
            writer = OracleWriter(connection, login.max_rows)
            try:
                yield writer
            finally:
                if not writer.committed:
                    _sql.quietly("roll back an uncommitted write", connection.rollback, dsn=login.dsn)

    def _open(self, config: OracleConfig, *, access: Literal["read", "write"]) -> Connection:
        start = time.perf_counter()
        try:
            connection = self.connect(config)
        except Exception as error:
            where = f"connecting to Oracle at {config.dsn} as {config.user}"
            if transient(error):
                msg = f"{where} failed: {error}"
                raise Transient(msg) from error
            error.add_note(f"while {where}")
            raise
        log.info("connected", extra={"dsn": config.dsn, "access": access, "connect_ms": ms_since(start)})
        return connection


@dataclass(frozen=True)
class OracleTransaction:
    """One connection's read-only transaction, as `OracleDatabase.read_only` began it. Its fetches may come from
    several threads: they take turns, since a connection is not safe to use from two at once."""

    connection: Connection
    max_rows: int
    turn: threading.Lock = field(default_factory=threading.Lock, repr=False)
    timeout_s: float | None = None
    """A dataset's own deadline on each round trip; None: the connection's, the database's."""

    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table:
        sql = _sql.statement(query)
        values = _sql.bound(sql, binds, "oracle", what=_sql.label(query))
        with self.turn:
            if self.timeout_s is None:
                return _fetch(self.connection, sql, values, query=query, max_rows=self.max_rows)
            previous = self.connection.call_timeout
            self.connection.call_timeout = _milliseconds(self.timeout_s)
            try:
                return _fetch(self.connection, sql, values, query=query, max_rows=self.max_rows)
            finally:
                self.connection.call_timeout = previous

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> OracleTransaction:
        """This transaction with a dataset's own limits: `max_rows`, and `timeout_s` on each of its round trips, the
        connection's own restored after each, since the transaction's other fetches share it."""
        limits = {name: value for name, value in (("timeout_s", timeout_s), ("max_rows", max_rows)) if value is not None}
        return replace(self, **limits) if limits else self

    def read_only(self) -> nullcontext[OracleTransaction]:
        return nullcontext(self)  # already in one


def _fetch(connection: Connection, sql: str, binds: Mapping[str, object], *, query: str | FileQuery, max_rows: int) -> pa.Table:
    """A query's rows as Arrow, lower-cased, raising `Transient` for a failure a retry may get past."""
    start = time.perf_counter()
    created_lobs: list[object] = []
    try:
        lobs: dict[str, object] = {}
        for name, value in binds.items():
            if _long(value):
                lob = connection.createlob(oracledb.DB_TYPE_CLOB, value)
                created_lobs.append(lob)
                lobs[name] = lob
            else:
                lobs[name] = value
        table = _read(connection, sql, lobs, max_rows=max_rows, what=_sql.label(query))
    except Exception as error:
        if transient(error):
            msg = f"{_sql.label(query)} failed: {error}"
            raise Transient(msg) from error
        raise
    finally:
        for lob in created_lobs:
            if callable(close := getattr(lob, "close", None)):
                _sql.quietly("close temporary CLOB", close)
    log.info("query", extra={"query": _sql.label(query), "rows": table.num_rows, "query_ms": ms_since(start)})
    return table


def _long(value: object) -> TypeGuard[str]:
    """Whether a string binds only as a CLOB: longer than `VARCHAR2_BYTES` in UTF-8."""
    return isinstance(value, str) and len(value.encode()) > VARCHAR2_BYTES


def _read(connection: Connection, sql: str, binds: dict[str, object] | list[object], *, max_rows: int, what: str) -> pa.Table:
    """A statement's rows as Arrow, lower-cased; more than `max_rows` fails as soon as it passes the limit."""
    tables: list[pa.Table] = []
    rows = 0
    try:
        for frame in connection.fetch_df_batches(sql, binds or None, size=_sql.FETCH_ROWS, fetch_decimals=True):
            table = pa.table(frame)
            rows += table.num_rows
            if rows > max_rows:
                raise TooManyRowsError(what, max_rows)
            tables.append(table)
    except oracledb.DatabaseError as error:
        if _code(error) == "ORA-01466":
            error.add_note(
                'a table this query reads changed its definition (a TRUNCATE counts) just before the read-only transaction began: run again, or set the source\'s isolation = "read_committed"'
            )
        raise
    if not tables:  # a query that returned no batch at all: its columns, and no rows
        return pa.table({str(column.name).lower(): pa.array([], pa.null()) for column in (_described(connection, sql, binds) or ())})
    combined = pa.concat_tables(tables)
    if beyond := {name.lower(): value for name in combined.column_names if (value := _beyond_whole(combined.column(name))) is not None}:
        described = _described(connection, sql, binds)
        if described is None:
            cols = ", ".join(sorted(beyond))
            msg = (
                f"{what}: column(s) {cols} hold float values beyond 2^53 and the query could not be described to verify whether they are unconstrained NUMBERs: "
                "cast exact numbers explicitly as NUMBER(p,s) or TO_CHAR(...)"
            )
            raise InvalidData(msg)
        for column in described:
            name = str(column.name).lower()
            if name in beyond and column.type_code is oracledb.DB_TYPE_NUMBER and column.precision == 0 and column.scale == _NO_SCALE:
                msg = (
                    f"{what}: column {name} is a NUMBER with no precision, which the driver reads as a float, and holds {beyond[name]:.0f}, beyond 2^53, which a"
                    f" float holds only roughly: select it as text if it names something, as TO_CHAR({name}), or CAST it AS NUMBER(p,s) for an amount"
                )
                raise InvalidData(msg)
    return _sql.lowered(combined)


def _beyond_whole(values: pa.ChunkedArray) -> float | None:
    """A float column's largest magnitude, where it is beyond 2^53, which a double holds whole numbers only roughly
    past; None otherwise. Asked only of float columns, it costs no round trip unless one holds such a value."""
    if not pa.types.is_floating(values.type) or values.null_count == len(values):
        return None
    largest = _arrow.max_of(_arrow.abs_of(values))
    return largest if isinstance(largest, float) and largest > WHOLE else None


def _described(connection: Connection, sql: str, binds: dict[str, object] | list[object]) -> Sequence[Described] | None:
    """A query's columns, as the query wrapped to select no row describes them; None where the wrapper cannot
    describe it."""
    cleaned = sql.rstrip().rstrip(";")
    try:
        with closing(connection.cursor()) as cursor:
            cursor.execute(f"SELECT * FROM ({cleaned}) WHERE 1 = 0", binds or None)
            return list(cursor.description or ())
    except oracledb.DatabaseError:
        log.warning("could not describe a query's columns", exc_info=True)
        return None


def _execute(connection: Connection, statement: str, binds: Sequence[object] = ()) -> int:
    """Run one statement, and the rows it touched."""
    with closing(connection.cursor()) as cursor:
        cursor.execute(statement, list(binds))
        return cursor.rowcount


@dataclass
class OracleWriter:
    """One write on one Oracle database: nothing is kept unless `commit` is called."""

    connection: Connection
    max_rows: int
    committed: bool = False

    def table(self, name: str, row: type[Row], key: Sequence[str] = ()) -> OracleTable:
        return OracleTable(self.connection, _sql.identifier(name), row, tuple(key), self.max_rows)

    def commit(self) -> None:
        self.connection.commit()
        self.committed = True


_DESCRIBE = """
SELECT column_name, data_type, char_length, data_precision, data_scale, nullable, data_default, identity_column, virtual_column,
    data_length, char_used
FROM all_tab_cols
WHERE owner = COALESCE(:owner, SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')) AND table_name = :name AND hidden_column = 'NO'
ORDER BY column_id
"""


@dataclass
class OracleTable:
    """One table inside an open write: `fi_core.data.table.Table` in Oracle's DML."""

    connection: Connection
    name: str
    row: type[Row]
    key: tuple[str, ...] = ()
    max_rows: int = 1_000_000

    def describe(self) -> TableSpec | None:
        owner, _, name = self.name.upper().rpartition(".")
        with closing(self.connection.cursor()) as cursor:
            cursor.execute(_DESCRIBE, {"owner": owner or None, "name": name})
            rows = cursor.fetchall()
        if not rows:
            return None
        return TableSpec("oracle", self.name, {column.name: column for column in (_column(row) for row in rows)})

    @cached_property
    def _spec(self) -> TableSpec | None:
        return self.describe()

    def locked(self, **equals: object) -> pa.Table:
        """The rows equal to `equals`, with the table locked in `SHARE ROW EXCLUSIVE` mode until this write ends. Oracle
        has no range locks: a row lock (`FOR UPDATE`) covers only rows that exist, so a second writer of the same new
        rows would pass; the table lock holds every other writer of this table, and leaves its readers be."""
        found = _sql.declared(self.row, list(equals))
        where: list[str] = []
        binds: list[object] = []
        for column in found:
            if (value := equals[column.name]) is None:
                where.append(f"{_q(column.name)} IS NULL")
            else:
                binds.append(_sql.wall(value, column))
                where.append(f"{_q(column.name)} = :{len(binds)}")
        _execute(self.connection, f"LOCK TABLE {self.name} IN SHARE ROW EXCLUSIVE MODE")
        names = ", ".join(_q(column.name) for column in columns(self.row))
        sql = f"SELECT {names} FROM {self.name}" + (f" WHERE {' AND '.join(where)}" if where else "")
        table = _read(self.connection, sql, binds, max_rows=self.max_rows, what=f"the rows of {self.name} to lock")
        conformed, _ = conform(_sql.aware(table, self.row), self.row, name=self.name)
        return conformed

    def delete(self, *, within: Within | None = None, matching: pa.Table | None = None) -> int:
        conditions: list[str] = []
        between: list[object] = []
        position = matching.num_columns if matching is not None else 0
        if within is not None:
            (column,) = _sql.declared(self.row, [within.column])
            conditions.append(f"{_q(column.name)} >= :{position + 1} AND {_q(column.name)} < :{position + 2}")
            between = [_sql.wall(within.start, column), _sql.wall(within.end, column)]
        if matching is None:
            where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
            return _execute(self.connection, f"DELETE FROM {self.name}{where}", between)
        if not len(matching):
            return 0  # no row matches none
        distinct_rows = _sql.distinct(matching)
        found = _sql.declared(self.row, distinct_rows.column_names)
        matches = [f"{_q(column.name)} = :{index}" for index, column in enumerate(found, 1)]
        return self._many(f"DELETE FROM {self.name} WHERE {' AND '.join(matches + conditions)}", distinct_rows, extra_tail=between)

    def upsert(self, rows: pa.Table) -> int:
        key = _sql.require_key(self.name, self.key, "upsert")
        if not len(rows):
            return 0
        merged = self._merge(rows, key, update=True)
        # every column is the key: a row the table has already matches, and the MERGE counts only the rows it inserts
        upserted = len(rows) if set(rows.column_names) <= set(key) else merged
        _sql.check_count(f"the upsert into {self.name}", len(rows), upserted)
        return upserted

    def insert_new(self, rows: pa.Table) -> int:
        key = _sql.require_key(self.name, self.key, "insert_new")
        return self._merge(rows, key, update=False) if len(rows) else 0

    def insert(self, rows: pa.Table) -> int:
        if not len(rows):
            return 0
        found = _sql.declared(self.row, rows.column_names)
        inserted = self._many(f"INSERT INTO {self.name} ({', '.join(_q(column.name) for column in found)}) VALUES ({_positions(len(found))})", rows)
        _sql.check_count(f"the insert into {self.name}", len(rows), inserted)
        return inserted

    def _merge(self, rows: pa.Table, key: Sequence[str], *, update: bool) -> int:
        found = _sql.declared(self.row, rows.column_names)
        names = [column.name for column in found]
        source = ", ".join(f":{index} AS {_q(name)}" for index, name in enumerate(names, 1))
        on = " AND ".join(f"t.{_q(name)} = s.{_q(name)}" for name in key)
        statement = f"MERGE INTO {self.name} t USING (SELECT {source} FROM dual) s ON ({on})"
        if update and (changed := [name for name in names if name not in key]):
            statement += f" WHEN MATCHED THEN UPDATE SET {', '.join(f't.{_q(name)} = s.{_q(name)}' for name in changed)}"
        statement += f" WHEN NOT MATCHED THEN INSERT ({', '.join(map(_q, names))}) VALUES ({', '.join(f's.{_q(name)}' for name in names)})"
        return self._many(statement, rows)

    def _bound(self, rows: pa.Table) -> tuple[list[Column], list[tuple[object, ...]]]:
        """Rows as Oracle binds them: as `_sql.for_binding` leaves them, and booleans as 0 and 1 where the column is a
        `NUMBER`."""
        found, values = _sql.for_binding(rows, self.row)
        spec = self._spec
        numbers = [index for index, column in enumerate(found) if column.kind == "bool" and spec is not None and (dest := spec.columns.get(column.name)) is not None and dest.type == "NUMBER"]
        if not numbers:
            return found, values
        return found, [tuple(int(value) if index in numbers and isinstance(value, bool) else value for index, value in enumerate(row)) for row in values]

    def _many(self, statement: str, rows: pa.Table, *, extra_tail: Sequence[object] = ()) -> int:
        """Run `statement` for `rows`, `WRITE_ROWS` at a time, slicing Arrow chunks before Python materialization,
        each string column holding one longer than `VARCHAR2_BYTES` bound as a CLOB."""
        written = 0
        had_clobs = False
        with closing(self.connection.cursor()) as cursor:
            for chunk in _sql.arrow_slices(rows):
                found, values = self._bound(chunk)
                part = [(*row, *extra_tail) for row in values] if extra_tail else values
                clobs = [index for index, column in enumerate(found) if _sql.kind_of(column) == "str" and any(_long(row[index]) for row in part)]
                if clobs:
                    cursor.setinputsizes(*(oracledb.DB_TYPE_CLOB if index in clobs else None for index in range(len(part[0]))))
                    had_clobs = True
                elif had_clobs:
                    cursor.setinputsizes()
                    had_clobs = False
                cursor.executemany(statement, part)
                written += cursor.rowcount
        return written


def _q(name: str) -> str:
    return quoted(name, "oracle")


def _positions(count: int) -> str:
    return ", ".join(f":{index}" for index in range(1, count + 1))


def _column(row: Iterable[object]) -> DestColumn:
    """A column as `all_tab_cols` describes it. A `VARCHAR2` or `CHAR` declared in bytes (`char_used = 'B'`) holds
    `data_length` bytes, however few characters they make; `NCHAR` and `NVARCHAR2` are always in characters."""
    name, data_type, char_length, precision, scale, nullable, default, identity, virtual, data_length, char_used = tuple(row)
    written = str(data_type).upper()
    kind = re.sub(r"\(\d+\)", "", written)  # strip precision e.g. TIMESTAMP(6) WITH TIME ZONE -> TIMESTAMP WITH TIME ZONE
    text = kind in {"CHAR", "NCHAR", "VARCHAR2", "NVARCHAR2"}
    in_bytes = text and kind in {"CHAR", "VARCHAR2"} and char_used == "B"
    return DestColumn(
        name=str(name).lower(),
        type=kind,
        length=int(str(data_length if in_bytes else char_length)) if text else None,
        unit="bytes" if in_bytes else "characters",
        precision=int(str(precision)) if precision is not None else None,
        scale=int(str(scale)) if scale is not None else None,
        nullable=nullable == "Y",
        generated=identity == "YES" or virtual == "YES",
        defaulted=default is not None and bool(str(default).strip()),
    )


@contextmanager
def open_database(config: OracleConfig, *, write_config: OracleConfig | None = None, environ: Mapping[str, str] | None = None) -> Generator[OracleDatabase]:
    """An Oracle database, as `config` names it: a `Source` and a `Destination`. Opening it connects to nothing;
    each fetch, read-only transaction and write opens its own connection, and closes it."""
    yield OracleDatabase(config, write_config, environ=environ)
