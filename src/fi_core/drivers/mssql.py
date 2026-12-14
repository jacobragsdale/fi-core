"""SQL Server through mssql-python, Microsoft's driver, which bundles its ODBC driver: the `mssql` kind, a `Source` and a
`Destination`. A query binds `%(name)s`; a tuple binds as one JSON array, which the SQL unpacks with `OPENJSON`.

**Logins.** A database names its login with structured fields (`server`, `database`, `port`, `auth`, `user`,
`password`, `encrypt`, `trust_server_certificate`, `options`), from which `fi_core.drivers._login` builds a
connection string that is secure by default, or with a whole `connection_string`; never both. Its `write` table names
the login that writes, inheriting the server, database and TLS settings but never a credential. That table is left as
written, `${VAR}`s and all, until a write begins, so a run that only reads never needs the write login's secrets. A
login waits at most `LOGIN_TIMEOUT_S`, and every statement `timeout_s`.

**Reads** connect with autocommit on, so a fetch begins no transaction it does not ask for, and arrive as Arrow, typed
by the driver, with lower-case names. Char data is fetched as UTF-8 where that is exact (`fetches_char_as_utf8`).
`read_only()` under `isolation = "snapshot"` sets that level and then begins explicitly, and ends with `IF @@TRANCOUNT
> 0 ROLLBACK TRANSACTION`: with autocommit off, the driver's implicit transaction would begin at the `SET` itself, under
the default level, and SQL Server refuses to switch a begun transaction to snapshot. A failed rollback, as on a
connection a timeout killed, is logged and never hides the error that ended the block. Under `read_committed` or `none`
each statement sees its own moment however it is run, so `read_only()` holds no connection: its fetches each open one,
and run at once rather than taking turns on one. A failure worth retrying (a connection that
failed or dropped, a timeout, a deadlock) raises `Transient`; the loader retries it, never this module.

Azure Synapse: its serverless SQL pool has no transactions to read in, so `isolation = "none"` sets, begins and rolls
back nothing, as `read_committed` does; its dedicated pool has no snapshot isolation and no `OPENJSON`, and takes `read_committed` or `none`
with no tuple binds.

**Writes** (`writing()`) connect with autocommit off and commit only on `commit()`; they are never retried. Each
column binds with its type given (`send`), since mssql-python types a column by its longest value and binds the whole
column as `varchar` when that value is ASCII: the server then converts every value through the database's code page,
and `日本` arrives as `??`, with no error. A string binds as `nvarchar`, sized in UTF-16 units, and a decimal as its
text. A row holding a string longer than 4,000 units, which only `nvarchar(max)` binds, goes alone: the driver streams
such a value, and a batch holding one runs each row by itself and counts only the last.

An upsert, an insert of new rows, and a delete by values stage their rows in a `#temp` table, which any login may
create, shaped by `SELECT TOP 0 ... INTO` from the destination itself so it has its types exactly, and counted with
`COUNT_BIG`. The driver's bulk copy is not used: it opens a connection of its own, outside the write's transaction.
An upsert is an UPDATE then an INSERT of the keys still missing, never `MERGE`, whose history of defects in SQL Server
is long; the INSERT holds `UPDLOCK, HOLDLOCK` on the keys it checks, so two writers never insert one key twice."""

import itertools
import locale
import logging
import sys
import threading
import time
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal, Protocol, Self

import mssql_python
import pyarrow as pa
from pydantic import ConfigDict, ModelWrapValidatorHandler, PrivateAttr, SecretStr, model_validator

from fi_core._vars import substitute
from fi_core.data.dataset import FileQuery
from fi_core.data.row import Kind, Row, columns, conform
from fi_core.data.source import Bind, SourceConfig, TooManyRowsError, Transient
from fi_core.data.table import DestColumn, TableSpec, Within, quoted
from fi_core.drivers import _login, _sql
from fi_core.drivers._sql import binds_named
from fi_core.logs import ms_since

__all__ = ["LOGIN_TIMEOUT_S", "MssqlConfig", "MssqlDatabase", "MssqlTable", "MssqlTransaction", "MssqlWriter", "binds_named", "open_database"]

log = logging.getLogger(__name__)
LOGIN_TIMEOUT_S = 30
"""The longest a login waits, however long its statements may take."""
_LOGIN_KEYS = _login.LOGIN_KEYS | {"connection_string"}
_END_READ_ONLY = "IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION"
_STAGE = "#job_stage"
_MATCH = "#job_match"


class MssqlConfig(SourceConfig):
    model_config = ConfigDict(extra="forbid")

    connection_string: SecretStr
    """The connection string: as written, or built from the structured fields, which validation replaces with it."""
    isolation: Literal["snapshot", "read_committed", "none"] = "snapshot"
    """How a read-only transaction reads: as of one moment, each statement as of its own, or in no transaction at all,
    as Azure Synapse's serverless pool needs (its dedicated pool needs `read_committed` or `none`). Snapshot needs
    `ALLOW_SNAPSHOT_ISOLATION ON`; connect to the primary, so a read includes what was just written."""
    write: Mapping[str, object] | None = None
    """The login that writes, as written, `${VAR}`s and all: resolved only when a write begins. Without one, the
    database's own login writes. Keys other than a login's, such as a framework's `ledger`, are the framework's."""
    _inherited: dict[str, object] = PrivateAttr(default_factory=dict)
    """The structured fields a `write` table inherits: never a credential."""

    @model_validator(mode="wrap")
    @classmethod
    def _resolve(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """The structured fields, or `connection_string`, as one `connection_string`, after `${VAR}` is replaced."""
        if not isinstance(data, Mapping):
            return handler(data)
        values = {str(key): value for key, value in data.items()}
        login = {key: values.pop(key) for key in sorted(_LOGIN_KEYS) if key in values}
        if isinstance(raw := login.get("connection_string"), SecretStr):
            login["connection_string"] = raw.get_secret_value()
        values["connection_string"] = _login.connection_string(login)
        config = handler(values)
        config._inherited = {key: value for key, value in login.items() if key in _login.INHERITED}  # noqa: SLF001 -- its own private field
        return config

    def write_login(self, environ: Mapping[str, str] | None = None) -> MssqlConfig:
        """The config a write connects with: the `write` table's login, its `${VAR}`s replaced from `environ` (default
        `os.environ`); or this config, where there is no `write` table or it names no login."""
        if self.write is None or not {str(key) for key in self.write} & _LOGIN_KEYS:
            return self
        where = f"the write login of SQL Server {target(self.connection_string.get_secret_value())}"
        block = substitute({str(key): value for key, value in self.write.items() if key in _LOGIN_KEYS}, where=where, environ=environ)
        if not isinstance(block, Mapping):  # pragma: no cover -- a mapping substitutes to a mapping
            raise TypeError(where)
        connection_string = _login.connection_string({str(key): value for key, value in block.items()}, parent=self._inherited)
        return self.model_copy(update={"connection_string": SecretStr(connection_string), "write": None})


class ArrowReader(Protocol):
    @property
    def schema(self) -> pa.Schema: ...
    def __iter__(self) -> Iterator[pa.RecordBatch]: ...
    def close(self) -> None: ...


class Cursor(Protocol):
    """What this module asks of an mssql-python cursor."""

    rowcount: int

    def execute(self, statement: str, /, *parameters: object) -> object: ...
    def executemany(self, statement: str, rows: Sequence[Sequence[object]], /) -> None: ...
    def setinputsizes(self, sizes: Sequence[int | tuple[int, ...]], /) -> None: ...
    def arrow_reader(self, batch_size: int = ...) -> ArrowReader: ...
    def fetchone(self) -> object: ...
    def fetchall(self) -> Sequence[Iterable[object]]: ...
    def close(self) -> None: ...


class Connection(Protocol):
    """What this module asks of an mssql-python connection."""

    timeout: int
    """Seconds each statement may run; 0: no limit."""

    def cursor(self) -> Cursor: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


class Connect(Protocol):
    def __call__(self, config: MssqlConfig, /, *, autocommit: bool) -> Connection: ...


def connect_to(config: MssqlConfig, /, *, autocommit: bool) -> Connection:
    """A connection with a deadline on its login, `timeout_s` and at most `LOGIN_TIMEOUT_S`, and on every statement,
    fetching char data as UTF-8 where that is exact. A read's has autocommit on; a write's has it off, and commits."""
    connection = mssql_python.connect(config.connection_string.get_secret_value(), autocommit=autocommit, timeout=_seconds(min(LOGIN_TIMEOUT_S, config.timeout_s)))
    try:
        connection.timeout = _seconds(config.timeout_s)
        if fetches_char_as_utf8(sys.platform, locale.getencoding()):
            connection.setdecoding(mssql_python.SQL_CHAR, encoding="utf-8", ctype=mssql_python.SQL_CHAR)
    except BaseException:
        connection.close()
        raise
    return connection


def _seconds(timeout_s: float) -> int:
    """A deadline as the driver takes it, whole seconds, rounded up: its 0 means none at all."""
    return max(1, -int(-timeout_s // 1))


def fetches_char_as_utf8(platform: str, encoding: str) -> bool:
    """Whether a connection fetches char data (`char`, `varchar`, `text`, and `json`, which the driver gets as
    `varchar(max)`) as UTF-8. Under the driver's default, UTF-16, mssql-python drops some characters outside Unicode's
    Basic Multilingual Plane, emoji among them, from `varchar(max)` values, with no error.

    Fetched as char, the data comes in the charset of the process's locale, and in UTF-8 for a charset the driver does
    not convert to, as glibc's C and POSIX locales' `ANSI_X3.4-1968`: so on Linux it is exact under a UTF-8 locale and
    under the C locale. Any other charset, and Windows and macOS, where it is unverified, keep the default. It is decided
    as each connection opens, from the locale then."""
    return platform == "linux" and (encoding.replace("-", "").lower() == "utf8" or encoding == "ANSI_X3.4-1968")


def target(connection_string: str) -> str:
    """The server and database a connection string names, for errors: never its credentials."""
    return _login.target(connection_string)


_TRANSIENT_STATES = frozenset({"HYT00", "HYT01", "HY008", "08S01", "08001", "08003", "08004", "08007", "40001", "40003"})
"""ODBC's SQLSTATEs for a timeout or cancelled call (HYT00, HYT01, HY008), a connection that failed, closed or dropped
(08xxx), and a deadlock victim or a statement whose completion is unknown (40001, 40003)."""
_TRANSIENT_NATIVE_ERRORS = frozenset({64, 233, 1205, 10053, 10054, 10060, 10928, 10929, 40197, 40501, 40540, 40613, 49918, 49919, 49920})
"""SQL Server and Azure SQL native error numbers worth retrying (dropped pipe, deadlock, throttling, service busy)."""
_TRANSIENT_PHRASES = (
    "timeout",
    "timed out",
    "operation canceled",
    "communication link failure",
    "client unable to establish connection",
    "connection not open",
    "server rejected the connection",
    "connection failure during transaction",
    "deadlocked",
)
"""What the driver's message says where it keeps no SQLSTATE."""


def transient(error: BaseException) -> bool:
    """Whether a failure is one a retry may get past: a timeout, a connection that failed or dropped, a deadlock, or Azure SQL throttling."""
    if isinstance(error, TimeoutError | ConnectionError):
        return True
    if not isinstance(error, mssql_python.Error) or isinstance(error, mssql_python.ConnectionStringParseError):
        return False
    if error.native_error in _TRANSIENT_NATIVE_ERRORS:
        return True
    if error.sqlstate is not None:
        return error.sqlstate.upper() in _TRANSIENT_STATES
    return any(phrase in str(error).lower() for phrase in _TRANSIENT_PHRASES)


@dataclass(frozen=True)
class MssqlDatabase:
    """A SQL Server database: a `Source`, whose fetches each open a connection, and a `Destination`. Opening one
    connects to nothing."""

    config: MssqlConfig
    write_config: MssqlConfig | None = None
    """The login that writes, resolved; None: `config.write_login(environ)` resolves it as a write begins."""
    connect: Connect = connect_to
    environ: Mapping[str, str] | None = None
    """Where a write login's `${VAR}`s are looked up as a write begins; None: `os.environ`."""

    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table:
        sql = _sql.statement(query)
        values = _sql.bound(sql, binds, "mssql", what=_sql.label(query))
        with closing(self._open(self.config, access="read")) as connection:
            return _fetch(connection, sql, values, query=query, max_rows=self.config.max_rows)

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> MssqlDatabase:
        """This database with a dataset's own limits in place of its defaults."""
        limits = {name: value for name, value in (("timeout_s", timeout_s), ("max_rows", max_rows)) if value is not None}
        return replace(self, config=self.config.model_copy(update=limits)) if limits else self

    @contextmanager
    def read_only(self) -> Generator[MssqlDatabase | MssqlTransaction]:
        """Under `snapshot`, one connection's transaction, which every fetch in the block reads at one moment; under
        `read_committed` or `none`, this database, whose fetches open connections of their own and run at once, since
        a transaction at those levels holds no moment for them to share."""
        if self.config.isolation != "snapshot":
            yield self
            return
        with closing(self._open(self.config, access="read")) as connection:
            transaction = MssqlTransaction(connection, self.config.max_rows)
            try:
                with closing(connection.cursor()) as cursor:
                    cursor.execute("SET TRANSACTION ISOLATION LEVEL SNAPSHOT")
                    cursor.execute("BEGIN TRANSACTION")
            except Exception as error:
                if transient(error):
                    msg = f"starting read-only transaction on SQL Server {self.target} failed: {error}"
                    raise Transient(msg) from error
                raise
            try:
                yield transaction
            finally:
                _sql.quietly("roll back a read-only transaction", lambda: _execute(connection, _END_READ_ONLY), target=self.target)

    @contextmanager
    def writing(self) -> Generator[MssqlWriter]:
        login = self.write_config or self.config.write_login(self.environ)
        write_target = target(login.connection_string.get_secret_value())
        with closing(self._open(login, access="write")) as connection:
            writer = MssqlWriter(connection, login.max_rows)
            try:
                yield writer
            finally:
                if not writer.committed:
                    _sql.quietly("roll back an uncommitted write", connection.rollback, target=write_target)

    @property
    def target(self) -> str:
        return target(self.config.connection_string.get_secret_value())

    def _open(self, config: MssqlConfig, *, access: Literal["read", "write"]) -> Connection:
        start = time.perf_counter()
        actual_target = target(config.connection_string.get_secret_value())
        try:
            connection = self.connect(config, autocommit=access == "read")
        except Exception as error:
            # The driver names neither the server nor the database, and reports a missing database as a failed login.
            where = f"connecting to SQL Server {actual_target}"
            if transient(error):
                msg = f"{where} failed: {error}"
                raise Transient(msg) from error
            error.add_note(f"while {where}")
            raise
        log.info("connected", extra={"target": actual_target, "access": access, "connect_ms": ms_since(start)})
        return connection


@dataclass(frozen=True)
class MssqlTransaction:
    """One connection's read-only transaction, as `MssqlDatabase.read_only` began it. Its fetches may come from
    several threads: they take turns, since a connection is not safe to use from two at once."""

    connection: Connection
    max_rows: int
    turn: threading.Lock = field(default_factory=threading.Lock, repr=False)
    timeout_s: float | None = None
    """A dataset's own deadline on each statement; None: the connection's, the database's."""

    def fetch(self, query: str | FileQuery, binds: Mapping[str, Bind], /) -> pa.Table:
        sql = _sql.statement(query)
        values = _sql.bound(sql, binds, "mssql", what=_sql.label(query))
        with self.turn:
            if self.timeout_s is None:
                return _fetch(self.connection, sql, values, query=query, max_rows=self.max_rows)
            previous = self.connection.timeout
            self.connection.timeout = _seconds(self.timeout_s)
            try:
                return _fetch(self.connection, sql, values, query=query, max_rows=self.max_rows)
            finally:
                self.connection.timeout = previous

    def limited(self, *, timeout_s: float | None, max_rows: int | None) -> MssqlTransaction:
        """This transaction with a dataset's own limits: `max_rows`, and `timeout_s` on each of its statements, the
        connection's own restored after each, since the transaction's other fetches share it."""
        limits = {name: value for name, value in (("timeout_s", timeout_s), ("max_rows", max_rows)) if value is not None}
        return replace(self, **limits) if limits else self

    def read_only(self) -> nullcontext[MssqlTransaction]:
        return nullcontext(self)  # already in one


def _fetch(connection: Connection, sql: str, binds: Mapping[str, object], *, query: str | FileQuery, max_rows: int) -> pa.Table:
    """A query's rows as Arrow, lower-cased, raising `Transient` for a failure a retry may get past."""
    start = time.perf_counter()
    try:
        table = _read(connection, sql, binds, max_rows=max_rows, what=_sql.label(query))
    except Exception as error:
        if transient(error):
            msg = f"{_sql.label(query)} failed: {error}"
            raise Transient(msg) from error
        raise
    log.info("query", extra={"query": _sql.label(query), "rows": table.num_rows, "query_ms": ms_since(start)})
    return table


def _read(connection: Connection, sql: str, binds: Mapping[str, object] | Sequence[object], *, max_rows: int, what: str) -> pa.Table:
    """A statement's rows as Arrow, lower-cased; more than `max_rows` fails as soon as it passes the limit. The
    reader is closed however the read ends, which releases the server's cursor and its locks."""
    with closing(connection.cursor()) as cursor:
        if binds:
            cursor.execute(sql, binds)
        else:
            cursor.execute(sql)
        reader = cursor.arrow_reader(batch_size=_sql.FETCH_ROWS)
        try:
            batches: list[pa.RecordBatch] = []
            rows = 0
            for batch in reader:
                rows += batch.num_rows
                if rows > max_rows:
                    raise TooManyRowsError(what, max_rows)
                batches.append(batch)
            table = pa.Table.from_batches(batches, schema=reader.schema)
        finally:
            reader.close()
    return _sql.lowered(table)


def _execute(connection: Connection, statement: str, binds: Sequence[object] = ()) -> int:
    """Run one statement, and the rows it touched."""
    with closing(connection.cursor()) as cursor:
        if binds:
            cursor.execute(statement, tuple(binds))
        else:
            cursor.execute(statement)
        return max(cursor.rowcount, 0)


@dataclass
class MssqlWriter:
    """One write on one SQL Server database: nothing is kept unless `commit` is called."""

    connection: Connection
    max_rows: int
    committed: bool = False

    def table(self, name: str, row: type[Row], key: Sequence[str] = ()) -> MssqlTable:
        return MssqlTable(self.connection, _sql.identifier(name), row, tuple(key), self.max_rows)

    def commit(self) -> None:
        self.connection.commit()
        self.committed = True


_DESCRIBE = """
SELECT c.name, COALESCE(TYPE_NAME(c.system_type_id), t.name), c.max_length, c.precision, c.scale, c.is_nullable,
    c.is_identity, c.is_computed, c.default_object_id
FROM sys.columns AS c JOIN sys.types AS t ON c.user_type_id = t.user_type_id
WHERE c.object_id = OBJECT_ID(?)
ORDER BY c.column_id
"""
"""Each column's type is its system type's, so a column of an alias type, as `CREATE TYPE code FROM varchar(50)`, or
`sysname`, is the `varchar` or `nvarchar` it is; a CLR type, as `hierarchyid`, has no system type's name, and keeps
its own."""


@dataclass(frozen=True)
class MssqlTable:
    """One table inside an open write: `fi_core.data.table.Table` in SQL Server's DML."""

    connection: Connection
    name: str
    row: type[Row]
    key: tuple[str, ...] = ()
    max_rows: int = 1_000_000

    def describe(self) -> TableSpec | None:
        with closing(self.connection.cursor()) as cursor:
            cursor.execute(_DESCRIBE, (self.name,))
            rows = cursor.fetchall()
        if not rows:
            return None
        return TableSpec("mssql", self.name, {column.name: column for column in (_column(tuple(row)) for row in rows)})

    def locked(self, **equals: object) -> pa.Table:
        """The rows equal to `equals`, under `UPDLOCK, HOLDLOCK`, which holds the range they are in, so no other writer
        changes them, or inserts one, until this write ends."""
        found = _sql.declared(self.row, list(equals))
        where = [f"{_q(column.name)} IS NULL" if equals[column.name] is None else f"{_q(column.name)} = ?" for column in found]
        binds = [_sql.wall(equals[column.name], column) for column in found if equals[column.name] is not None]
        names = ", ".join(_q(column.name) for column in columns(self.row))
        sql = f"SELECT {names} FROM {self.name} WITH (UPDLOCK, HOLDLOCK)" + (f" WHERE {' AND '.join(where)}" if where else "")
        table = _read(self.connection, sql, tuple(binds), max_rows=self.max_rows, what=f"the rows of {self.name} to lock")
        conformed, _ = conform(_sql.aware(table, self.row), self.row, name=self.name)
        return conformed

    def delete(self, *, within: Within | None = None, matching: pa.Table | None = None) -> int:
        conditions: list[str] = []
        binds: list[object] = []
        if within is not None:
            (column,) = _sql.declared(self.row, [within.column])
            conditions.append(f"t.{_q(column.name)} >= ? AND t.{_q(column.name)} < ?")
            binds.extend([_sql.wall(within.start, column), _sql.wall(within.end, column)])
        if matching is not None:
            if not len(matching):
                return 0  # no row matches none
            self._stage(_MATCH, _sql.distinct(matching))
            conditions.append(f"EXISTS (SELECT 1 FROM {_MATCH} AS m WHERE {' AND '.join(f't.{_q(name)} = m.{_q(name)}' for name in matching.column_names)})")
            try:
                where = f" WHERE {' AND '.join(conditions)}"
                return _execute(self.connection, f"DELETE t FROM {self.name} AS t{where}", binds)
            finally:
                _sql.quietly(f"drop temporary table {_MATCH}", lambda: _execute(self.connection, f"DROP TABLE {_MATCH}"), table=self.name)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        return _execute(self.connection, f"DELETE t FROM {self.name} AS t{where}", binds)

    def upsert(self, rows: pa.Table) -> int:
        key = _sql.require_key(self.name, self.key, "upsert")
        if not len(rows):
            return 0
        self._stage(_STAGE, rows)
        try:
            on = _matching(key)
            values = [name for name in rows.column_names if name not in key]
            updated = 0
            if values:  # every column is the key: a row the table has is upserted already, and only the missing insert
                updated = _execute(self.connection, f"UPDATE t SET {', '.join(f't.{_q(name)} = s.{_q(name)}' for name in values)} FROM {self.name} AS t INNER JOIN {_STAGE} AS s ON {on}")
            inserted = self._insert_missing(rows.column_names, on)
        finally:
            _sql.quietly(f"drop temporary table {_STAGE}", lambda: _execute(self.connection, f"DROP TABLE {_STAGE}"), table=self.name)
        if values:
            _sql.check_count(f"the upsert into {self.name}", len(rows), updated + inserted)
        return len(rows) if not values else updated + inserted

    def insert_new(self, rows: pa.Table) -> int:
        key = _sql.require_key(self.name, self.key, "insert_new")
        if not len(rows):
            return 0
        self._stage(_STAGE, rows)
        try:
            return self._insert_missing(rows.column_names, _matching(key))
        finally:
            _sql.quietly(f"drop temporary table {_STAGE}", lambda: _execute(self.connection, f"DROP TABLE {_STAGE}"), table=self.name)

    def insert(self, rows: pa.Table) -> int:
        if not len(rows):
            return 0
        inserted = self._insert(self.name, rows)
        _sql.check_count(f"the insert into {self.name}", len(rows), inserted)
        return inserted

    def _insert(self, into: str, rows: pa.Table) -> int:
        """Insert `rows`, typed as `self.row` declares, into `into`, slicing Arrow chunks before Python conversion."""
        found = _sql.declared(self.row, rows.column_names)
        statement = f"INSERT INTO {into} ({', '.join(_q(column.name) for column in found)}) VALUES ({', '.join('?' * len(found))})"
        kinds = [_sql.kind_of(column) for column in found]
        written = 0
        with closing(self.connection.cursor()) as cursor:
            for chunk in _sql.arrow_slices(rows):
                _, values = _sql.for_binding(chunk, self.row)
                written += send(cursor, kinds, statement, values)
        return written

    def _stage(self, stage: str, rows: pa.Table) -> None:
        """Stage `rows` in the `#temp` table `stage`, shaped from this table, and counted by the server: the stage is
        this session's alone, so its count is exactly the rows staged, as a batch's rowcount, which counts only the
        last of rows run one by one, is not."""
        _execute(self.connection, f"SELECT TOP 0 {', '.join(map(_q, rows.column_names))} INTO {stage} FROM {self.name}")
        try:
            self._insert(stage, rows)
            with closing(self.connection.cursor()) as cursor:
                cursor.execute(f"SELECT COUNT_BIG(*) FROM {stage}")
                counted = cursor.fetchone()
            staged = int(str(next(iter(counted), 0))) if isinstance(counted, Iterable) else 0
            _sql.check_count(f"staging for {self.name}", len(rows), staged)
        except BaseException:
            _sql.quietly(f"drop temporary table {stage}", lambda: _execute(self.connection, f"DROP TABLE {stage}"), table=self.name)
            raise

    def _insert_missing(self, names: Sequence[str], on: str) -> int:
        listed = ", ".join(map(_q, names))
        selected = ", ".join(f"s.{_q(name)}" for name in names)
        return _execute(
            self.connection, f"INSERT INTO {self.name} ({listed}) SELECT {selected} FROM {_STAGE} AS s WHERE NOT EXISTS (SELECT 1 FROM {self.name} AS t WITH (UPDLOCK, HOLDLOCK) WHERE {on})"
        )


def _q(name: str) -> str:
    return quoted(name, "mssql")


def _matching(key: Sequence[str]) -> str:
    """The condition that a table row `t` and a staged row `s` share a key."""
    return " AND ".join(f"t.{_q(name)} = s.{_q(name)}" for name in key)


def _column(row: Sequence[object]) -> DestColumn:
    name, type_name, max_length, precision, scale, nullable, identity, computed, default = row
    kind = str(type_name).upper()
    length = int(str(max_length))
    text = kind in {"CHAR", "VARCHAR", "NCHAR", "NVARCHAR", "TEXT", "NTEXT"}
    numeric = kind in {"DECIMAL", "NUMERIC"}
    return DestColumn(
        name=str(name).lower(),
        type=kind,
        length=None if not text or length == -1 or kind in {"TEXT", "NTEXT"} else length // 2 if kind in {"NCHAR", "NVARCHAR"} else length,
        precision=int(str(precision)) if numeric else None,
        scale=int(str(scale)) if numeric else None,
        nullable=bool(nullable),
        generated=bool(identity) or bool(computed) or kind in {"TIMESTAMP", "ROWVERSION"},
        defaulted=int(str(default)) != 0,
    )


_LAST_BMP = "\uffff"
"""The last character UTF-16 holds in one unit."""
INLINE_UNITS = 4_000
"""The longest string, in UTF-16 units, that binds as `nvarchar(n)`. A longer one binds only as `nvarchar(max)`, whose
value mssql-python streams: an `executemany` holding one runs each row by itself, and counts only the last."""
_TEXT: frozenset[Kind] = frozenset({"str", "decimal"})
"""The kinds a statement binds as text: a string as itself, and a decimal as its digits."""
_NVARCHAR = int(mssql_python.SQL_WVARCHAR)
_BINDS: dict[Kind, tuple[int, int, int]] = {
    "int": (int(mssql_python.SQL_BIGINT), 19, 0),
    "float": (int(mssql_python.SQL_DOUBLE), 15, 0),
    "bool": (int(mssql_python.SQL_BIT), 1, 0),
    "date": (int(mssql_python.SQL_DATE), 10, 0),
    "datetime": (int(mssql_python.SQL_TIMESTAMP), 26, 6),  # naive, to the microsecond, as `_sql.for_binding` leaves it
}
"""How a statement binds each kind but a string and a decimal, whose sizes are their own."""


def send(cursor: Cursor, kinds: Sequence[Kind], statement: str, rows: Sequence[tuple[object, ...]]) -> int:
    """Run the `INSERT` `statement` for `rows`, in their order, every column's type given (`_sizes`), and the rows its
    statements counted: each run of rows whose strings all bind as `nvarchar(n)` as one `executemany`, and each row
    holding a string longer than `INLINE_UNITS` as a statement of its own."""
    texts = [index for index, kind in enumerate(kinds) if kind in _TEXT]
    bound = [_as_bound(row, kinds) for row in rows] if "decimal" in kinds else rows
    units = [[_utf16_units(row[index]) for index in texts] for row in bound] if texts else [[]] * len(bound)
    written = 0
    for start, end, alone in _runs([any(found > INLINE_UNITS for found in lengths) for lengths in units]):
        if alone:
            for row, lengths in zip(bound[start:end], units[start:end], strict=True):
                cursor.setinputsizes(_sizes(kinds, texts, lengths))
                cursor.execute(statement, row)
                written += max(cursor.rowcount, 0)
        else:
            longest = [max(column) for column in zip(*units[start:end], strict=True)] if texts else []
            cursor.setinputsizes(_sizes(kinds, texts, longest))
            cursor.executemany(statement, bound[start:end])
            written += max(cursor.rowcount, 0)
    return written


def _as_bound(row: tuple[object, ...], kinds: Sequence[Kind]) -> tuple[object, ...]:
    """A row as it binds: each decimal as its digits, never in exponent notation, which SQL Server cannot convert."""
    return tuple(format(value, "f") if kind == "decimal" and isinstance(value, Decimal) else value for value, kind in zip(row, kinds, strict=True))


def _utf16_units(value: object) -> int:
    """A string's length in UTF-16 units, as `nvarchar` measures it: a character beyond the Basic Multilingual Plane
    takes two. Zero for anything else, a null among them."""
    if not isinstance(value, str):
        return 0
    if value.isascii() or max(value) <= _LAST_BMP:  # C speed: one unit a character, the common case
        return len(value)
    return len(value.encode("utf-16-le", "surrogatepass")) // 2  # a lone surrogate is one unit, as SQL Server counts it


def _runs(long: Sequence[bool]) -> Iterator[tuple[int, int, bool]]:
    """Each run of rows alike, long or not, as its first row, the row after its last, and whether its rows are long."""
    edges = [0, *(index for index in range(1, len(long)) if long[index] != long[index - 1]), len(long)]
    for start, end in itertools.pairwise(edges):
        if end > start:
            yield start, end, long[start]


def _sizes(kinds: Sequence[Kind], texts: Sequence[int], longest: Sequence[int]) -> list[int | tuple[int, ...]]:
    """Each column's SQL type, size and decimal digits, as a statement binds them: a string as `nvarchar`, sized to the
    longest of it the statement binds, in UTF-16 units, or `nvarchar(max)` past `INLINE_UNITS`; a decimal as `varchar`,
    sized to its longest text; and every other kind as `_BINDS` says."""
    lengths = dict(zip(texts, longest, strict=True))
    sizes: list[int | tuple[int, ...]] = []
    for index, kind in enumerate(kinds):
        if kind == "str":
            units = lengths[index]
            sizes.append((_NVARCHAR, 0, 0) if units > INLINE_UNITS else (_NVARCHAR, max(units, 1), 0))
        elif kind == "decimal":
            sizes.append((int(mssql_python.SQL_VARCHAR), max(lengths[index], 1), 0))
        else:
            sizes.append(_BINDS[kind])
    return sizes


@contextmanager
def open_database(config: MssqlConfig, *, write_config: MssqlConfig | None = None, environ: Mapping[str, str] | None = None) -> Generator[MssqlDatabase]:
    """A SQL Server database, as `config` names it: a `Source` and a `Destination`. Opening it connects to nothing;
    each fetch, read-only transaction and write opens its own connection, and closes it."""
    yield MssqlDatabase(config, write_config, environ=environ)
