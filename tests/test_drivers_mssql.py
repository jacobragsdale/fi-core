"""`fi_core.drivers.mssql` against an in-memory fake of mssql-python's connection: no database, no patching. The fake
records every statement, its binds and input sizes, and answers queries from Arrow tables it is given."""

import logging
import pickle
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, override

import mssql_python
import pyarrow as pa
import pytest

from fi_core.data import Dataset, FileQuery, MaxLength, Precision, Row, Zone, conform
from fi_core.data.loader import Loader, Policy
from fi_core.data.source import Source, TooManyRowsError, Transient
from fi_core.data.table import Destination, Within
from fi_core.drivers import _sql
from fi_core.drivers.mssql import INLINE_UNITS, MssqlConfig, MssqlDatabase, MssqlTable, MssqlTransaction, MssqlWriter, binds_named, fetches_char_as_utf8, open_database, send, transient
from fi_core.errors import RunError

# The fake


@dataclass
class Reader:
    table: pa.Table
    closed: bool = False

    @property
    def schema(self) -> pa.Schema:
        return self.table.schema

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        yield from self.table.to_batches(max_chunksize=2)

    def close(self) -> None:
        self.closed = True


@dataclass
class Server:
    """What a fake connection's statements did, and what they answer."""

    results: list[pa.Table] = field(default_factory=list)
    """Each query's rows, in order."""
    counted: list[int] = field(default_factory=list)
    """Each `COUNT_BIG(*)`'s answer, in order."""
    described: list[tuple[object, ...]] = field(default_factory=list)
    touched: dict[str, int] = field(default_factory=dict)
    """Rows a statement touches, by how it begins; a single `execute` touches one otherwise."""
    fails: dict[str, BaseException] = field(default_factory=dict)
    """An error a statement raises, by a text it holds."""
    log: list[tuple[str, object]] = field(default_factory=list)
    sizes: list[list[int | tuple[int, ...]]] = field(default_factory=list)
    readers: list[Reader] = field(default_factory=list)
    connects: list[tuple[MssqlConfig, bool]] = field(default_factory=list)
    timeouts: list[int] = field(default_factory=list)
    """The connection's statement timeout as each statement ran."""
    connect_fails: BaseException | None = None
    rollback_fails: BaseException | None = None
    short: int = 0
    """Rows each batch counts short of what it was given."""
    committed: bool = False
    rolled_back: bool = False
    closed: int = 0

    def statements(self) -> list[str]:
        return [statement for statement, _ in self.log]

    def connect(self, config: MssqlConfig, /, *, autocommit: bool) -> Connection:
        self.connects.append((config, autocommit))
        if self.connect_fails is not None:
            raise self.connect_fails
        return Connection(self)


@dataclass
class Cursor:
    server: Server
    rowcount: int = -1
    connection: Connection | None = None

    def execute(self, statement: str, /, *parameters: object) -> object:
        self.server.log.append((statement, parameters[0] if parameters else None))
        if self.connection is not None:
            self.server.timeouts.append(self.connection.timeout)
        for text, error in self.server.fails.items():
            if text in statement:
                raise error
        self.rowcount = next((count for start, count in self.server.touched.items() if statement.startswith(start)), 1)
        return self

    def executemany(self, statement: str, rows: Sequence[Sequence[object]], /) -> None:
        self.server.log.append((statement, list(rows)))
        self.rowcount = len(rows) - self.server.short

    def setinputsizes(self, sizes: Sequence[int | tuple[int, ...]], /) -> None:
        self.server.sizes.append(list(sizes))

    def arrow_reader(self, batch_size: int = 8192) -> Reader:
        assert batch_size == _sql.FETCH_ROWS
        reader = Reader(self.server.results.pop(0))
        self.server.readers.append(reader)
        return reader

    def fetchone(self) -> object:
        return (self.server.counted.pop(0),)

    def fetchall(self) -> Sequence[Iterable[object]]:
        return self.server.described

    def close(self) -> None:
        pass


@dataclass
class Connection:
    server: Server
    timeout: int = 120

    def cursor(self) -> Cursor:
        return Cursor(self.server, connection=self)

    def commit(self) -> None:
        self.server.committed = True

    def rollback(self) -> None:
        self.server.rolled_back = True
        if self.server.rollback_fails is not None:
            raise self.server.rollback_fails

    def close(self) -> None:
        self.server.closed += 1


def config(**fields: object) -> MssqlConfig:
    return MssqlConfig.model_validate({"kind": "mssql", "server": "sql.contoso.com", "database": "warehouse", "auth": "sql", "user": "reader", "password": "r3ad"} | fields)


def database(server: Server, **fields: object) -> MssqlDatabase:
    return MssqlDatabase(config(**fields), connect=server.connect)


def wall(year: int, month: int, day: int, hour: int = 0) -> datetime:
    """A naive wall time, as SQL Server keeps a datetime and binds one."""
    return datetime(year, month, day, hour)  # noqa: DTZ001 -- naive on purpose


def dead() -> mssql_python.OperationalError:
    return mssql_python.OperationalError("Communication link failure", "", sqlstate="08S01")


class Price(Row):
    day: date
    security_id: Annotated[str, MaxLength(12)]
    price: Annotated[Decimal, Precision(18, 4)]
    side: Literal["bid", "ask"]
    stamped: Annotated[datetime, Zone("America/New_York")]
    note: str | None


def prices(*records: dict[str, object]) -> pa.Table:
    base = {"day": date(2026, 1, 2), "security_id": "XS1", "price": Decimal("101.5"), "side": "bid", "stamped": datetime(2026, 1, 2, 15, tzinfo=UTC), "note": None}
    table, _ = conform(pa.Table.from_pylist([base | record for record in records]), Price, name="prices", key=("day", "security_id"))
    return table


def table(server: Server, key: tuple[str, ...] = ("day", "security_id")) -> MssqlTable:
    return MssqlWriter(Connection(server), 1_000).table("dbo.prices", Price, key)


# Logins


def test_structured_fields_become_one_connection_string_and_the_write_table_stays_as_written() -> None:
    found = config(write={"user": "writer", "password": "${CONTOSO_WRITE_PWD}"})  # an unset variable: reading never needs it

    text = found.connection_string.get_secret_value()
    assert "sql.contoso.com" in text
    assert "reader" in text
    assert found.write == {"user": "writer", "password": "${CONTOSO_WRITE_PWD}"}
    assert "r3ad" not in repr(found)


def test_a_connection_string_and_structured_fields_together_are_refused() -> None:
    with pytest.raises(ValueError, match="both connection_string"):
        MssqlConfig.model_validate({"kind": "mssql", "connection_string": "Server=x;Database=y", "server": "x"})


def test_the_write_login_inherits_where_the_database_is_and_never_who_logs_in() -> None:
    found = config(write={"user": "writer", "password": "${CONTOSO_WRITE_PWD}", "ledger": "etl.publishes"})

    login = found.write_login({"CONTOSO_WRITE_PWD": "wr1te"})

    text = login.connection_string.get_secret_value()
    assert "sql.contoso.com" in text
    assert "warehouse" in text
    assert "writer" in text
    assert "wr1te" in text
    assert "reader" not in text
    assert "r3ad" not in text
    assert login.write is None


def test_the_write_login_names_each_variable_it_lacks() -> None:
    with pytest.raises(LookupError, match=r"\$\{CONTOSO_WRITE_PWD\}"):
        config(write={"user": "writer", "password": "${CONTOSO_WRITE_PWD}"}).write_login({})


@pytest.mark.parametrize("write", [None, {"ledger": "etl.publishes"}])
def test_without_a_write_login_the_database_login_writes(write: dict[str, object] | None) -> None:
    found = config(write=write)
    assert found.write_login({}) is found


def test_a_config_pickles_with_what_its_write_login_inherits() -> None:
    found = pickle.loads(pickle.dumps(config(write={"user": "writer", "password": "w"})))  # noqa: S301 -- our own bytes
    assert "sql.contoso.com" in found.write_login({}).connection_string.get_secret_value()


@pytest.mark.parametrize(("platform", "encoding", "expected"), [("linux", "UTF-8", True), ("linux", "ANSI_X3.4-1968", True), ("linux", "ISO-8859-1", False), ("win32", "utf-8", False)])
def test_char_data_is_fetched_as_utf8_only_where_that_is_exact(platform: str, encoding: str, expected: bool) -> None:  # noqa: FBT001 -- a parameter of the case
    assert fetches_char_as_utf8(platform, encoding) is expected


# Binds


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT * FROM t WHERE d = %(as_of_date)s AND p IN (SELECT value FROM OPENJSON(%(portfolios)s))", {"as_of_date", "portfolios"}),
        ("SELECT '%(not_a_bind)s' AS x -- %(nor_this)s\nFROM t /* %(nor)s */ WHERE d = %(day)s", {"day"}),
        ("SELECT 1", set()),
    ],
)
def test_binds_named_finds_the_binds_a_statement_names_outside_literals_and_comments(sql: str, expected: set[str]) -> None:
    assert binds_named(sql, "mssql") == expected


def test_a_fetch_sends_only_the_binds_it_names_and_a_tuple_as_one_json_array() -> None:
    server = Server(results=[pa.table({"N": [1]})])

    database(server).fetch("SELECT n FROM t WHERE p IN (SELECT value FROM OPENJSON(%(portfolios)s))", {"portfolios": ("P1", "P2"), "as_of_date": date(2026, 1, 2)})

    assert server.log[0][1] == {"portfolios": '["P1", "P2"]'}


def test_a_fetch_that_names_a_bind_the_load_lacks_fails_before_it_connects() -> None:
    server = Server()

    with pytest.raises(ValueError, match="binds as_of_date, which this load does not give"):
        database(server).fetch("SELECT 1 WHERE d = %(as_of_date)s", {})

    assert server.connects == []


def test_a_query_ending_in_sql_is_a_file(tmp_path: Path) -> None:
    query = tmp_path / "prices.sql"
    query.write_text("SELECT 1 AS n", encoding="utf-8")
    server = Server(results=[pa.table({"n": [1]})])

    database(server).fetch(str(query), {})

    assert server.statements() == ["SELECT 1 AS n"]


# Reads


def test_a_fetch_reads_arrow_with_lower_case_names_on_a_connection_of_its_own() -> None:
    server = Server(results=[pa.table({"Security_ID": ["XS1", "XS2", "XS3"]})])

    found = database(server).fetch("SELECT Security_ID FROM t", {})

    assert found.column_names == ["security_id"]
    assert found.num_rows == 3
    assert server.connects[0][1] is True  # autocommit: a fetch begins no transaction
    assert server.closed == 1
    assert server.readers[0].closed


def test_an_empty_result_keeps_its_columns() -> None:
    server = Server(results=[pa.table({"N": pa.array([], pa.int64())})])
    assert database(server).fetch("SELECT n FROM t", {}).schema == pa.schema([("n", pa.int64())])


def test_more_rows_than_max_rows_fail_and_the_reader_is_closed() -> None:
    server = Server(results=[pa.table({"n": list(range(5))})])

    with pytest.raises(TooManyRowsError, match="more than 3 rows"):
        database(server, max_rows=3).fetch("SELECT n FROM t", {})

    assert server.readers[0].closed


def test_a_dataset_limit_replaces_the_databases() -> None:
    limited = database(Server()).limited(timeout_s=None, max_rows=7)
    assert (limited.config.max_rows, limited.config.timeout_s) == (7, 120.0)


def test_a_snapshot_read_sets_its_level_then_begins_and_ends_with_a_rollback_statement() -> None:
    server = Server(results=[pa.table({"n": [1]}), pa.table({"n": [2]}), pa.table({"n": [3]})])

    with database(server, isolation="snapshot").read_only() as transaction, transaction.read_only() as same:
        transaction.fetch("SELECT 1", {})
        same.limited(timeout_s=4.2, max_rows=10).fetch("SELECT 2", {})
        transaction.fetch("SELECT 3", {})

    assert isinstance(transaction, MssqlTransaction)
    assert server.statements() == ["SET TRANSACTION ISOLATION LEVEL SNAPSHOT", "BEGIN TRANSACTION", "SELECT 1", "SELECT 2", "SELECT 3", "IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION"]
    # a dataset's own deadline holds for its statement alone: the shared connection's is restored after it
    assert server.timeouts == [120, 120, 120, 5, 120, 120]
    assert len(server.connects) == 1


@pytest.mark.parametrize("isolation", ["read_committed", "none"])
def test_a_read_committed_or_synapse_read_holds_no_connection_and_begins_no_transaction(isolation: str) -> None:
    server = Server(results=[pa.table({"n": [1]}), pa.table({"n": [2]})])
    source = database(server, isolation=isolation)

    with source.read_only() as reads:
        assert reads is source  # its fetches open their own connections, and run at once
        reads.fetch("SELECT 1", {})
        reads.limited(timeout_s=5, max_rows=10).fetch("SELECT 2", {})

    assert server.statements() == ["SELECT 1", "SELECT 2"]
    assert len(server.connects) == 2
    assert server.closed == 2


def test_a_rollback_on_a_dead_connection_never_hides_the_querys_error(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(fails={"ROLLBACK": dead()})

    own = LookupError("the query's own error")

    with pytest.raises(LookupError, match="the query's own error"), database(server).read_only():
        raise own

    assert "could not roll back a read-only transaction" in caplog.text
    assert server.closed == 1


# Failures


@pytest.mark.parametrize(
    "error",
    [
        dead(),
        mssql_python.OperationalError("Query timeout expired", "", sqlstate="HYT00"),
        mssql_python.OperationalError("Operation canceled", "", sqlstate="HY008"),
        mssql_python.DatabaseError("chosen as the deadlock victim", "", sqlstate="40001", native_error=1205),
        mssql_python.OperationalError("Communication link failure", ""),  # no SQLSTATE: the phrase says it
        TimeoutError("timed out"),
    ],
    ids=["dropped", "timeout", "cancelled", "deadlock", "phrase", "python-timeout"],
)
def test_a_timeout_a_dropped_connection_or_a_deadlock_is_transient(error: BaseException) -> None:
    assert transient(error)


@pytest.mark.parametrize(
    "error",
    [mssql_python.ProgrammingError("Invalid column name 'timeout'", "", sqlstate="42S22"), mssql_python.OperationalError("Login failed for user", "", sqlstate="28000"), ValueError("timeout")],
    ids=["bad-sql", "login", "not-a-driver-error"],
)
def test_an_error_a_retry_cannot_fix_is_not_transient(error: BaseException) -> None:
    assert not transient(error)


def test_a_transient_failure_of_a_query_raises_transient_from_the_driver_error() -> None:
    server = Server(fails={"SELECT": dead()})

    with pytest.raises(Transient, match="SELECT n FROM t failed") as raised:
        database(server).fetch("SELECT n FROM t", {})

    assert isinstance(raised.value.__cause__, mssql_python.OperationalError)


def test_a_login_refused_is_raised_as_itself_naming_the_server_and_never_the_password() -> None:
    server = Server(connect_fails=mssql_python.OperationalError("Login failed for user", "", sqlstate="28000"))

    with pytest.raises(mssql_python.OperationalError) as raised:
        database(server).fetch("SELECT 1", {})

    assert raised.value.__notes__ == ["while connecting to SQL Server sql.contoso.com, database warehouse"]


def test_the_loader_alone_retries_a_transient_failure() -> None:
    class Item(Row):
        n: int

    server = Server(results=[pa.table({"N": [1, 2]})], fails={})
    source = database(server)
    attempts: list[int] = []

    def connect(config: MssqlConfig, /, *, autocommit: bool) -> Connection:
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise dead()
        return server.connect(config, autocommit=autocommit)

    loader = Loader({"warehouse": MssqlDatabase(source.config, connect=connect)}, policies={"warehouse": Policy(retries=1)}, sleep=lambda _: None)
    found = loader.load(Dataset("items", Item, source="warehouse", query="SELECT n FROM t"))

    assert found["n"].tolist() == [1, 2]
    assert len(attempts) == 2


def test_a_source_and_a_destination_by_protocol() -> None:
    with open_database(config()) as opened:
        source: Source = opened
        destination: Destination = opened
    assert source is destination


# Writes


def test_a_write_connects_with_autocommit_off_and_commits_only_when_asked() -> None:
    server = Server()

    with database(server).writing() as writer:
        writer.table("dbo.prices", Price, ("day", "security_id")).insert(prices({}))
        writer.commit()

    assert server.connects[0][1] is False
    assert server.committed
    assert not server.rolled_back


def test_an_uncommitted_write_rolls_back_and_a_failed_rollback_never_hides_its_error() -> None:
    server = Server(rollback_fails=dead())
    own = LookupError("the write's own error")

    with pytest.raises(LookupError, match="the write's own error"), database(server).writing():
        raise own

    assert server.rolled_back
    assert server.closed == 1


def test_a_write_connects_with_its_own_login() -> None:
    server = Server()
    writer_login = config(user="writer", password="w")  # noqa: S106 -- a fake login

    with MssqlDatabase(config(), writer_login, connect=server.connect).writing():
        pass

    assert server.connects[0][0] is writer_login
    assert server.rolled_back


def test_a_write_resolves_its_login_from_the_databases_environ() -> None:
    server = Server()
    login = config(write={"user": "${CONTOSO_WRITER}", "password": "${CONTOSO_WRITER_PASSWORD}"})

    with MssqlDatabase(login, connect=server.connect, environ={"CONTOSO_WRITER": "writer", "CONTOSO_WRITER_PASSWORD": "w"}).writing():
        pass

    assert "UID=writer" in server.connects[0][0].connection_string.get_secret_value()


def test_a_table_name_that_is_not_an_identifier_is_refused() -> None:
    with pytest.raises(ValueError, match="not a table name"):
        MssqlWriter(Connection(Server()), 10).table("prices; DROP TABLE x", Price)


def test_every_column_binds_its_type_and_a_long_string_binds_alone() -> None:
    server = Server()
    long = "x" * (INLINE_UNITS + 1)
    rows: list[tuple[object, ...]] = [
        ("日本", Decimal("1E+3"), 1, 1.5, True, date(2026, 11, 5)),
        ("😀", Decimal("12.3400"), 2, 2.5, False, date(2026, 11, 6)),
        (long, Decimal(-1), 3, None, None, None),
        ("ascii", None, None, None, None, None),
    ]

    written = send(Cursor(server), ["str", "decimal", "int", "float", "bool", "date"], "INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", rows)

    nvarchar, varchar = int(mssql_python.SQL_WVARCHAR), int(mssql_python.SQL_VARCHAR)
    first, alone, last = server.sizes
    assert first[:2] == [(nvarchar, 2, 0), (varchar, 7, 0)]  # 😀 is two UTF-16 units; 12.3400 is the longest text
    assert first[2:] == [(int(mssql_python.SQL_BIGINT), 19, 0), (int(mssql_python.SQL_DOUBLE), 15, 0), (int(mssql_python.SQL_BIT), 1, 0), (int(mssql_python.SQL_DATE), 10, 0)]
    assert alone[0] == (nvarchar, 0, 0)  # nvarchar(max)
    assert last[0] == (nvarchar, 5, 0)
    assert server.log[0][1] == [("日本", "1000", 1, 1.5, True, date(2026, 11, 5)), ("😀", "12.3400", 2, 2.5, False, date(2026, 11, 6))]
    assert server.log[1][1] == (long, "-1", 3, None, None, None)
    assert written == 2 + 1 + 1


def test_an_insert_binds_instants_as_wall_times_in_their_zone_and_literals_as_text() -> None:
    server = Server()

    assert table(server).insert(prices({"side": "ask"})) == 1

    statement, rows = server.log[0]
    assert statement == "INSERT INTO dbo.prices ([day], [security_id], [price], [side], [stamped], [note]) VALUES (?, ?, ?, ?, ?, ?)"
    assert rows == [(date(2026, 1, 2), "XS1", "101.5000", "ask", wall(2026, 1, 2, 10), None)]  # 15:00 UTC is 10:00 in New York


class Bar(Row):
    date: date
    close: float
    level: int


def test_a_column_named_by_a_keyword_is_quoted_in_every_statement() -> None:
    server = Server(counted=[1], touched={"UPDATE": 1, "INSERT INTO dbo.bars": 0})
    rows, _ = conform(pa.table({"date": [date(2026, 1, 2)], "close": [101.5], "level": [1]}), Bar, name="bars")
    bars = MssqlWriter(Connection(server), 1_000).table("dbo.bars", Bar, ("date",))

    bars.upsert(rows)

    statements = server.statements()
    assert statements[0] == "SELECT TOP 0 [date], [close], [level] INTO #job_stage FROM dbo.bars"
    assert statements[1].startswith("INSERT INTO #job_stage ([date], [close], [level]) VALUES")
    assert statements[3].startswith("UPDATE t SET t.[close] = s.[close], t.[level] = s.[level] FROM dbo.bars AS t INNER JOIN #job_stage AS s ON t.[date] = s.[date]")
    assert statements[4].startswith("INSERT INTO dbo.bars ([date], [close], [level]) SELECT s.[date], s.[close], s.[level] FROM #job_stage")


def test_an_insert_the_server_counts_short_fails() -> None:
    with pytest.raises(RunError, match="wrote 1 rows, and was given 2"):
        table(Server(short=1)).insert(prices({}, {"security_id": "XS2"}))


def test_writes_go_in_chunks_of_write_rows() -> None:
    assert [len(part) for part in _sql.slices(list(range(2 * _sql.WRITE_ROWS + 1)))] == [_sql.WRITE_ROWS, _sql.WRITE_ROWS, 1]


def test_an_upsert_stages_counts_updates_then_inserts_the_missing_keys_under_a_range_lock() -> None:
    server = Server(counted=[2], touched={"UPDATE": 1, "INSERT INTO dbo.prices": 1})

    assert table(server).upsert(prices({}, {"security_id": "XS2"})) == 2

    statements = server.statements()
    assert statements[0] == "SELECT TOP 0 [day], [security_id], [price], [side], [stamped], [note] INTO #job_stage FROM dbo.prices"
    assert statements[1].startswith("INSERT INTO #job_stage (")
    assert statements[2] == "SELECT COUNT_BIG(*) FROM #job_stage"
    assert statements[3].startswith("UPDATE t SET t.[price] = s.[price], t.[side] = s.[side], t.[stamped] = s.[stamped], t.[note] = s.[note] FROM dbo.prices AS t INNER JOIN #job_stage AS s")
    assert "WITH (UPDLOCK, HOLDLOCK) WHERE t.[day] = s.[day] AND t.[security_id] = s.[security_id]" in statements[4]
    assert statements[5] == "DROP TABLE #job_stage"


def test_staging_is_counted_by_the_server_not_the_batches_rowcount() -> None:
    with pytest.raises(RunError, match=r"staging for dbo\.prices wrote 1 rows, and was given 2"):
        table(Server(counted=[1])).upsert(prices({}, {"security_id": "XS2"}))


def test_an_upsert_into_a_table_whose_every_column_is_its_key_counts_every_row() -> None:
    server = Server(counted=[2], touched={"INSERT INTO dbo.prices": 0})  # both rows there already
    rows = prices({}, {"security_id": "XS2"})

    assert table(server, key=tuple(rows.column_names)).upsert(rows) == 2

    assert not any(statement.startswith("UPDATE") for statement in server.statements())


def test_an_insert_of_new_rows_returns_what_the_server_inserted() -> None:
    server = Server(counted=[2], touched={"INSERT INTO dbo.prices": 1})
    assert table(server).insert_new(prices({}, {"security_id": "XS2"})) == 1


@pytest.mark.parametrize("operation", ["upsert", "insert_new"])
def test_matching_by_key_needs_a_key(operation: str) -> None:
    with pytest.raises(ValueError, match=rf"{operation} matches rows by key"):
        getattr(table(Server(), key=()), operation)(prices({}))


def test_a_delete_within_binds_its_bounds_as_wall_times_and_by_values_through_a_stage() -> None:
    server = Server(counted=[1], touched={"DELETE": 4})
    within = Within("stamped", datetime(2026, 1, 2, 5, tzinfo=UTC), datetime(2026, 1, 3, 5, tzinfo=UTC))
    matching = pa.table({"security_id": ["XS1", "XS1"]})  # each value once

    assert table(server).delete(within=within, matching=matching) == 4

    statement, binds = next(item for item in server.log if item[0].startswith("DELETE"))
    assert statement == ("DELETE t FROM dbo.prices AS t WHERE t.[stamped] >= ? AND t.[stamped] < ? AND EXISTS (SELECT 1 FROM #job_match AS m WHERE t.[security_id] = m.[security_id])")
    assert binds == (wall(2026, 1, 2), wall(2026, 1, 3))  # midnight in New York
    assert server.statements()[-1] == "DROP TABLE #job_match"


def test_a_delete_of_everything_and_of_none() -> None:
    server = Server(touched={"DELETE": 9})
    assert table(server).delete() == 9
    assert table(server).delete(matching=pa.table({"security_id": pa.array([], pa.string())})) == 0
    assert server.statements() == ["DELETE t FROM dbo.prices AS t"]


def test_a_naive_bound_is_refused() -> None:
    with pytest.raises(ValueError, match="naive"):
        table(Server()).delete(within=Within("stamped", wall(2026, 1, 2), wall(2026, 1, 3)))


def test_locked_rows_are_read_under_a_range_lock_and_as_the_row() -> None:
    raw = pa.table(
        {
            "DAY": [date(2026, 1, 2)],
            "SECURITY_ID": ["XS1"],
            "PRICE": pa.array([Decimal("101.5")], pa.decimal128(18, 4)),
            "SIDE": ["bid"],
            "STAMPED": pa.array([wall(2026, 1, 2, 10)], pa.timestamp("us")),
            "NOTE": pa.array([None], pa.string()),
        }
    )
    server = Server(results=[raw])

    found = table(server).locked(security_id="XS1", note=None)

    statement, binds = server.log[0]
    assert statement == "SELECT [day], [security_id], [price], [side], [stamped], [note] FROM dbo.prices WITH (UPDLOCK, HOLDLOCK) WHERE [security_id] = ? AND [note] IS NULL"
    assert binds == ("XS1",)
    assert found.to_pylist()[0]["stamped"] == datetime(2026, 1, 2, 15, tzinfo=UTC)


@pytest.mark.parametrize(
    ("described", "expected"),
    [
        (("Name", "nvarchar", 40, 0, 0, True, False, False, 0), ("name", "NVARCHAR", 20, None, None, True, False, False)),
        (("Body", "varchar", -1, 0, 0, False, False, False, 0), ("body", "VARCHAR", None, None, None, False, False, False)),
        (("Amount", "decimal", 9, 18, 4, False, False, False, 7), ("amount", "DECIMAL", None, 18, 4, False, False, True)),
        (("Id", "bigint", 8, 19, 0, False, True, False, 0), ("id", "BIGINT", None, None, None, False, True, False)),
        (("Version", "timestamp", 8, 0, 0, False, False, False, 0), ("version", "TIMESTAMP", None, None, None, False, True, False)),
    ],
    ids=["nvarchar-in-characters", "max", "decimal-defaulted", "identity", "rowversion"],
)
def test_describe_reads_the_catalog(described: tuple[object, ...], expected: tuple[object, ...]) -> None:
    server = Server(described=[described])

    spec = table(server).describe()

    assert spec is not None
    found = next(iter(spec.columns.values()))
    assert (found.name, found.type, found.length, found.precision, found.scale, found.nullable, found.generated, found.defaulted) == expected
    assert server.log[0][1] == ("dbo.prices",)


def test_describe_of_a_table_that_is_not_there_is_none() -> None:
    assert table(Server()).describe() is None


def test_a_transaction_keeps_its_limits_unless_a_dataset_gives_max_rows() -> None:
    server = Server(results=[pa.table({"n": [1]})])
    transaction = MssqlTransaction(Connection(server), 10)
    assert transaction.limited(timeout_s=None, max_rows=None) is transaction
    assert transaction.limited(timeout_s=1, max_rows=None).timeout_s == 1
    assert transaction.fetch("SELECT 1", {}).num_rows == 1


def test_connected_is_logged_without_credentials(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    database(Server(results=[pa.table({"n": [1]})])).fetch("SELECT 1", {})
    assert "r3ad" not in caplog.text


def test_sql_identifier_refuses_three_part_names_and_read_sql_reflects_edits(tmp_path: Path) -> None:
    assert _sql.identifier("prices") == "prices"
    assert _sql.identifier("dbo.prices") == "dbo.prices"
    with pytest.raises(ValueError, match="not a table name"):
        _sql.identifier("db.dbo.prices")

    sql_file = tmp_path / "q.sql"
    sql_file.write_text("SELECT 1", encoding="utf-8")
    assert _sql.statement(str(sql_file)) == "SELECT 1"
    sql_file.write_text("SELECT 2 AS updated", encoding="utf-8")
    assert _sql.statement(str(sql_file)) == "SELECT 2 AS updated"

    with pytest.raises(ValueError, match="Out of range float values"):
        _sql.bound("SELECT %(xs)s", {"xs": (float("nan"),)}, "mssql", what="q")
    dt = datetime(2026, 1, 2, 15, 30, tzinfo=UTC)
    assert _sql.bound("SELECT %(ts)s", {"ts": (dt,)}, "mssql", what="q") == {"ts": '["2026-01-02T15:30:00+00:00"]'}


@pytest.mark.parametrize("native_error", [64, 233, 1205, 10053, 10054, 10060, 10928, 10929, 40197, 40501, 40540, 40613, 49918, 49919, 49920])
def test_azure_sql_native_errors_are_transient(native_error: int) -> None:
    err = mssql_python.DatabaseError("service busy", "", sqlstate="42000", native_error=native_error)
    assert transient(err)


def test_read_only_setup_transient_write_target_logging_and_stage_cleanup(caplog: pytest.LogCaptureFixture) -> None:
    failing_tx = Server(fails={"BEGIN TRANSACTION": dead()})
    with pytest.raises(Transient, match="starting read-only transaction"), database(failing_tx).read_only():
        pass

    write_server = Server(rollback_fails=dead())
    writer_login = config(server="write.contoso.com", database="writer_db", user="writer", password="w")  # noqa: S106 -- fake test login
    own = RuntimeError("boom")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fi_core.drivers"), pytest.raises(RuntimeError, match="boom"), MssqlDatabase(config(), writer_login, connect=write_server.connect).writing():
        raise own
    connected = next(r for r in caplog.records if r.getMessage() == "connected")
    rollback = next(r for r in caplog.records if "roll back an uncommitted write" in r.getMessage())
    assert vars(connected)["target"] == "write.contoso.com, database writer_db"
    assert vars(rollback)["target"] == "write.contoso.com, database writer_db"

    # Stage table is dropped in finally even when UPDATE fails
    fail_update = Server(counted=[1], fails={"UPDATE t SET": RuntimeError("constraint")})
    with pytest.raises(RuntimeError, match="constraint"):
        table(fail_update).upsert(prices({}))
    assert fail_update.statements()[-1] == "DROP TABLE #job_stage"

    # Arrow slices chunk before binding
    chunks = list(_sql.arrow_slices(prices({}, {"security_id": "XS2"}), size=1))
    assert [chunk.num_rows for chunk in chunks] == [1, 1]


def test_send_sizes_strings_in_utf16_units_whatever_their_characters() -> None:
    server = Server()
    cursor = Connection(server).cursor()
    astral = "😀" * (INLINE_UNITS // 2)  # 4,000 units: the longest that binds inline
    rows = [("plain",), ("é日本",), ("a😀b",), (None,), ("\ud800",), (astral,), (astral + "x",)]

    assert send(cursor, ["str"], "INSERT INTO t (s) VALUES (?)", rows) == len(rows)

    nvarchar = int(mssql_python.SQL_WVARCHAR)
    assert server.sizes == [[(nvarchar, INLINE_UNITS, 0)], [(nvarchar, 0, 0)]]  # one batch, then the long row alone
    assert server.log[0][1] == rows[:6]


def test_a_sql_source_refuses_a_file_query() -> None:
    server = Server()
    with pytest.raises(TypeError, match="a SQL source reads SQL, not FileQuery"):
        database(server).fetch(FileQuery("prices.csv"), {})
    assert server.connects == []


def test_stage_count_accepts_non_sequence_iterable_driver_row() -> None:
    """`mssql_python.row.Row` is iterable and indexable, not a `collections.abc.Sequence`."""

    class DriverRow:
        def __init__(self, value: int) -> None:
            self._value = value

        def __iter__(self) -> Iterator[object]:
            yield self._value

    class DriverCursor(Cursor):
        @override
        def fetchone(self) -> object:
            return DriverRow(self.server.counted.pop(0))

    class DriverConnection(Connection):
        @override
        def cursor(self) -> Cursor:
            return DriverCursor(self.server, connection=self)

    assert not isinstance(DriverRow(1), Sequence)
    server = Server(counted=[1], touched={"UPDATE": 1, "INSERT INTO dbo.prices": 0})
    tbl = MssqlWriter(DriverConnection(server), 10).table("dbo.prices", Price, ("day", "security_id"))
    assert tbl.upsert(prices({})) == 1
