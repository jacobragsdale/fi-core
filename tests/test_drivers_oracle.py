"""`fi_core.drivers.oracle` against an in-memory fake of python-oracledb's connection: no database, no patching. The
fake records every statement, its binds and input sizes, and answers queries from Arrow tables it is given."""

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal, override

import oracledb
import pyarrow as pa
import pytest

from fi_core.data import MaxLength, Precision, Row, Zone, check_values, conform
from fi_core.data.source import Source, Transient
from fi_core.data.table import DestColumn, Destination, TableSpec, Within
from fi_core.drivers import _sql
from fi_core.drivers.oracle import VARCHAR2_BYTES, OracleClient, OracleConfig, OracleDatabase, OracleTable, OracleTransaction, OracleWriter, binds_named, connect_to, open_database, transient
from fi_core.errors import InvalidData, RunError

# The fake


@dataclass(frozen=True)
class Info:
    """A column as python-oracledb describes it."""

    name: str
    type_code: object
    precision: int | None = None
    scale: int | None = None


@dataclass
class Lob:
    data: str
    closed: bool = field(default=False, compare=False)

    def close(self) -> None:
        self.closed = True


@dataclass
class Server:
    """What a fake connection's statements did, and what they answer."""

    frames: list[list[pa.Table]] = field(default_factory=list)
    """Each query's batches, in order."""
    description: list[Info] = field(default_factory=list)
    described: list[tuple[object, ...]] = field(default_factory=list)
    """What `all_tab_cols` answers."""
    touched: dict[str, int] = field(default_factory=dict)
    """Rows a statement touches, by how it begins; a batch of rows touches one each otherwise."""
    fails: dict[str, BaseException] = field(default_factory=dict)
    rollback_fails: BaseException | None = None
    log: list[tuple[str, object]] = field(default_factory=list)
    sizes: list[tuple[object, ...]] = field(default_factory=list)
    batches: list[list[tuple[object, ...]]] = field(default_factory=list)
    connects: list[OracleConfig] = field(default_factory=list)
    call_timeouts: list[int] = field(default_factory=list)
    """The connection's call timeout as each query ran."""
    committed: bool = False
    rolled_back: bool = False
    closed: int = 0

    def statements(self) -> list[str]:
        return [statement for statement, _ in self.log]

    def connect(self, config: OracleConfig) -> Connection:
        self.connects.append(config)
        return Connection(self)

    def _fail(self, statement: str) -> None:
        for text, error in self.fails.items():
            if text in statement:
                raise error


@dataclass
class Cursor:
    server: Server
    rowcount: int = 0

    @property
    def description(self) -> list[Info]:
        return self.server.description

    def execute(self, statement: str, parameters: list[object] | dict[str, object] | None = None, /) -> object:
        self.server.log.append((statement, parameters))
        self.server._fail(statement)  # noqa: SLF001 -- the fake's own
        self.rowcount = next((count for start, count in self.server.touched.items() if statement.startswith(start)), 0)
        return self

    def executemany(self, statement: str, rows: list[tuple[object, ...]], /) -> None:
        self.server.log.append((statement, rows))
        self.server.batches.append(rows)
        self.rowcount = next((count for start, count in self.server.touched.items() if statement.startswith(start)), len(rows))

    def setinputsizes(self, *sizes: object) -> object:
        self.server.sizes.append(sizes)
        return list(sizes)

    def fetchall(self) -> list[tuple[object, ...]]:
        return self.server.described

    def close(self) -> None:
        pass


@dataclass
class Connection:
    server: Server
    call_timeout: int = 0

    def cursor(self) -> Cursor:
        return Cursor(self.server)

    def commit(self) -> None:
        self.server.committed = True

    def rollback(self) -> None:
        self.server.rolled_back = True
        if self.server.rollback_fails is not None:
            raise self.server.rollback_fails

    def close(self) -> None:
        self.server.closed += 1

    def createlob(self, lob_type: oracledb.DbType, data: str, /) -> object:
        assert lob_type is oracledb.DB_TYPE_CLOB
        return Lob(data)

    def fetch_df_batches(self, statement: str, parameters: list[object] | dict[str, object] | None = None, size: int | None = None, *, fetch_decimals: bool | None = None) -> Iterator[pa.Table]:
        assert (size, fetch_decimals) == (10_000, True)
        self.server.log.append((statement, parameters))
        self.server.call_timeouts.append(self.call_timeout)
        self.server._fail(statement)  # noqa: SLF001 -- the fake's own
        yield from self.server.frames.pop(0)


def config(**fields: object) -> OracleConfig:
    return OracleConfig.model_validate({"kind": "oracle", "dsn": "db.contoso.com/WH", "user": "reader", "password": "r3ad"} | fields)


def database(server: Server, **fields: object) -> OracleDatabase:
    return OracleDatabase(config(**fields), connect=server.connect)


def error(message: str) -> oracledb.DatabaseError:
    return oracledb.DatabaseError(message)


def wall(year: int, month: int, day: int, hour: int = 0) -> datetime:
    """A naive wall time, as Oracle keeps a `DATE` or `TIMESTAMP` and binds one."""
    return datetime(year, month, day, hour)  # noqa: DTZ001 -- naive on purpose


class Price(Row):
    day: date
    security_id: Annotated[str, MaxLength(12)]
    price: Annotated[Decimal, Precision(18, 4)]
    side: Literal["bid", "ask"]
    stamped: Annotated[datetime, Zone("Europe/London")]
    active: bool
    note: str | None


def prices(*records: dict[str, object]) -> pa.Table:
    base = {"day": date(2026, 7, 2), "security_id": "XS1", "price": Decimal("101.5"), "side": "bid", "stamped": datetime(2026, 7, 2, 15, tzinfo=UTC), "active": True, "note": None}
    table, _ = conform(pa.Table.from_pylist([base | record for record in records]), Price, name="prices", key=("day", "security_id"))
    return table


def catalog(name: str, data_type: str, *, precision: int | None = None, scale: int | None = None, char_length: int = 0, data_length: int = 0, char_used: str | None = None) -> tuple[object, ...]:
    """A row of `all_tab_cols`."""
    return (name.upper(), data_type, char_length, precision, scale, "Y", None, "NO", "NO", data_length, char_used)


def table(server: Server, key: tuple[str, ...] = ("day", "security_id")) -> OracleTable:
    return OracleWriter(Connection(server), 1_000).table("wh.prices", Price, key)


# Logins


def test_the_write_table_stays_as_written_until_a_write_begins() -> None:
    found = config(write={"user": "writer", "password": "${CONTOSO_WRITE_PWD}", "ledger": "wh.publishes"})

    login = found.write_login({"CONTOSO_WRITE_PWD": "wr1te"})

    assert found.write == {"user": "writer", "password": "${CONTOSO_WRITE_PWD}", "ledger": "wh.publishes"}
    assert (login.user, login.password.get_secret_value(), login.dsn, login.write) == ("writer", "wr1te", "db.contoso.com/WH", None)


def test_a_write_login_names_its_user_and_password_together() -> None:
    with pytest.raises(ValueError, match="names a user alone"):
        config(write={"user": "writer"}).write_login({})


@pytest.mark.parametrize("write", [None, {"ledger": "wh.publishes"}])
def test_without_a_write_login_the_database_login_writes(write: dict[str, object] | None) -> None:
    found = config(write=write)
    assert found.write_login({}) is found


def test_isolation_none_is_sql_servers_alone() -> None:
    with pytest.raises(ValueError, match="isolation"):
        config(isolation="none")


def test_oracle_client_loads_once_however_many_threads_connect_at_once() -> None:
    calls: list[str | None] = []

    def init(lib_dir: str | None = None) -> None:
        time.sleep(0.01)
        calls.append(lib_dir)

    client = OracleClient(init)
    threads = [threading.Thread(target=client.load, args=("/opt/oracle",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == ["/opt/oracle"]


def test_thick_mode_loads_the_client_before_it_logs_in() -> None:
    calls: list[str | None] = []
    server = Server()

    connection = connect_to(config(mode="thick", client_lib_dir="/opt/oracle", timeout_s=2.5), log_in=server.connect, client=OracleClient(lambda lib_dir=None: calls.append(lib_dir)))

    assert calls == ["/opt/oracle"]
    assert connection.call_timeout == 2500  # milliseconds, per round trip


def test_a_login_that_answers_after_its_deadline_is_closed_not_leaked() -> None:
    answer, closed = threading.Event(), threading.Event()

    class Late(Connection):
        @override
        def close(self) -> None:
            closed.set()

    def log_in(_: OracleConfig) -> Connection:
        answer.wait(5)
        return Late(Server())

    with pytest.raises(TimeoutError, match=r"did not log in within 0\.1s"):
        connect_to(config(timeout_s=0.1), log_in=log_in)
    answer.set()

    assert closed.wait(5), "the late login's connection was never closed"


def test_a_late_login_that_failed_has_nothing_to_close() -> None:
    refused = error("ORA-01017: invalid username/password")
    answer = threading.Event()
    done = threading.Event()

    def log_in(_: OracleConfig) -> Connection:
        answer.wait(5)
        done.set()
        raise refused

    with pytest.raises(TimeoutError):
        connect_to(config(timeout_s=0.05), log_in=log_in)
    answer.set()
    assert done.wait(5)


# Binds


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT * FROM t WHERE d = :as_of_date AND p IN (SELECT id FROM JSON_TABLE(:portfolios, '$[*]' COLUMNS (id PATH '$')))", {"as_of_date", "portfolios"}),
        ("SELECT TO_CHAR(t, 'HH24:MI') AS x, \":quoted\" -- :comment\nFROM t /* :block */ WHERE d = :day", {"day"}),
        ("SELECT 1 FROM dual", set()),
    ],
)
def test_binds_named_finds_the_binds_a_statement_names_outside_literals_and_comments(sql: str, expected: set[str]) -> None:
    assert binds_named(sql, "oracle") == expected


def test_a_json_array_longer_than_4000_bytes_binds_as_a_clob_and_a_shorter_one_as_text() -> None:
    server = Server(frames=[[pa.table({"N": [1]})]])
    long = tuple(f"P{index:05}" for index in range(VARCHAR2_BYTES // 8 + 1))

    database(server).fetch("SELECT n FROM t WHERE p IN (SELECT id FROM JSON_TABLE(:portfolios, '$[*]' COLUMNS (id PATH '$'))) AND s = :side", {"portfolios": long, "side": "bid", "unused": 1})

    assert server.log[0][1] == {"portfolios": Lob(json.dumps(list(long))), "side": "bid"}


# Reads


def test_a_fetch_reads_arrow_batches_with_lower_case_names() -> None:
    server = Server(frames=[[pa.table({"ITEM_ID": ["a"]}), pa.table({"ITEM_ID": ["b"]})]])

    found = database(server).fetch("SELECT item_id FROM items", {})

    assert found.to_pydict() == {"item_id": ["a", "b"]}
    assert server.closed == 1


def test_a_query_that_returns_no_batch_reads_as_its_columns_and_no_rows() -> None:
    server = Server(frames=[[]], description=[Info("ITEM_ID", oracledb.DB_TYPE_VARCHAR), Info("QTY", oracledb.DB_TYPE_NUMBER, 10, 0)])

    found = database(server).fetch("SELECT item_id, qty FROM items", {})

    assert found.column_names == ["item_id", "qty"]
    assert found.num_rows == 0
    assert server.statements()[1] == "SELECT * FROM (SELECT item_id, qty FROM items) WHERE 1 = 0"


def test_an_unconstrained_number_beyond_2_to_the_53_fails_rather_than_lose_digits() -> None:
    server = Server(frames=[[pa.table({"ID": [1.0, 2.0**60]})]], description=[Info("ID", oracledb.DB_TYPE_NUMBER, 0, -127)])

    with pytest.raises(InvalidData, match=r"NUMBER with no precision.*TO_CHAR\(id\)"):
        database(server).fetch("SELECT id FROM items", {})


def test_a_binary_double_beyond_2_to_the_53_is_a_float_as_declared() -> None:
    server = Server(frames=[[pa.table({"X": [2.0**60]})]], description=[Info("X", oracledb.DB_TYPE_BINARY_DOUBLE)])
    assert database(server).fetch("SELECT x FROM t", {}).column("x").to_pylist() == [2.0**60]


def test_floats_within_2_to_the_53_cost_no_round_trip_to_describe() -> None:
    server = Server(frames=[[pa.table({"ID": [1.0, 2.0**53]})]])

    assert database(server).fetch("SELECT id FROM items", {}).num_rows == 2

    assert server.statements() == ["SELECT id FROM items"]


def test_ora_01466_says_to_run_again_or_read_committed() -> None:
    server = Server(fails={"SELECT": error("ORA-01466: unable to read data - table definition has changed")})

    with pytest.raises(oracledb.DatabaseError) as raised:
        database(server).fetch("SELECT 1 FROM dual", {})

    assert not isinstance(raised.value, Transient)
    assert any('isolation = "read_committed"' in note for note in raised.value.__notes__)


def test_a_read_only_transaction_shares_one_connection_and_rolls_back() -> None:
    server = Server(frames=[[pa.table({"N": [1]})], [pa.table({"N": [2]})], [pa.table({"N": [3]})]])

    with database(server, isolation="read_only").read_only() as transaction, transaction.read_only() as same:
        transaction.fetch("SELECT 1 FROM dual", {})
        same.limited(timeout_s=0.25, max_rows=5).fetch("SELECT 2 FROM dual", {})
        transaction.fetch("SELECT 3 FROM dual", {})

    assert isinstance(transaction, OracleTransaction)
    assert server.statements() == ["SET TRANSACTION READ ONLY", "SELECT 1 FROM dual", "SELECT 2 FROM dual", "SELECT 3 FROM dual"]
    # a dataset's own deadline holds for its round trips alone: the shared connection's is restored after them
    assert server.call_timeouts == [0, 250, 0]
    assert server.rolled_back
    assert len(server.connects) == 1


def test_a_read_committed_read_holds_no_connection_and_begins_no_transaction() -> None:
    server = Server(frames=[[pa.table({"N": [1]})], [pa.table({"N": [2]})]])
    source = database(server, isolation="read_committed")

    with source.read_only() as reads:
        assert reads is source  # its fetches open their own connections, and run at once
        reads.fetch("SELECT 1 FROM dual", {})
        reads.limited(timeout_s=None, max_rows=5).fetch("SELECT 2 FROM dual", {})

    assert server.statements() == ["SELECT 1 FROM dual", "SELECT 2 FROM dual"]
    assert not server.rolled_back
    assert len(server.connects) == 2


def test_a_rollback_on_a_dead_connection_never_hides_the_querys_error(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(rollback_fails=oracledb.InterfaceError("DPY-4011: the database or network closed the connection"))
    own = LookupError("the query's own error")

    with pytest.raises(LookupError, match="the query's own error"), database(server).read_only():
        raise own

    assert "could not roll back a read-only transaction" in caplog.text


# Failures


@pytest.mark.parametrize(
    "message",
    [
        "DPY-6005: cannot connect to database",
        "DPY-4011: the database or network closed the connection",
        "DPY-4024: call timeout of 5000 ms exceeded",
        "ORA-03113: end-of-file on communication channel",
        "ORA-01013: user requested cancel of current operation",
        "ORA-00060: deadlock detected while waiting for resource",
    ],
)
def test_a_dropped_connection_a_timeout_or_a_deadlock_is_transient(message: str) -> None:
    assert transient(oracledb.OperationalError(message))


@pytest.mark.parametrize("message", ["ORA-00942: table or view does not exist", "ORA-01017: invalid username/password; logon denied", "DPY-2001: invalid bind"])
def test_an_error_a_retry_cannot_fix_is_not_transient(message: str) -> None:
    assert not transient(oracledb.DatabaseError(message))


def test_a_transient_failure_raises_transient_and_a_login_refused_raises_itself() -> None:
    dropped = Server(fails={"SELECT": oracledb.OperationalError("ORA-03113: end-of-file on communication channel")})
    with pytest.raises(Transient, match="ORA-03113"):
        database(dropped).fetch("SELECT 1 FROM dual", {})

    denied = error("ORA-01017: invalid username/password; logon denied")

    def refused(_: OracleConfig) -> Connection:
        raise denied

    with pytest.raises(oracledb.DatabaseError) as raised:
        OracleDatabase(config(), connect=refused).fetch("SELECT 1 FROM dual", {})
    assert raised.value.__notes__ == ["while connecting to Oracle at db.contoso.com/WH as reader"]


def test_a_login_that_never_answers_is_transient() -> None:
    late = TimeoutError("Oracle at db.contoso.com/WH accepted a connection but did not log in")

    def hung(_: OracleConfig) -> Connection:
        raise late

    with pytest.raises(Transient, match="did not log in"):
        OracleDatabase(config(), connect=hung).fetch("SELECT 1 FROM dual", {})


def test_a_source_and_a_destination_by_protocol() -> None:
    with open_database(config()) as opened:
        source: Source = opened
        destination: Destination = opened
    assert source is destination


# Writes


def test_a_write_connects_as_its_own_login_and_commits_only_when_asked() -> None:
    server = Server()
    writer_login = config(user="writer", password="w")  # noqa: S106 -- a fake login

    with OracleDatabase(config(), writer_login, connect=server.connect).writing() as writer:
        writer.commit()

    assert server.connects == [writer_login]
    assert server.committed
    assert not server.rolled_back


def test_a_failed_rollback_of_a_write_never_hides_the_writes_error() -> None:
    server = Server(rollback_fails=oracledb.InterfaceError("DPY-4011: the database or network closed the connection"))
    own = LookupError("the write's own error")

    with pytest.raises(LookupError, match="the write's own error"), database(server).writing():
        raise own

    assert server.rolled_back


def test_an_insert_binds_positions_wall_times_in_their_zone_and_a_boolean_as_its_columns_type() -> None:
    server = Server(described=[catalog("active", "NUMBER", precision=1, scale=0)])

    assert table(server).insert(prices({})) == 1

    statement, rows = server.log[-1]
    assert statement == 'INSERT INTO wh.prices ("DAY", "SECURITY_ID", "PRICE", "SIDE", "STAMPED", "ACTIVE", "NOTE") VALUES (:1, :2, :3, :4, :5, :6, :7)'
    assert rows == [(date(2026, 7, 2), "XS1", Decimal("101.5000"), "bid", wall(2026, 7, 2, 16), 1, None)]  # 15:00 UTC is 16:00 BST


def test_a_boolean_column_binds_a_boolean() -> None:
    server = Server(described=[catalog("active", "BOOLEAN")])
    table(server).insert(prices({}))
    assert server.log[-1][1] == [(date(2026, 7, 2), "XS1", Decimal("101.5000"), "bid", wall(2026, 7, 2, 16), True, None)]


def test_a_string_longer_than_4000_bytes_binds_as_a_clob() -> None:
    server = Server()

    table(server).insert(prices({"note": "é" * (VARCHAR2_BYTES // 2 + 1)}))  # 2,001 characters, 4,002 bytes

    assert server.sizes == [(None, None, None, None, None, None, oracledb.DB_TYPE_CLOB)]


def test_an_insert_the_database_counts_short_fails() -> None:
    with pytest.raises(RunError, match="wrote 1 rows, and was given 2"):
        table(Server(touched={"INSERT": 1})).insert(prices({}, {"security_id": "XS2"}))


def test_an_upsert_merges_each_row_from_dual() -> None:
    server = Server()

    assert table(server).upsert(prices({}, {"security_id": "XS2"})) == 2

    statement = server.log[-1][0]
    assert statement.startswith('MERGE INTO wh.prices t USING (SELECT :1 AS "DAY", :2 AS "SECURITY_ID", :3 AS "PRICE"')
    assert 'ON (t."DAY" = s."DAY" AND t."SECURITY_ID" = s."SECURITY_ID")' in statement
    assert 'WHEN MATCHED THEN UPDATE SET t."PRICE" = s."PRICE", t."SIDE" = s."SIDE", t."STAMPED" = s."STAMPED", t."ACTIVE" = s."ACTIVE", t."NOTE" = s."NOTE"' in statement
    assert statement.endswith(
        'WHEN NOT MATCHED THEN INSERT ("DAY", "SECURITY_ID", "PRICE", "SIDE", "STAMPED", "ACTIVE", "NOTE") VALUES (s."DAY", s."SECURITY_ID", s."PRICE", s."SIDE", s."STAMPED", s."ACTIVE", s."NOTE")'
    )


class Bar(Row):
    date: date
    close: float
    level: int


def test_a_column_named_by_a_keyword_is_quoted_upper_case_in_every_statement() -> None:
    server = Server()
    rows, _ = conform(pa.table({"date": [date(2026, 7, 2)], "close": [101.5], "level": [1]}), Bar, name="bars")
    bars = OracleWriter(Connection(server), 1_000).table("wh.bars", Bar, ("date",))

    bars.upsert(rows)

    assert server.log[-1][0] == (
        'MERGE INTO wh.bars t USING (SELECT :1 AS "DATE", :2 AS "CLOSE", :3 AS "LEVEL" FROM dual) s ON (t."DATE" = s."DATE")'
        ' WHEN MATCHED THEN UPDATE SET t."CLOSE" = s."CLOSE", t."LEVEL" = s."LEVEL"'
        ' WHEN NOT MATCHED THEN INSERT ("DATE", "CLOSE", "LEVEL") VALUES (s."DATE", s."CLOSE", s."LEVEL")'
    )
    assert server.log[0][1] == {"owner": "WH", "name": "BARS"}  # the catalog is asked by name, as text, never quoted


def test_an_upsert_into_a_table_whose_every_column_is_its_key_counts_every_row() -> None:
    server = Server(touched={"MERGE": 0})  # both rows there already: the MERGE inserts none and updates nothing
    rows = prices({}, {"security_id": "XS2"})

    assert table(server, key=tuple(rows.column_names)).upsert(rows) == 2

    assert "WHEN MATCHED" not in server.log[-1][0]


def test_an_upsert_the_database_counts_short_fails() -> None:
    with pytest.raises(RunError, match=r"the upsert into wh\.prices wrote 1 rows"):
        table(Server(touched={"MERGE": 1})).upsert(prices({}, {"security_id": "XS2"}))


def test_an_insert_of_new_rows_merges_without_updating_and_counts_what_it_inserted() -> None:
    server = Server(touched={"MERGE": 1})

    assert table(server).insert_new(prices({}, {"security_id": "XS2"})) == 1

    assert "WHEN MATCHED" not in server.log[-1][0]


@pytest.mark.parametrize("operation", ["upsert", "insert_new"])
def test_matching_by_key_needs_a_key(operation: str) -> None:
    with pytest.raises(ValueError, match=rf"{operation} matches rows by key"):
        getattr(table(Server(), key=()), operation)(prices({}))


def test_a_delete_by_values_within_bounds_binds_each_distinct_row_and_the_bounds_after_it() -> None:
    server = Server(touched={"DELETE": 3})
    within = Within("stamped", datetime(2026, 7, 1, 23, tzinfo=UTC), datetime(2026, 7, 2, 23, tzinfo=UTC))

    assert table(server).delete(within=within, matching=pa.table({"security_id": ["XS1", "XS1", "XS2"]})) == 3

    assert server.log[-1][0] == 'DELETE FROM wh.prices WHERE "SECURITY_ID" = :1 AND "STAMPED" >= :2 AND "STAMPED" < :3'
    assert sorted(server.batches[-1], key=str) == [("XS1", wall(2026, 7, 2), wall(2026, 7, 3)), ("XS2", wall(2026, 7, 2), wall(2026, 7, 3))]  # midnight in London


def test_a_delete_within_bounds_alone_and_of_everything() -> None:
    server = Server(touched={"DELETE": 4})

    assert table(server).delete(within=Within("day", date(2026, 7, 1), date(2026, 7, 2))) == 4
    assert table(server).delete() == 4
    assert table(server).delete(matching=pa.table({"security_id": pa.array([], pa.string())})) == 0

    assert server.log == [('DELETE FROM wh.prices WHERE "DAY" >= :1 AND "DAY" < :2', [date(2026, 7, 1), date(2026, 7, 2)]), ("DELETE FROM wh.prices", [])]


def test_locked_rows_are_read_with_the_table_locked_and_as_the_row() -> None:
    raw = pa.table(
        {
            "DAY": pa.array([wall(2026, 7, 2)], pa.timestamp("s")),  # Oracle's DATE, at midnight
            "SECURITY_ID": ["XS1"],
            "PRICE": pa.array([Decimal("101.5")], pa.decimal128(18, 4)),
            "SIDE": ["bid"],
            "STAMPED": pa.array([wall(2026, 7, 2, 16)], pa.timestamp("us")),
            "ACTIVE": [True],
            "NOTE": pa.array([None], pa.string()),
        }
    )
    server = Server(frames=[[raw]])

    found = table(server).locked(day=date(2026, 7, 2), note=None, security_id="XS1")

    assert server.log[0] == ("LOCK TABLE wh.prices IN SHARE ROW EXCLUSIVE MODE", [])
    assert server.log[1] == (
        'SELECT "DAY", "SECURITY_ID", "PRICE", "SIDE", "STAMPED", "ACTIVE", "NOTE" FROM wh.prices WHERE "DAY" = :1 AND "NOTE" IS NULL AND "SECURITY_ID" = :2',
        [date(2026, 7, 2), "XS1"],
    )
    assert found.to_pylist()[0]["stamped"] == datetime(2026, 7, 2, 15, tzinfo=UTC)


def test_a_timestamp_with_local_time_zone_is_its_own_type_which_no_kind_takes() -> None:
    server = Server(described=[catalog("a", "TIMESTAMP(6) WITH LOCAL TIME ZONE"), catalog("b", "TIMESTAMP(6) WITH TIME ZONE"), catalog("c", "TIMESTAMP(6)")])

    spec = table(server).describe()

    assert spec is not None
    assert [column.type for column in spec.columns.values()] == ["TIMESTAMP WITH LOCAL TIME ZONE", "TIMESTAMP WITH TIME ZONE", "TIMESTAMP"]
    assert server.log[0][1] == {"owner": "WH", "name": "PRICES"}


def test_a_varchar2_declared_in_bytes_is_checked_in_utf8_bytes() -> None:
    server = Server(described=[catalog("in_bytes", "VARCHAR2", char_length=8, data_length=8, char_used="B"), catalog("in_chars", "VARCHAR2", char_length=8, data_length=32, char_used="C")])
    spec = table(server).describe()
    assert spec is not None
    in_bytes, in_chars = spec.columns["in_bytes"], spec.columns["in_chars"]
    assert (in_bytes.length, in_bytes.unit, in_chars.length, in_chars.unit) == (8, "bytes", 8, "characters")

    def holding(found: DestColumn) -> TableSpec:
        return TableSpec("oracle", "wh.prices", {"security_id": DestColumn("security_id", "VARCHAR2", found.length, None, None, nullable=False, generated=False, defaulted=False, unit=found.unit)})

    rows = prices({"security_id": "éééé€"})  # 5 characters, 11 bytes
    assert check_values(Price, holding(in_bytes), rows) == ["security_id: values up to 11 bytes, and the column holds 8"]
    assert check_values(Price, holding(in_chars), rows) == []


def test_describe_of_a_table_that_is_not_there_is_none() -> None:
    assert table(Server()).describe() is None


def test_oracle_call_timeout_floor_write_login_and_blank_validation() -> None:
    server = Server()
    conn = connect_to(config(timeout_s=0.0001), log_in=server.connect)
    assert conn.call_timeout == 1  # never 0 (which disables timeout in Oracle)

    with pytest.raises(ValueError, match="must not be blank"):
        config(dsn=" ")
    with pytest.raises(ValueError, match="must not be blank"):
        config(user=" ")
    with pytest.raises(ValueError, match="password must not be empty"):
        config(password="")
    with pytest.raises(ValueError, match="overrides dsn without credentials"):
        config(write={"dsn": "write.contoso.com/WH"}).write_login({})


def test_oracle_described_strips_semicolon_and_fails_closed_on_beyond_whole() -> None:
    server = Server(frames=[[]], description=[Info("ITEM_ID", oracledb.DB_TYPE_VARCHAR)])
    found = database(server).fetch("SELECT item_id FROM items;\n", {})
    assert found.column_names == ["item_id"]
    assert server.statements()[1] == "SELECT * FROM (SELECT item_id FROM items) WHERE 1 = 0"

    # When a float > 2^53 is returned and _described() fails, fail closed with InvalidData
    failing_describe = Server(frames=[[pa.table({"ID": [2.0**60]})]], fails={"WHERE 1 = 0": error("ORA-00918: column ambiguously defined")})
    with pytest.raises(InvalidData, match="could not be described"):
        database(failing_describe).fetch("SELECT id FROM items", {})


def test_oracle_closes_temp_clobs_resets_inputsizes_and_classifies_read_only_transient() -> None:
    server = Server(frames=[[pa.table({"N": [1]})]])
    long = tuple(f"P{index:05}" for index in range(VARCHAR2_BYTES // 8 + 1))
    database(server).fetch("SELECT n FROM t WHERE p IN (SELECT id FROM JSON_TABLE(:portfolios, '$[*]' COLUMNS (id PATH '$')))", {"portfolios": long})
    lob = server.log[0][1]["portfolios"]  # ty: ignore[not-subscriptable] -- fake log stores bind dict
    assert isinstance(lob, Lob)
    assert lob.closed

    # Reset setinputsizes() on non-CLOB chunk after CLOB chunk across real WRITE_ROWS boundary
    write_server = Server()
    n = _sql.WRITE_ROWS + 1
    rows = pa.table(
        {
            "day": [date(2026, 7, 2)] * n,
            "security_id": [f"X{i}" for i in range(n)],
            "price": pa.array([Decimal("1.0000")] * n, pa.decimal128(18, 4)),
            "side": ["bid"] * n,
            "stamped": pa.array([datetime(2026, 7, 2, 15, tzinfo=UTC)] * n, pa.timestamp("us", tz="UTC")),
            "active": [True] * n,
            "note": ["x" * (VARCHAR2_BYTES + 10)] + ["short"] * (n - 1),
        }
    )
    assert table(write_server).insert(rows) == n
    assert len(write_server.sizes) == 2
    assert write_server.sizes[0][-1] is oracledb.DB_TYPE_CLOB
    assert write_server.sizes[1] == ()

    # Transient failure on SET TRANSACTION READ ONLY raises Transient
    ro_fail = Server(fails={"SET TRANSACTION READ ONLY": oracledb.OperationalError("ORA-03113: end-of-file on communication channel")})
    with pytest.raises(Transient, match="starting read-only transaction"), database(ro_fail).read_only():
        pass
