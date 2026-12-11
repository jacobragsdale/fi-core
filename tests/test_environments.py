"""`fi_core.environments`: reading a section of the environments file, and opening its sources and destinations, with
adapter classes written to `tmp_path` as a package's would be."""

import json
import re
import textwrap
from contextlib import chdir
from pathlib import Path

import httpx
import pyarrow as pa
import pytest

from fi_core.data import Dataset, Row, ShadowRoute
from fi_core.data.loader import Policy
from fi_core.drivers.mssql import MssqlDatabase
from fi_core.drivers.oracle import OracleDatabase
from fi_core.environments import Environment, NoopDestination, load_env_file, merge, open_destination, open_loader, open_source, open_sources, preflight, read, resolve_environment_selector, variables
from fi_core.files import FileSource, ParquetDestination
from fi_core.http import HttpSource
from fi_core.storage import Root

ADAPTER = '''
import json
from contextlib import contextmanager
from pathlib import Path


def _log(config, event):
    with Path(config["events"]).open("a") as events:
        events.write(json.dumps({"event": event, "config": config}) + "\\n")


class Adapter:
    """What a package's adapter class looks like: `open(config)` yields what it opens, and closes it after."""

    @classmethod
    @contextmanager
    def open(cls, config):
        _log(config, "open")
        yield cls()
        _log(config, "close")

    def fetch(self, query, binds, /):
        return {"value": [query]}

    @contextmanager
    def read_only(self):
        yield self


def plain(config):
    """An adapter that is a callable returning what it opens, with nothing to close."""
    _log(config, "plain")
    return {"opened": config["name"]}
'''


class Thing(Row):
    id: str


@pytest.fixture
def adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`contoso_adapters`, importable, and the file its adapters log to."""
    package = tmp_path / "pkgs"
    package.mkdir()
    (package / "contoso_adapters.py").write_text(ADAPTER)
    monkeypatch.syspath_prepend(str(package))
    return tmp_path / "events.jsonl"


def events(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def environments(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "environments.toml"
    path.write_text(textwrap.dedent(text))
    return path


def connection_retries(client: httpx.Client) -> int:
    """How often the client's transport retries a connection that failed to open."""
    transport = client._transport  # noqa: SLF001 -- what the client was built with
    assert isinstance(transport, httpx.HTTPTransport)
    pool = transport._pool  # noqa: SLF001 -- httpcore's pool, which holds the setting
    retries = getattr(pool, "_retries")  # noqa: B009 -- private attribute on httpcore.ConnectionPool
    assert isinstance(retries, int)
    return retries


# Reading


def test_read_keeps_snapshot_root_as_written_and_resolves_it_later(tmp_path: Path) -> None:
    path = environments(
        tmp_path,
        """
        [environments.dev]
        snapshot_root = "abfss://snapshots@${CONTOSO_ACCOUNT}.dfs.core.windows.net/runs"
        """,
    )
    env = read(path, "dev")
    assert env.snapshot_root == "abfss://snapshots@${CONTOSO_ACCOUNT}.dfs.core.windows.net/runs"
    assert env.resolved_snapshot_root(environ={"CONTOSO_ACCOUNT": "contosodev"}) == "abfss://snapshots@contosodev.dfs.core.windows.net/runs"
    assert env.resolved_snapshot_root(env_var_value="/override", environ={}) == "/override"
    assert env.resolved_snapshot_root(explicit="/cli", env_var_value="/override", environ={}) == "/cli"
    with pytest.raises(LookupError, match=r"\$\{CONTOSO_ACCOUNT\}"):
        env.resolved_snapshot_root(environ={})


def test_without_a_snapshot_root_the_fallback_answers(tmp_path: Path) -> None:
    env = read(environments(tmp_path, "[environments.dev]\n"), "dev")
    assert env.snapshot_root is None
    assert env.resolved_snapshot_root(fallback="./snapshots", environ={}) == "./snapshots"


def test_read_refuses_an_unknown_key(tmp_path: Path) -> None:
    path = environments(tmp_path, '[environments.dev]\nproivders = { prices = "vendor" }\n')
    with pytest.raises(ValueError, match=r"proivders\n  Extra inputs are not permitted"):
        read(path, "dev")


def test_read_refuses_a_missing_environment(tmp_path: Path) -> None:
    with pytest.raises(LookupError, match="no environment 'prod'"):
        read(environments(tmp_path, "[environments.dev]\n"), "prod")


def test_read_keeps_sources_destinations_and_alerting_as_written(tmp_path: Path) -> None:
    path = environments(
        tmp_path,
        """
        [environments.dev.sources.api]
        kind = "http"
        url = "https://api.contoso.com"
        headers = { X-Api-Key = "${CONTOSO_API_KEY}" }

        [environments.dev.destinations.orders]
        kind = "http"
        url = "https://orders.contoso.com"

        [environments.dev.alerting.notifiers.team]
        kind = "slack"
        webhook_url = "${CONTOSO_WEBHOOK}"
        """,
    )
    env = read(path, "dev")
    assert env.sources == {"api": {"kind": "http", "url": "https://api.contoso.com", "headers": {"X-Api-Key": "${CONTOSO_API_KEY}"}}}
    assert env.destinations == {"orders": {"kind": "http", "url": "https://orders.contoso.com"}}
    assert env.alerting == {"notifiers": {"team": {"kind": "slack", "webhook_url": "${CONTOSO_WEBHOOK}"}}}
    assert env.file == str(path)
    assert read(environments(tmp_path, "[environments.qa]\n"), "qa").alerting is None


def test_read_refuses_a_source_named_file_and_a_bad_source_setting(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="always exists"):
        read(environments(tmp_path, '[environments.dev.sources.file]\nkind = "file"\n'), "dev")
    with pytest.raises(ValueError, match="max_concurrent"):
        read(environments(tmp_path, '[environments.dev.sources.api]\nkind = "http"\nurl = "https://api.contoso.com"\nmax_concurrent = 0\n'), "dev")


def test_data_folders_are_the_files_folders_and_must_exist(tmp_path: Path) -> None:
    (tmp_path / "mock" / "warehouse").mkdir(parents=True)
    absolute = tmp_path / "elsewhere"
    absolute.mkdir()
    env = read(environments(tmp_path, f'[environments.dev]\ndata = ["mock/warehouse", "{absolute.as_posix()}"]\n'), "dev")
    assert env.data == (tmp_path / "mock" / "warehouse", absolute)
    with pytest.raises(FileNotFoundError, match="data folder missing"):
        read(environments(tmp_path, '[environments.dev]\ndata = ["missing"]\n'), "dev")


def test_relative_roots_are_the_environments_files_whatever_the_working_directory(tmp_path: Path) -> None:
    config, elsewhere = tmp_path / "config", tmp_path / "elsewhere"
    config.mkdir()
    elsewhere.mkdir()
    environments(
        config,
        f"""
        [environments.dev]
        snapshot_root = "snapshots"
        [environments.dev.sources.landing]
        kind = "file"
        root = "${{CONTOSO_DATA}}/landing"
        [environments.dev.sources.absolute]
        kind = "file"
        root = "{elsewhere.as_posix()}"
        [environments.dev.sources.lake]
        kind = "file"
        root = "abfss://landing@contoso.dfs.core.windows.net/raw"
        [environments.dev.destinations.tables]
        kind = "parquet-table"
        root = "tables"
        [environments.dev.destinations.out]
        kind = "file"
        root = "out"
        """,
    )
    with chdir(tmp_path):
        env = read("config/environments.toml", "dev")
    with chdir(elsewhere):
        assert env.base == config
        assert env.resolved_snapshot_root(environ={}) == str(config / "snapshots")
        assert env.resolved_snapshot_root(explicit="runs", environ={}) == "runs"  # the caller anchors its own
        with open_sources(env, environ={"CONTOSO_DATA": "data"}) as sources:
            assert sources["landing"] == FileSource(str(config / "data" / "landing"))
            assert sources["absolute"] == FileSource(elsewhere.as_posix())
            assert sources["lake"] == FileSource("abfss://landing@contoso.dfs.core.windows.net/raw")
        with open_destination(env, "out") as out:
            assert out == Root.at(config / "out")
        with open_destination(env, "tables") as tables:
            assert tables == ParquetDestination(Root.at(config / "tables"))


def test_a_relative_location_is_read_against_relative_to(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "environments.toml").write_text('[environments.dev]\nprovider = "vendor"\n')
    assert read("config/environments.toml", "dev", relative_to=tmp_path).provider == "vendor"


def test_providers_are_names_or_shadow_routes(tmp_path: Path) -> None:
    path = environments(
        tmp_path,
        """
        [environments.dev]
        provider = "vendor"

        [environments.dev.providers]
        prices = "warehouse"
        quotes = { primary = "warehouse", shadow = "vendor" }
        ratings = { primary = "warehouse", shadow = "vendor", atol = 0.5 }
        rates = { primary = "warehouse", shadow = "vendor", atol = { rate = 0.001, spread = 1 }, rtol = 0.01 }
        """,
    )
    env = read(path, "dev")
    assert env.provider == "vendor"
    assert env.providers == {
        "prices": "warehouse",
        "quotes": ShadowRoute("warehouse", "vendor"),
        "ratings": ShadowRoute("warehouse", "vendor", atol=0.5),
        "rates": ShadowRoute("warehouse", "vendor", atol={"rate": 0.001, "spread": 1.0}, rtol=0.01),
    }


@pytest.mark.parametrize(
    ("spec", "error", "message"),
    [
        ('""', TypeError, "a provider's name"),
        ("3", TypeError, "a provider's name"),
        ('{ primary = "a" }', TypeError, "names its primary and shadow"),
        ('{ primary = "a", shadow = "b", weight = 1 }', ValueError, r"unknown keys \['weight'\]"),
        ('{ primary = "a", shadow = "a" }', ValueError, "two different provider names"),
        ('{ primary = "a", shadow = "b", atol = "big" }', TypeError, "atol is a number"),
        ('{ primary = "a", shadow = "b", rtol = { x = true } }', TypeError, "rtol is a number"),
        ('{ primary = "a", shadow = "b", atol = -1 }', ValueError, "finite and >= 0"),
    ],
)
def test_a_bad_provider_route_fails_naming_it(tmp_path: Path, spec: str, error: type[Exception], message: str) -> None:
    path = environments(tmp_path, f"[environments.dev.providers]\nprices = {spec}\n")
    with pytest.raises(error, match=message) as caught:
        read(path, "dev")
    assert "providers.prices" in str(caught.value)


# Choosing the file and section


def test_the_selector_prefers_what_is_given_then_fi_variables_then_a_frameworks() -> None:
    environ = {"FI_ENVIRONMENTS": "fi.toml", "CONTOSO_ENVIRONMENTS": "framework.toml", "FI_ENVIRONMENT": "qa", "CONTOSO_ENVIRONMENT": "dev"}

    def select(location: str | None = None, environment: str | None = None, *, environ: dict[str, str]) -> tuple[str | None, str | None]:
        return resolve_environment_selector(location, environment, location_vars=("CONTOSO_ENVIRONMENTS",), environment_vars=("CONTOSO_ENVIRONMENT",), environ=environ)

    assert select("given.toml", " prod ", environ=environ) == ("given.toml", "prod")
    assert select(environ=environ) == ("fi.toml", "qa")
    framework_only = {"CONTOSO_ENVIRONMENTS": "framework.toml", "CONTOSO_ENVIRONMENT": "dev", "FI_ENVIRONMENTS": " ", "FI_ENVIRONMENT": ""}
    assert select(environ=framework_only) == ("framework.toml", "dev")
    assert resolve_environment_selector(environ=framework_only) == (None, None)
    assert resolve_environment_selector("  ", "  ", environ={}) == (None, None)


# Sources


def test_without_an_environment_only_files_are_sources(tmp_path: Path) -> None:
    (tmp_path / "things.csv").write_text("id\nA\n")
    with open_sources(None) as sources:
        assert list(sources) == ["file"]
        assert "file" in sources
        assert "api" not in sources
        assert isinstance(sources["file"], FileSource)
        assert sources["file"].fetch(str(tmp_path / "things.csv"), {}).to_pylist() == [{"id": "A"}]
        assert sources.policies == {"file": Policy(whole=True)}
        with pytest.raises(KeyError):
            sources["api"]


def test_sources_open_on_first_use_with_their_variables_replaced(tmp_path: Path) -> None:
    env = Environment(
        "dev",
        "environments.toml",
        sources={
            "api": {"kind": "http", "url": "https://${CONTOSO_HOST}", "headers": {"X-Api-Key": "${CONTOSO_API_KEY}"}, "max_concurrent": 2, "retries": 5, "batch_size": 50},
            "files": {"kind": "file", "root": str(tmp_path)},
            "unused": {"kind": "http", "url": "https://${NOT_SET}"},
        },
    )
    with open_sources(env, environ={"CONTOSO_HOST": "api.contoso.com", "CONTOSO_API_KEY": "contoso-key"}) as sources:
        assert list(sources) == ["file", "api", "files", "unused"]
        assert len(sources) == 4
        api = sources["api"]
        assert isinstance(api, HttpSource)
        assert sources["api"] is api
        assert str(api.client.base_url) == "https://api.contoso.com/"
        assert api.client.headers["X-Api-Key"] == "contoso-key"
        assert connection_retries(api.client) == 0  # the loader's is the one retry loop
        assert sources.policies["api"] == Policy(retries=5, batch_size=50, sparse=True, timeout_s=120.0)
        assert sources.policies["files"] == Policy(retries=2, batch_size=1000, whole=True, timeout_s=120.0)
        assert sources.limits["api"]._value == 2  # noqa: SLF001 -- the semaphore's count
        assert sources["files"] == FileSource(str(tmp_path))
        with pytest.raises(LookupError, match=r"sources\.unused\].*\$\{NOT_SET\}"):
            sources["unused"]
    assert api.client.is_closed


def test_an_unknown_source_kind_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a source"):
        open_source({"kind": "ftp"}, where="sources.x")
    with pytest.raises(ValueError, match="url"):
        open_source({"kind": "http"}, where="sources.x")
    del tmp_path


def test_an_adapter_source_is_entered_once_and_closed_with_the_others_with_its_write_table_as_written(adapters: Path) -> None:
    definition = {"kind": "contoso_adapters:Adapter", "events": str(adapters), "user": "${CONTOSO_READER}", "write": {"user": "${CONTOSO_WRITER}"}}
    env = Environment("dev", "environments.toml", sources={"vendor": definition})
    with open_sources(env, environ={"CONTOSO_READER": "reader"}) as sources:
        assert events(adapters) == []
        first = sources["vendor"]
        assert sources["vendor"] is first
        assert first.fetch("q", {}) == {"value": ["q"]}
        (opened,) = events(adapters)
        assert opened["config"] == {"kind": "contoso_adapters:Adapter", "events": str(adapters), "user": "reader", "write": {"user": "${CONTOSO_WRITER}"}}
    assert [event["event"] for event in events(adapters)] == ["open", "close"]


def test_an_adapter_kind_that_names_nothing_fails(adapters: Path) -> None:
    with pytest.raises(LookupError, match="names nothing"):
        open_source({"kind": "contoso_adapters:Missing"}, where="sources.x")
    with pytest.raises(LookupError, match="names nothing"):
        open_source({"kind": "contoso_missing_package:Adapter"}, where="sources.x")
    del adapters


# Destinations


def table_destination(name: str, root: Path) -> Environment:
    return Environment(name, "environments.toml", destinations={"tables": {"kind": "parquet-table", "root": str(root)}})


@pytest.mark.parametrize("name", ["dev", "qa"])
def test_parquet_table_writes_in_dev_and_qa(tmp_path: Path, name: str) -> None:
    with open_destination(table_destination(name, tmp_path), "tables") as destination:
        assert isinstance(destination, ParquetDestination)
        with destination.writing() as writer:
            writer.table("things", Thing, key=("id",)).insert(pa.table({"id": ["A"]}))
            writer.commit()
    assert Root.at(tmp_path / "things.parquet").read_arrow_table().to_pylist() == [{"id": "A"}]


def test_parquet_table_is_refused_in_prod(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="refused in prod"):
        open_destination(table_destination("prod", tmp_path), "tables")


def test_noop_is_an_explicit_skip() -> None:
    env = Environment("qa", "environments.toml", destinations={"orders": {"kind": "noop"}})
    with open_destination(env, "orders") as destination:
        assert destination == NoopDestination("orders")
    with pytest.raises(ValueError, match="Extra inputs"):
        open_destination(Environment("qa", "environments.toml", destinations={"orders": {"kind": "noop", "url": "x"}}), "orders")


def test_a_file_destination_is_its_root(tmp_path: Path) -> None:
    env = Environment("dev", "environments.toml", destinations={"out": {"kind": "file", "root": "${CONTOSO_OUT}"}})
    with open_destination(env, "out", environ={"CONTOSO_OUT": str(tmp_path)}) as destination:
        assert destination == Root.at(tmp_path)


def test_an_http_destination_is_a_client_closed_with_the_block() -> None:
    env = Environment(
        "dev", "environments.toml", destinations={"orders": {"kind": "http", "url": "https://orders.contoso.com", "headers": {"Authorization": "Bearer ${CONTOSO_TOKEN}"}, "timeout_s": 9}}
    )
    with open_destination(env, "orders", environ={"CONTOSO_TOKEN": "t"}) as client:
        assert isinstance(client, httpx.Client)
        assert (str(client.base_url), client.headers["Authorization"], client.timeout.read) == ("https://orders.contoso.com/", "Bearer t", 9.0)
        assert connection_retries(client) == 3  # a connection that never opened is safe to retry for a POST
    assert client.is_closed


def test_a_source_opened_as_a_destination_needs_its_write_variables(adapters: Path) -> None:
    definition = {"kind": "contoso_adapters:Adapter", "events": str(adapters), "user": "${CONTOSO_READER}", "write": {"user": "${CONTOSO_WRITER}", "password": "${CONTOSO_WRITER_PASSWORD}"}}
    env = Environment("dev", "environments.toml", sources={"warehouse": definition})
    with pytest.raises(LookupError, match=r"sources\.warehouse\] needs \$\{CONTOSO_WRITER\}, \$\{CONTOSO_WRITER_PASSWORD\}"):
        open_destination(env, "warehouse", environ={"CONTOSO_READER": "reader"})
    with open_destination(env, "warehouse", environ={"CONTOSO_READER": "reader", "CONTOSO_WRITER": "writer", "CONTOSO_WRITER_PASSWORD": "pw"}):
        pass
    opened, closed = events(adapters)
    assert opened["config"] == {"kind": "contoso_adapters:Adapter", "events": str(adapters), "user": "reader", "write": {"user": "writer", "password": "pw"}}
    assert closed["event"] == "close"


WAREHOUSE = {
    "kind": "mssql",
    "server": "sql.contoso.com",
    "database": "warehouse",
    "auth": "sql",
    "user": "${CONTOSO_READER}",
    "password": "${CONTOSO_READER_PASSWORD}",
    "write": {"user": "${CONTOSO_WRITER}", "password": "${CONTOSO_WRITER_PASSWORD}"},
}
LOGINS = {"CONTOSO_READER": "reader", "CONTOSO_READER_PASSWORD": "r", "CONTOSO_WRITER": "writer", "CONTOSO_WRITER_PASSWORD": "p${x}"}


def test_a_sql_destination_resolves_its_write_login_once_from_the_callers_environ() -> None:
    env = Environment("dev", "environments.toml", sources={"warehouse": WAREHOUSE})
    with open_destination(env, "warehouse", environ=LOGINS) as database:
        assert isinstance(database, MssqlDatabase)
        assert database.write_config is not None
        assert "UID=writer" in database.write_config.connection_string.get_secret_value()


def test_a_sql_source_keeps_the_callers_environ_for_a_later_write() -> None:
    env = Environment("dev", "environments.toml", sources={"warehouse": WAREHOUSE})
    with open_sources(env, environ=LOGINS) as sources:
        database = sources["warehouse"]
        assert isinstance(database, MssqlDatabase)
        assert (database.write_config, database.environ) == (None, LOGINS)


def test_a_legacy_mssql_table_destination_leaves_its_table_and_mode_to_the_output() -> None:
    login = "Server=sql.contoso.com;Database=warehouse;UID=${CONTOSO_WRITER};PWD=${CONTOSO_WRITER_PASSWORD}"
    definition = {"kind": "mssql-table", "connection_string": login, "table": "staging.orders", "mode": "append"}
    env = Environment("dev", "environments.toml", destinations={"orders": definition})
    with open_destination(env, "orders", environ=LOGINS) as database:
        assert isinstance(database, MssqlDatabase)
        assert database.config.kind == "mssql"


def test_a_file_destination_with_a_path_is_told_to_name_its_root() -> None:
    env = Environment("dev", "environments.toml", destinations={"out": {"kind": "file", "path": "deliveries/{as_of_date}/{name}.parquet"}})
    with pytest.raises(ValueError, match=r"destinations\.out\]: a file destination names the folder outputs are written under as root, not path"):
        open_destination(env, "out")


def test_open_loader_wires_the_environments_sources_folders_and_providers(tmp_path: Path) -> None:
    (tmp_path / "things.csv").write_text("id\nA\n")
    env = Environment("dev", "environments.toml", sources={"api": {"kind": "http", "url": "https://api.contoso.com", "retries": 2}}, data=(tmp_path,), provider="desk", providers={"other": "api"})
    with open_loader(env, deadline_s=30) as loader:
        assert (loader.policies["api"], loader.limits.keys(), loader.deadline_s) == (Policy(retries=2, sparse=True, timeout_s=120.0), {"api"}, 30)
        assert (loader.default_provider, loader.providers) == ("desk", {"other": "api"})
        assert loader.load(Dataset("things", Thing, source="api", query="/v1/things"))["id"].tolist() == ["A"]
        api = loader.sources["api"]
    assert isinstance(api, HttpSource)
    assert api.client.is_closed


def test_an_adapter_destination_may_be_a_plain_callable(adapters: Path) -> None:
    env = Environment("dev", "environments.toml", destinations={"custom": {"kind": "contoso_adapters:plain", "events": str(adapters), "name": "custom"}})
    with open_destination(env, "custom") as destination:
        assert destination == {"opened": "custom"}
    assert [event["event"] for event in events(adapters)] == ["plain"]


def test_a_destination_is_looked_up_by_name() -> None:
    env = Environment("dev", "environments.toml", destinations={"x": {"kind": "smtp"}})
    with pytest.raises(LookupError, match="destination 'orders' is not defined"):
        open_destination(env, "orders")
    with pytest.raises(ValueError, match="is not a destination"):
        open_destination(env, "x")


def test_preflight_names_every_reason_without_opening_anything(adapters: Path) -> None:
    adapter = {"kind": "contoso_adapters:Adapter", "events": str(adapters), "user": "${CONTOSO_READER}", "write": {"user": "${CONTOSO_WRITER}"}}
    env = Environment(
        "prod",
        "environments.toml",
        sources={"api": {"kind": "http", "url": "https://${CONTOSO_HOST}"}, "vendor": adapter},
        destinations={"tables": {"kind": "parquet-table", "root": "tables"}, "orders": {"kind": "http", "url": "https://${CONTOSO_ORDERS}"}, "skip": {"kind": "noop"}},
    )
    reasons = preflight(env, sources=["file", "api", "vendor", "missing"], destinations=["tables", "orders", "skip", "nowhere", "vendor"], environ={"CONTOSO_READER": "reader"})
    expected = [
        r"sources\.api\].*\$\{CONTOSO_HOST\}",
        r"source 'missing' is not defined",
        r"destinations\.tables\]: parquet-table .* refused in prod",
        r"destinations\.orders\].*\$\{CONTOSO_ORDERS\}",
        r"destination 'nowhere' is not defined",
        r"sources\.vendor\].*\$\{CONTOSO_WRITER\}",  # as a destination, its write login too
    ]
    assert len(reasons) == len(expected)
    for reason, pattern in zip(reasons, expected, strict=True):
        assert re.search(pattern, reason), reason
    assert events(adapters) == []
    everything = {"CONTOSO_HOST": "h", "CONTOSO_READER": "r", "CONTOSO_WRITER": "w", "CONTOSO_ORDERS": "o"}
    dev = Environment("dev", env.file, sources=env.sources, destinations=env.destinations)
    assert preflight(dev, sources=["api", "vendor"], destinations=["tables", "orders", "skip", "vendor"], environ=everything) == []


def test_read_accepts_parquet_table_and_noop_and_dispatches_sql_drivers(tmp_path: Path) -> None:
    file = tmp_path / "environments.toml"
    file.write_text(
        """
[environments.dev]
snapshot_root = "snapshots"

[environments.dev.sources.warehouse]
kind = "mssql"
server = "sql.contoso.com"
database = "warehouse"
user = "${WH_RO_USER}"
password = "${WH_RO_PWD}"

[environments.dev.sources.warehouse.write]
user = "${WH_RW_USER}"
password = "${WH_RW_PWD}"

[environments.dev.sources.ledger]
kind = "oracle"
dsn = "oracle.contoso.com:1521/LEDGER"
user = "${ORA_RO_USER}"
password = "${ORA_RO_PWD}"

[environments.dev.destinations.local_db]
kind = "parquet-table"
root = "local_tables"

[environments.dev.destinations.desk_email]
kind = "noop"
""",
        encoding="utf-8",
    )
    env = read(file, "dev")
    ro_env = {"WH_RO_USER": "ro", "WH_RO_PWD": "ro_pw", "ORA_RO_USER": "ora", "ORA_RO_PWD": "ora_pw"}
    with open_sources(env, environ=ro_env) as sources:
        assert isinstance(sources["warehouse"], MssqlDatabase)
        assert isinstance(sources["ledger"], OracleDatabase)
    with pytest.raises(LookupError, match=r"WH_RW_USER.*WH_RW_PWD"):
        open_destination(env, "warehouse", environ=ro_env)
    with open_destination(env, "warehouse", environ={**ro_env, "WH_RW_USER": "rw", "WH_RW_PWD": "rw_pw"}) as dest:
        assert isinstance(dest, MssqlDatabase)
    with open_destination(env, "local_db") as local_dest:
        assert isinstance(local_dest, ParquetDestination)
    with open_destination(env, "desk_email") as noop_dest:
        assert noop_dest == NoopDestination("desk_email")


@pytest.mark.parametrize(("section", "kind"), [("sources", "postgres"), ("destinations", "ftp"), ("sources", "http://bad"), ("sources", ":Missing"), ("sources", "a:b:c")])
def test_read_refuses_an_unknown_kind(tmp_path: Path, section: str, kind: str) -> None:
    path = environments(tmp_path, f'[environments.dev.{section}.x]\nkind = "{kind}"\n')
    with pytest.raises(ValueError, match=f"{section}.x: kind '{kind}' is none of"):
        read(path, "dev")


def test_load_env_file_precedence_and_required_flag(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("A=from_dotenv\nB=from_dotenv\n", encoding="utf-8")
    merged, folder = load_env_file(base_dir=tmp_path, environ={"A": "from_process"})
    assert merged == {"A": "from_process", "B": "from_dotenv"}
    assert folder == tmp_path

    missing_ok, folder2 = load_env_file("missing.env", base_dir=tmp_path, environ={"X": "1"}, required=False)
    assert (missing_ok, folder2) == ({"X": "1"}, tmp_path)

    with pytest.raises(FileNotFoundError, match=r"missing\.env"):
        load_env_file("missing.env", base_dir=tmp_path, environ={}, required=True)


def test_preflight_validates_sql_write_creds_and_config_models() -> None:
    env = Environment("dev", "environments.toml", sources={"wh": WAREHOUSE, "bad_http": {"kind": "http", "url": "not-a-url"}}, destinations={"bad_file": {"kind": "file", "path": "wrong_key"}})
    reasons = preflight(env, sources=["wh", "bad_http"], destinations=["wh", "bad_file"], environ={"CONTOSO_READER": "reader", "CONTOSO_READER_PASSWORD": "r"})
    assert any("bad_http" in r and "url" in r for r in reasons), reasons
    assert any("CONTOSO_WRITER" in r for r in reasons), reasons
    assert any("bad_file" in r and "root, not path" in r for r in reasons), reasons


def test_merge_anchors_base_relative_paths_and_read_handles_vars_and_adapter_policy(tmp_path: Path, adapters: Path) -> None:
    base_dir = tmp_path / "base_pkg"
    overlay_dir = tmp_path / "overlay_pkg"
    (base_dir / "fixtures").mkdir(parents=True)
    overlay_dir.mkdir()
    base_toml = environments(
        base_dir,
        """
        [environments.dev]
        snapshot_root = "snaps"
        data = ["${FIX_DIR}"]
        [environments.dev.sources.local]
        kind = "file"
        root = "raw"
        [environments.dev.sources.var_root]
        kind = "file"
        root = "${DYNAMIC}/raw"
        [environments.dev.destinations.out]
        kind = "file"
        root = "out"
        [environments.dev.alerting.notifiers.slack]
        webhook_url = "${SLACK_WEBHOOK}"
        default_channel = "${ALERT_CHANNEL}"
        """,
    )
    overlay_toml = environments(
        overlay_dir,
        f"""
        [environments.dev.sources.api]
        kind = "http"
        url = "https://api.contoso.com"
        timeout_s = "${{API_TIMEOUT}}"
        max_concurrent = "${{API_CONCURRENCY}}"
        [environments.dev.sources.custom]
        kind = "contoso_adapters:Adapter"
        events = "{adapters.as_posix()}"
        whole = true
        sparse = true
        """,
    )
    base_env = read(base_toml, "dev", environ={"FIX_DIR": "fixtures"})
    assert base_env.data == (base_dir / "fixtures",)
    overlay_env = read(overlay_toml, "dev")
    merged = merge(base_env, overlay_env)

    assert merged.snapshot_root == str(base_dir / "snaps")
    assert merged.sources["local"]["root"] == str(base_dir / "raw")
    assert merged.sources["var_root"]["root"] == "${DYNAMIC}/raw"
    assert merged.destinations["out"]["root"] == str(base_dir / "out")

    with open_sources(merged, environ={"API_TIMEOUT": "15", "API_CONCURRENCY": "6"}) as sources:
        assert sources.policies["api"].timeout_s == 15.0
        assert sources.limits["api"]._value == 6  # noqa: SLF001 -- checking configured semaphore count
        assert sources.policies["custom"].whole is True
        assert sources.policies["custom"].sparse is True

    vars_no_alert = variables(base_env, snapshot_root=False)
    assert "SLACK_WEBHOOK" not in vars_no_alert.secrets
    vars_with_alert = variables(base_env, snapshot_root=False, alerting=True)
    assert "SLACK_WEBHOOK" in vars_with_alert.secrets
    assert "ALERT_CHANNEL" in vars_with_alert.plain
