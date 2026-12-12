import json
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated

import httpx
import pandas as pd
import pyarrow as pa
import pytest
from pydantic import AfterValidator

from fi_core import __version__, auth, cli, io
from fi_core.auth import (
    KeyVaultEnviron,
    assert_no_desktop,
    assert_outside_git_repo,
    desktop_opt_in_active,
    entra_token_provider,
    read_opt_in_marker,
    remove_opt_in_marker,
    resolve_environ,
    var_to_secret_name,
    write_opt_in_marker,
)
from fi_core.data import Agg, Dataset, Format, Provider, Row, arrow_schema
from fi_core.data.layers import SnapshotLayer
from fi_core.data.shadow import ShadowReport
from fi_core.environments import KeyVaultConfig, merge, read, variables
from fi_core.errors import ContractError, ExitCode
from fi_core.http import build_client, tls_context
from fi_core.storage import Root
from fi_core.testing import audit_no_io


class Position(Row):
    portfolio_id: str
    item_id: str
    amount: Annotated[float, Format("money", 2, currency="USD"), Agg("sum")]


class Score(Row):
    item_id: str
    score: Annotated[float, Format("number", 2), Agg("mean")]


@dataclass
class _FakeFetcher:
    secrets: dict[str, str]
    calls: list[str]

    def get_secret(self, name: str) -> str | None:
        self.calls.append(name)
        return self.secrets.get(name)


@dataclass
class _FakeToken:
    token: str


@dataclass
class _FakeCredential:
    counter: int = 0

    def get_token(self, *scopes: str) -> _FakeToken:
        self.counter += 1
        return _FakeToken(f"tok-{self.counter}-{scopes[0]}")


def test_io_load_load_arrow_load_many_session_explain_and_guards(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "fixture.json").write_text(json.dumps({"as_of_date": "2026-12-10"}), encoding="utf-8")
    pd.DataFrame({"portfolio_id": ["P1", "P2"], "item_id": ["A", "B"], "amount": [10.0, 20.0]}).to_csv(fixture / "positions.csv", index=False)
    pd.DataFrame({"item_id": ["A", "B"], "score": [1.5, 2.5]}).to_csv(fixture / "scores.csv", index=False)

    positions = Dataset("positions", Position, key=("portfolio_id", "item_id"), per="portfolio_id", source="wh", query="SELECT * FROM p WHERE dt = %(as_of_date)s")
    scores = Dataset("scores", Score, key=("item_id",), needs={"item_ids": list[str]}, source="wh", query="SELECT * FROM s WHERE id IN (%(item_ids)s)")

    df = io.load(positions, data=fixture, portfolios=["P1"])
    assert list(df["portfolio_id"]) == ["P1"]

    table = io.load_arrow(positions, data=fixture, portfolios=["P1"])
    assert table.schema == arrow_schema(Position)
    assert table.num_rows == 1

    many = io.load_many({"positions": positions, "scores": scores.given(item_ids=positions["item_id"])}, data=fixture, portfolios=["P1"])
    assert set(many) == {"positions", "scores"}
    assert list(many["positions"]["portfolio_id"]) == ["P1"]

    with pytest.raises(ValueError, match=r"positions.*before.*after"):
        io.load_many({"before": positions.file(tmp_path / "before.csv"), "after": positions.file(tmp_path / "after.csv")})
    # Notebook-style session (manual close across cells)
    sess = io.session(data=fixture)
    try:
        out = sess.load(positions, portfolios=["P2"])
        assert list(out["portfolio_id"]) == ["P2"]
        explained = sess.explain(positions, portfolios=["P2"])
        assert explained.layer is not None
        assert "answered by layer" in explained.summary()
    finally:
        sess.close()

    with pytest.raises(RuntimeError, match="closed"):
        sess.load(positions)

    # Typo guard
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        io.load(positions, data=fixture, as_off="2026-12-10")

    # Pre-fetch SQL bind guard (without layer)
    env_toml = tmp_path / "environments.toml"
    env_toml.write_text('[environments.dev.sources.wh]\nkind = "mssql"\nserver = "sql.contoso.com"\ndatabase = "wh"\nuser = "${WH_U}"\npassword = "${WH_P}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="binds as_of_date: pass as_of="):
        io.load(positions, environments=env_toml, environment="dev")

    exp = io.explain(positions, environments=env_toml, environment="dev", as_of="2026-12-10", portfolios=["P1"])
    assert exp.source == "wh"
    assert exp.source_target == "sql.contoso.com/wh"
    assert exp.required_vars == {"WH_P": False, "WH_U": False}
    assert "MISSING" in exp.summary()


def test_io_compare_returns_shadow_report(tmp_path: Path) -> None:
    (tmp_path / "v1.csv").write_text("item_id,score\nA,1.0\nB,2.0\n", encoding="utf-8")
    (tmp_path / "v2.csv").write_text("item_id,score\nA,1.0\nB,2.5\n", encoding="utf-8")
    ds = Dataset("scores", Score, key=("item_id",), providers={"v1": Provider("file", tmp_path / "v1.csv"), "v2": Provider("file", tmp_path / "v2.csv")})
    report = io.compare(ds, "v1", "v2")
    assert not report.ok
    assert report.value_diffs == 1
    assert "1 value diffs" in report.summary()


def test_snapshot_layer_filters_by_per_column_with_row_groups(tmp_path: Path) -> None:
    snap = Root.at(tmp_path / "run_1")
    (snap / "run.json").write_bytes(json.dumps({"as_of_date": "2026-12-10"}).encode())
    schema = arrow_schema(Position)
    rows = [{"portfolio_id": f"P{i:02d}", "item_id": "A", "amount": float(i)} for i in range(12)]
    table = pa.Table.from_pylist(rows, schema=schema)
    (snap / "inputs" / "positions.parquet").write_arrow_table(table, row_group_size=3)

    ds = Dataset("positions", Position, key=("portfolio_id", "item_id"), per="portfolio_id", source="file", query="unused")
    layer = SnapshotLayer(snap)
    subset, _ = layer.read(ds, lambda _: (_ for _ in ()).throw(AssertionError("should not fetch")), portfolios=["P02", "P09"])
    assert sorted(subset["portfolio_id"].tolist()) == ["P02", "P09"]

    empty_df, _ = layer.read(ds, lambda _: (_ for _ in ()).throw(AssertionError("should not fetch")), portfolios=[])
    assert len(empty_df) == 0


def test_package_environments_base_dir_merge_and_split_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "contoso_sample_pkg"
    (pkg / "fixtures").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "fixtures" / "scores.csv").write_text("item_id,score\nA,4.0\n", encoding="utf-8")
    (pkg / "environments.toml").write_text(
        '[environments.sample]\ndata = ["fixtures"]\nkeyvault = "https://kv-contoso-quant-ro.vault.azure.net"\n'
        '[environments.sample.sources.wh]\nkind = "mssql"\nserver = "s"\ndatabase = "d"\nuser = "${RO_USER}"\npassword = "${RO_PWD}"\n'
        '[environments.sample.sources.wh.write]\nuser = "${WR_USER}"\npassword = "${WR_PWD}"\n'
        '[environments.sample.destinations.oms]\nkind = "http"\nurl = "https://oms.contoso.com"\nheaders = { "X-Key" = "${OMS_KEY}" }\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    base_env = read("contoso_sample_pkg:environments.toml", "sample")
    assert base_env.base == pkg
    assert base_env.data == (pkg / "fixtures",)
    assert base_env.keyvault == KeyVaultConfig(url="https://kv-contoso-quant-ro.vault.azure.net")

    ds = Dataset("scores", Score, key=("item_id",), source="wh", query="SELECT 1")
    loaded = io.load(ds, environments="contoso_sample_pkg:environments.toml", environment="sample")
    assert list(loaded["item_id"]) == ["A"]

    found = variables(base_env, source_writes=True)
    assert sorted({*found.plain, *found.secrets} - set(found.write_only)) == ["RO_PWD", "RO_USER"]
    assert found.write_only == ("OMS_KEY", "WR_PWD", "WR_USER")

    overlay_path = tmp_path / "overlay.toml"
    overlay_path.write_text('[environments.sample.sources.wh]\nkind = "http"\nurl = "https://api.contoso.com"\n', encoding="utf-8")
    merged = merge(base_env, read(overlay_path, "sample"))
    assert merged.sources["wh"] == {"kind": "http", "url": "https://api.contoso.com"}
    assert "oms" in merged.destinations


def test_keyvault_environ_opt_in_markers_and_entra_token_hook(tmp_path: Path) -> None:
    assert var_to_secret_name("WAREHOUSE_PASSWORD") == "warehouse-password"
    assert var_to_secret_name("WAREHOUSE_PASSWORD", {"WAREHOUSE_PASSWORD": "wh-ro-pwd"}) == "wh-ro-pwd"

    fetcher = _FakeFetcher(secrets={"warehouse-password": "s3cr3t"}, calls=[])
    kv_env = KeyVaultEnviron({"EXISTING": "from-env"}, fetcher)
    assert kv_env["EXISTING"] == "from-env"
    assert kv_env["WAREHOUSE_PASSWORD"] == "s3cr3t"
    assert kv_env["WAREHOUSE_PASSWORD"] == "s3cr3t"  # served from in-memory cache
    assert "NOT_IN_VAULT" not in kv_env
    assert "NOT_IN_VAULT" not in kv_env  # negative cache prevents repeated calls
    assert fetcher.calls == ["warehouse-password", "not-in-vault"]

    fetcher.secrets["warehouse-password"] = "rotated"
    assert kv_env.refresh("WAREHOUSE_PASSWORD") == "rotated"
    assert kv_env["WAREHOUSE_PASSWORD"] == "rotated"

    # Marker refuses git work tree
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git repository"):
        assert_outside_git_repo(repo / "sub" / "marker.json")

    marker = tmp_path / "profile" / "desktop-auth.json"
    written = write_opt_in_marker(client_id="cid", tenant_id="tid", marker_path=marker)
    assert written == marker
    assert read_opt_in_marker(marker) == {"client_id": "cid", "mode": "desktop", "tenant_id": "tid"}
    # Without fi-core[desktop] installed, opt-in stays fail-closed False
    assert not desktop_opt_in_active(marker_path=marker)
    assert resolve_environ("https://kv.vault.azure.net", base={"A": "1"}, marker_path=marker) == {"A": "1"}
    injected = resolve_environ("https://kv.vault.azure.net", base={"A": "1"}, fetcher=fetcher)
    assert injected["WAREHOUSE_PASSWORD"] == "rotated"
    assert remove_opt_in_marker(marker_path=marker) is True
    assert remove_opt_in_marker(marker_path=marker) is False

    # HTTP bearer token hook & OS truststore context
    assert tls_context() is not None
    cred = _FakeCredential()
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["Authorization"])
        return httpx.Response(200, json=[])

    with build_client("https://api.contoso.com", transport=httpx.MockTransport(handler), token_provider=entra_token_provider("api://contoso/.default", credential=cred)) as client:
        client.get("/v1/ping")
        client.get("/v1/ping")
    assert seen_auth == ["Bearer tok-1-api://contoso/.default", "Bearer tok-2-api://contoso/.default"]


def test_audit_no_io_blocks_sockets_and_subprocesses() -> None:
    with audit_no_io():
        with pytest.raises(ContractError, match=r"blocked I/O event socket\.getaddrinfo"):
            socket.getaddrinfo("localhost", 80)
        with pytest.raises(ContractError, match=r"blocked I/O event subprocess\.Popen"):
            subprocess.run([sys.executable, "-c", "pass"], check=False)
    # After exiting, normal calls succeed
    result = subprocess.run([sys.executable, "-c", "pass"], check=False)
    assert result.returncode == 0


def test_ficore_cli_status_and_doctor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["auth", "status"]) == 0
    assert "desktop Key Vault lookup active" in capsys.readouterr().out

    env_toml = tmp_path / "environments.toml"
    env_toml.write_text('[environments.dev.sources.local]\nkind = "file"\nroot = "."\n', encoding="utf-8")
    assert cli.main(["doctor", "--environments", str(env_toml), "--environment", "dev"]) == 0
    out = capsys.readouterr().out
    assert "TLS trust store: OK" in out
    assert "Preflight: OK" in out


def test_io_http_and_named_file_skip_sql_checks_load_many_uses_env_data_and_explain_sanitizes(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "scores.csv").write_text("item_id,score\nA,3.5\n", encoding="utf-8")
    (tmp_path / "env_data").mkdir()
    (tmp_path / "env_data" / "fixture.json").write_text(json.dumps({"as_of_date": "2026-12-10"}), encoding="utf-8")
    (tmp_path / "env_data" / "scores.csv").write_text("item_id,score\nA,4.0\n", encoding="utf-8")
    (tmp_path / "sql").mkdir()
    (tmp_path / "sql" / "positions.sql").write_text("SELECT * FROM p WHERE dt = %(as_of_date)s", encoding="utf-8")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / ".env").write_text("API_KEY=from_dotenv\n", encoding="utf-8")

    env_toml = tmp_path / "environments.toml"
    env_toml.write_text(
        "[environments.dev]\n"
        'data = ["env_data"]\n'
        '[environments.dev.sources.landing]\nkind = "file"\nroot = "raw"\n'
        '[environments.dev.sources.api]\nkind = "http"\nurl = "https://user:pass@api.contoso.com/v1?sig=SECRET"\nheaders = { "X-Key" = "${API_KEY}" }\n'
        '[environments.dev.sources.conn]\nkind = "mssql"\nconnection_string = "Server=sql.contoso.com;Database=wh;UID=u;PWD=SECRET"\n'
        '[environments.sql_only.sources.conn]\nkind = "mssql"\nconnection_string = "Server=sql.contoso.com;Database=wh;UID=u;PWD=SECRET"\n',
        encoding="utf-8",
    )

    # Named file source with colon in path never triggers SQL bind checks
    named_file_ds = Dataset("scores_raw", Score, key=("item_id",), source="landing", query="scores.csv")
    loaded = io.load(named_file_ds, environments="environments.toml", environment="dev", env_file="secrets/.env", base_dir=tmp_path)
    assert loaded["score"].tolist() == [3.5]

    # HTTP source with `:latest` in path does not raise SQL bind error; explain strips userinfo & query
    http_ds = Dataset("api_scores", Score, key=("item_id",), source="api", query="/v1/scores:latest")
    exp_http = io.explain(http_ds, environments="environments.toml", environment="dev", env_file="secrets/.env", base_dir=tmp_path)
    assert exp_http.source_target == "https://api.contoso.com/v1"
    assert exp_http.sql is None
    assert exp_http.required_vars == {"API_KEY": True}

    # connection_string target in explain uses _login.target() (never leaks PWD)
    sql_ds = Dataset("pos_sql", Position, key=("portfolio_id", "item_id"), source="conn", query="sql/positions.sql")
    exp_sql = io.explain(sql_ds, environments="environments.toml", environment="sql_only", base_dir=tmp_path)
    assert exp_sql.source_target == "sql.contoso.com, database wh"
    assert "SECRET" not in (exp_sql.source_target or "")
    assert exp_sql.sql is not None
    assert "%(as_of_date)s" in exp_sql.sql

    # Relative .sql path resolved against base_dir triggers SQL bind check
    with pytest.raises(ValueError, match="binds as_of_date: pass as_of="):
        io.load(sql_ds, environments="environments.toml", environment="sql_only", base_dir=tmp_path)

    # load_many derives as_of from environment.data and parses ISO date strings in scope
    seen_dates: list[date] = []

    def check_date(_frame: pd.DataFrame, as_of_date: date) -> None:
        seen_dates.append(as_of_date)

    env_scores = Dataset("scores", Score, key=("item_id",), source="api", query="/v1/scores", check=check_date)
    many = io.load_many({"scores": env_scores}, environments=env_toml, environment="dev")
    assert many["scores"]["score"].tolist() == [4.0]
    assert seen_dates == [date(2026, 12, 10)]

    seen_dates.clear()
    io.load_many({"scores": env_scores}, environments=env_toml, environment="dev", scope={"as_of_date": "2026-12-11"})
    assert seen_dates == [date(2026, 12, 11)]

    # Plain file passed as data= is rejected
    plain_file = tmp_path / "not_a_dir.csv"
    plain_file.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="neither a folder nor a saved run"):
        io.load(env_scores, data=plain_file)


def test_io_compare_atol_rtol_cache_and_on_shadow(tmp_path: Path) -> None:
    (tmp_path / "v1.csv").write_text("item_id,score\nA,100.0\n", encoding="utf-8")
    (tmp_path / "v2.csv").write_text("item_id,score\nA,100.5\n", encoding="utf-8")
    ds = Dataset("scores", Score, key=("item_id",), providers={"v1": Provider("file", tmp_path / "v1.csv"), "v2": Provider("file", tmp_path / "v2.csv")}, cacheable=True)

    assert io.compare(ds, "v1", "v2", atol=0.5).ok
    assert io.compare(ds, "v1", "v2", rtol=0.01).ok
    assert not io.compare(ds, "v1", "v2", atol=0.1).ok

    reports: list[ShadowReport] = []
    env_toml = tmp_path / "env.toml"
    env_toml.write_text('[environments.dev.providers]\nscores = { primary = "v1", shadow = "v2", atol = 1.0 }\n', encoding="utf-8")
    df = io.load(ds, environments=env_toml, environment="dev", on_shadow=reports.append, deadline_s=30.0, fresh=True)
    assert df["score"].tolist() == [100.0]
    assert len(reports) == 1
    assert reports[0].ok


def test_auth_device_code_marker_assert_no_desktop_and_thread_safety(tmp_path: Path) -> None:
    assert_no_desktop()
    marker = tmp_path / "profile" / "desktop-auth.json"
    write_opt_in_marker(client_id="cid", device_code=True, marker_path=marker)
    assert read_opt_in_marker(marker) == {"client_id": "cid", "device_code": "true", "mode": "desktop"}

    fetcher = _FakeFetcher(secrets={"s-1": "v1", "s-2": "v2"}, calls=[])
    kv_env = KeyVaultEnviron({}, fetcher)
    results: list[str] = []

    def worker(key: str) -> None:
        results.append(kv_env[key])

    threads = [threading.Thread(target=worker, args=("S_1" if i % 2 == 0 else "S_2",)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["v1"] * 5 + ["v2"] * 5
    assert sorted(fetcher.calls) == ["s-1", "s-2"]


def test_ficore_cli_version_check_no_desktop_doctor_json_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main(["--version"])
    assert exited.value.code == 0
    assert __version__ in capsys.readouterr().out

    assert cli.main(["auth", "check-no-desktop"]) == int(ExitCode.OK)
    assert "not installed" in capsys.readouterr().out

    (tmp_path / ".env").write_text("FI_ENVIRONMENTS=environments.toml\nFI_ENVIRONMENT=dev\nCONTOSO_HOST=api.contoso.com\n", encoding="utf-8")
    (tmp_path / "environments.toml").write_text(
        '[environments.dev.sources.api]\nkind = "http"\nurl = "https://${CONTOSO_HOST}"\n'
        '[environments.dev.destinations.orders]\nkind = "http"\nurl = "https://orders.contoso.com"\nheaders = { "X-Key" = "${ORDERS_KEY}" }\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FI_ENVIRONMENTS", raising=False)
    monkeypatch.delenv("FI_ENVIRONMENT", raising=False)
    monkeypatch.delenv("CONTOSO_HOST", raising=False)
    monkeypatch.delenv("ORDERS_KEY", raising=False)

    # Missing destination secret causes non-zero exit and reports .env + MISSING in JSON
    code = cli.main(["doctor", "--json"])
    assert code == int(ExitCode.ERROR)
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["variables"]["CONTOSO_HOST"] == ".env"
    assert report["write_only_variables"]["ORDERS_KEY"] == "MISSING"
    assert any("ORDERS_KEY" in issue for issue in report["preflight_issues"])

    # With ORDERS_KEY in process env, doctor succeeds and reports env vs .env
    monkeypatch.setenv("ORDERS_KEY", "ok-key")
    assert cli.main(["doctor", "--json"]) == int(ExitCode.OK)
    ok_report = json.loads(capsys.readouterr().out)
    assert ok_report["ok"] is True
    assert ok_report["write_only_variables"]["ORDERS_KEY"] == "env"

    # Explicit missing --env-file returns clean error code without traceback
    assert cli.main(["doctor", "--env-file", "does-not-exist.env", "--json"]) == int(ExitCode.ERROR)
    err_report = json.loads(capsys.readouterr().out)
    assert err_report["ok"] is False
    assert "does-not-exist.env" in err_report["error"]


def test_load_many_with_portfolios_none_returns_all_rows_and_load_arrow_patches_with_as_of_check(tmp_path: Path) -> None:
    seen_dates: list[date] = []
    calls = 0

    def _upper(value: str) -> str:
        nonlocal calls
        calls += 1
        return value.upper()

    class Pos(Row):
        portfolio_id: str
        item_id: Annotated[str, AfterValidator(_upper)]

    def _check(df: pd.DataFrame, as_of: date) -> None:
        assert len(df) > 0
        seen_dates.append(as_of)

    positions = Dataset("positions", Pos, key=("portfolio_id", "item_id"), per="portfolio_id", source="db", query="SELECT 1", check=_check)
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "positions.csv").write_text("portfolio_id,item_id\nP1,a\nP2,b\n", encoding="utf-8")
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "positions.csv").write_text("portfolio_id,item_id\nP1,c\n", encoding="utf-8")

    many = io.load_many({"positions": positions}, as_of="2026-12-01", data=fixture)
    assert len(many["positions"]) == 2
    assert seen_dates == [date(2026, 12, 1)]

    calls = 0
    seen_dates.clear()
    table = io.load_arrow(positions, as_of="2026-12-01", data=fixture, patches=patches)
    assert table.num_rows == 3
    assert seen_dates == [date(2026, 12, 1), date(2026, 12, 1)]
    assert calls == 3  # 2 initial rows + 1 patch row (no double AfterValidator)


def test_module_installed_handles_missing_parent_namespace() -> None:
    assert auth._module_installed("nonexistent_parent_xyz.child") is False  # noqa: SLF001 -- direct unit test for namespace guard
    auth.assert_no_desktop()
