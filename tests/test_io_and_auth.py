import json
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
import pandas as pd
import pyarrow as pa
import pytest

from fi_core import cli, io
from fi_core.auth import (
    KeyVaultEnviron,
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
from fi_core.environments import KeyVaultConfig, merge, read, variables
from fi_core.errors import ContractError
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
