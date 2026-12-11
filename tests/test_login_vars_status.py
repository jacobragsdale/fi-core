"""An MSSQL login builds a secure connection string; variables classify fail-closed; the termination log keeps its rule."""

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from fi_core._vars import find_vars, is_secret, substitute
from fi_core.drivers._login import Login, connection_string, quote, target
from fi_core.errors import ExitCode
from fi_core.status import MAX_BYTES, STATUS_PATH_ENV, Status, Tracker, read_status, write_status

WAREHOUSE = {"server": "sql.contoso.com", "database": "warehouse"}


@pytest.mark.parametrize(("value", "expected"), [("plain", "plain"), ("a;b", "{a;b}"), ("x}y", "{x}}y}"), (" pad", "{ pad}")])
def test_odbc_values_are_quoted_only_where_needed(value: str, expected: str) -> None:
    assert quote(value) == expected


@pytest.mark.parametrize("value", ["a\x00b", "a\rb", "a\nb"])
def test_control_characters_are_refused(value: str) -> None:
    with pytest.raises(ValueError, match="NUL, CR, or LF"):
        quote(value)


def test_the_default_login_is_entra_and_encrypted() -> None:
    assert connection_string(WAREHOUSE) == "Server=sql.contoso.com;Database=warehouse;Authentication=ActiveDirectoryDefault;Encrypt=yes;TrustServerCertificate=no"


def test_sql_auth_is_inferred_from_credentials_and_escapes_them() -> None:
    built = connection_string({**WAREHOUSE, "port": "1433", "user": "reader", "password": "p;w}d"})
    assert built == "Server=sql.contoso.com,1433;Database=warehouse;UID=reader;PWD={p;w}}d};Encrypt=yes;TrustServerCertificate=no"


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"auth": "entra", "user": "x"}, "does not take a user or password"),
        ({"auth": "sql", "user": "x"}, "needs both a non-empty user and a non-empty password"),
        ({"auth": "kerberos"}, "auth"),
        ({"port": 70000}, "port"),
        ({"server": " "}, "must not be blank"),
        ({"encrypt": "maybe"}, "encrypt"),
        ({"options": {"Encrypt": "no"}}, "would override the target"),
        ({"options": {"bad key": "x"}}, "letters, digits, and underscores"),
        ({"connection_string": "Server=x", "server": "y"}, "use one form or the other"),
    ],
)
def test_a_login_that_breaks_a_rule_is_refused(fields: dict[str, object], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        connection_string({**WAREHOUSE, **fields})


def test_spellings_of_encrypt_trust_and_options() -> None:
    login = Login.model_validate({**WAREHOUSE, "auth": "integrated", "encrypt": False, "trust_server_certificate": "yes", "options": {"ApplicationName": "contoso", "Retries": 3, "MARS": True}})
    assert login.connection_string() == "Server=sql.contoso.com;Database=warehouse;Trusted_Connection=yes;Encrypt=no;TrustServerCertificate=yes;ApplicationName=contoso;Retries=3;MARS=yes"


def test_a_write_block_inherits_the_target_and_tls_but_never_a_credential() -> None:
    parent = {**WAREHOUSE, "trust_server_certificate": True, "user": "reader", "password": "r"}
    assert connection_string({"user": "writer", "password": "w"}, parent=parent) == ("Server=sql.contoso.com;Database=warehouse;UID=writer;PWD=w;Encrypt=yes;TrustServerCertificate=yes")
    assert "Authentication=ActiveDirectoryMSI" in connection_string({"auth": "entra_msi"}, parent=parent)
    assert connection_string({"ledger": "x"}, parent=parent) == connection_string(parent)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Server=sql.contoso.com;Database=warehouse;UID=u;PWD=secret", "sql.contoso.com, database warehouse"),
        ("Data Source={sql;x};PWD=secret", "sql;x, database <unknown>"),
        ("garbage", "<unknown>, database <unknown>"),
    ],
)
def test_the_target_never_shows_a_credential(raw: str, expected: str) -> None:
    assert target(raw) == expected


@pytest.mark.parametrize("name", ["CONTOSO_THING", "DB_PASSWORD", "API_TOKEN", "WAREHOUSE_HOST_KEY"])
def test_unknown_or_sensitive_variables_are_secret(name: str) -> None:
    assert is_secret(name)


def test_safe_names_suffixes_and_keys_are_plain_but_indicators_win() -> None:
    assert not is_secret("FI_ENVIRONMENT")
    assert not is_secret("WAREHOUSE_HOST")
    assert not is_secret("CONTOSO_THING", key_path="sources.warehouse.host")
    assert is_secret("CONTOSO_THING", key_path="sources.warehouse.password")
    assert not is_secret("CONTOSO_THING", extra_plain={"CONTOSO_THING"})


def test_a_variable_secret_anywhere_is_only_a_secret() -> None:
    plain, secrets = find_vars({"host": "${DB_HOST}", "nested": [{"password": "${DB_HOST}"}, "${OTHER}"]})
    assert (plain, secrets) == (set(), {"DB_HOST", "OTHER"})


def test_substitute_names_every_missing_variable_once_and_skips_keys() -> None:
    assert substitute({"a": ["${X}"], "write": {"p": "${MISSING}"}}, where="w", environ={"X": "1"}, skip_keys=("write",)) == {"a": ["1"], "write": {"p": "${MISSING}"}}
    with pytest.raises(LookupError, match=r"w needs \$\{A\}, \$\{B\}, which are not set"):
        substitute("${A}${B}${A}", where="w", environ={})


def test_each_phase_is_written_whole_and_reads_back(tmp_path: Path) -> None:
    log = tmp_path / "termination-log"
    tracker = Tracker("contoso-framework", "prices", partition="2026-12-05", path=log)
    started = tracker.start()
    assert read_status(log.read_text()) == started
    assert tracker.loaded("r1").run_id == "r1"
    assert tracker.publishing().side_effects == "unknown"
    done = tracker.done(ExitCode.OK, side_effects="committed", summary="1,204 rows")
    assert read_status(log.read_text()) == done
    assert (done.phase, done.outcome, done.exit_code, done.side_effects, done.run_id) == ("done", "ok", 0, "committed", "r1")


def test_a_failure_while_publishing_stays_unknown_and_keeps_how_to_recover(tmp_path: Path) -> None:
    tracker = Tracker("contoso-framework", "prices", path=tmp_path / "log", recover_cmd="resume prices")
    tracker.publishing()
    failed = tracker.done(ExitCode.PARTIAL_PUBLISH, summary="lost connection")
    assert (failed.outcome, failed.exit_code, failed.side_effects, failed.recover_cmd) == ("partial_publish", 6, "unknown", "resume prices")


def test_a_failure_before_publishing_has_no_side_effects(tmp_path: Path) -> None:
    tracker = Tracker("contoso-framework", "prices", path=tmp_path / "log")
    tracker.loaded("r1")
    assert tracker.done(ExitCode.NOT_READY).side_effects == "none"


def test_a_long_summary_is_cut_to_fit(tmp_path: Path) -> None:
    status = Status(framework="contoso-framework", job="prices", phase="done", side_effects="none", outcome="ok", exit_code=0, summary="é" * 5000)
    assert write_status(status, path=tmp_path / "log")
    text = (tmp_path / "log").read_text(encoding="utf-8").strip()
    assert len(text.encode()) <= MAX_BYTES
    assert read_status(text).summary.endswith("...")


def test_the_path_comes_from_the_variable_and_blank_means_nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status = Status(framework="contoso-framework", job="prices", phase="started", side_effects="none")
    monkeypatch.setenv(STATUS_PATH_ENV, str(tmp_path / "status.json"))
    assert write_status(status)
    assert read_status((tmp_path / "status.json").read_text()) == status
    monkeypatch.setenv(STATUS_PATH_ENV, " ")
    assert not write_status(status)


@pytest.mark.parametrize(
    "option",
    [
        "ServerCertificate",
        "HostNameInCertificate",
        "Failover_Partner",
        "FailoverPartner",
        "AccessToken",
        "SaveFile",
        "ServerSPN",
        "TrustedConnection",
        "IntegratedSecurity",
        "NetworkAddress",
        "DataSource",
        "InitialCatalog",
        "UserID",
    ],
)
def test_reserved_odbc_aliases_are_refused(option: str) -> None:
    with pytest.raises(ValueError, match="would override the target"):
        connection_string({**WAREHOUSE, "options": {option: "x"}})


def test_sensitive_indicators_and_adls_url_query_vars_are_secret() -> None:
    assert is_secret("ADLS_SAS_ROOT")
    assert is_secret("BLOB_SIG_ROOT")
    assert is_secret("ADO_PAT_HOST")
    assert is_secret("API_JWT_HOST")
    assert not is_secret("DATA_PATH")  # _PATH suffix must not collide with PAT token indicator

    plain, secrets = find_vars({"root": "abfss://c@${LAKE_HOST}.dfs.core.windows.net/runs?sig=${QUERY_HOST}&sv=2025"})
    assert plain == {"LAKE_HOST"}
    assert secrets == {"QUERY_HOST"}


def test_status_validation_long_recover_cmd_and_tracker_warnings(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(ValidationError, match="unsupported status schema_version"):
        Status(schema_version=99, framework="contoso-framework", job="prices", phase="started", side_effects="none")
    with pytest.raises(ValidationError, match="must set both outcome and exit_code"):
        Status(framework="contoso-framework", job="prices", phase="done", side_effects="none")
    with pytest.raises(ValidationError, match="must not set outcome or exit_code"):
        Status(framework="contoso-framework", job="prices", phase="started", side_effects="none", outcome="ok", exit_code=0)

    huge = Status(framework="contoso-framework", job="prices", phase="done", side_effects="unknown", outcome="partial_publish", exit_code=6, summary="x" * 1000, recover_cmd="resume " + "y" * 3000)
    dumped = huge.to_json(max_bytes=512)
    assert len(dumped.encode()) <= 512
    parsed = read_status(dumped)
    assert parsed.summary == ""
    assert parsed.recover_cmd is not None
    assert parsed.recover_cmd.endswith("...")

    nested = tmp_path / "deep" / "status.json"
    assert write_status(huge, path=nested)
    assert len(nested.read_bytes()) <= MAX_BYTES

    tracker = Tracker("contoso-framework", "prices", path=tmp_path / "t.json")
    tracker.done(ExitCode.OK, side_effects="committed")
    assert tracker.publishing().side_effects == "unknown"
    tracker.done(ExitCode.PARTIAL_PUBLISH, side_effects="partial")
    assert tracker.publishing().side_effects == "partial"

    unwritable = tmp_path / "is_a_dir"
    unwritable.mkdir()
    failing_tracker = Tracker("contoso-framework", "prices", path=unwritable)
    with caplog.at_level(logging.WARNING, logger="fi_core.status"):
        failing_tracker.start()
    assert "could not write status" in caplog.text
