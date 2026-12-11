"""Logging, the variables a run reads, the deployment manifest, and the import check."""

import json
import logging
import re
from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from fi_core import logs
from fi_core.data import Dataset, Provider, Row, ShadowRoute
from fi_core.environments import SELECTORS, Environment, variables
from fi_core.errors import ContractError, InvalidData, NotReady, RunError
from fi_core.manifest import JobManifest, Manifest, repo_name, repo_root, scheduled, used_sources, write_manifest
from fi_core.meta import Asset, Meta, Owner, Schedule, Sla
from fi_core.testing import check_imports


@pytest.fixture
def root_handlers() -> Generator[None]:
    """`setup` replaces the root logger's handlers: put back pytest's."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def record(message: str, **extra: object) -> logging.LogRecord:
    entry = logging.LogRecord("fi_core.test", logging.INFO, __file__, 1, message, None, None)
    vars(entry).update(extra)
    return entry


@pytest.mark.usefixtures("root_handlers")
def test_setup_reads_its_prefix_and_includes_fi_core_and_the_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTOSO_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CONTOSO_LOG_FORMAT", "json")

    logs.setup(env_prefix="CONTOSO_LOG_", packages=("contoso_models",))

    assert logs.included()[0] == "fi_core"
    assert "contoso_models" in logs.included()
    assert logging.getLogger("contoso_models").level == logging.DEBUG
    assert isinstance(logging.getLogger().handlers[0].formatter, logs.JsonFormatter)


@pytest.mark.usefixtures("root_handlers")
def test_setup_reads_explicit_environ_with_fi_log_fallback_without_touching_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTOSO_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("FI_LOG_FORMAT", "json")

    logs.setup(env_prefix="CONTOSO_LOG_", packages=("contoso_models",), environ={"FI_LOG_LEVEL": "DEBUG", "CONTOSO_LOG_FORMAT": "text"})

    assert logging.getLogger("contoso_models").level == logging.DEBUG
    assert isinstance(logging.getLogger().handlers[0].formatter, logs.TextFormatter)


@pytest.mark.usefixtures("root_handlers")
def test_bad_settings_raise_after_configuring_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTOSO_LOG_LEVEL", "LOUD")

    with pytest.raises(ValueError, match="level"):
        logs.setup(env_prefix="CONTOSO_LOG_", default_format="text")

    assert isinstance(logging.getLogger().handlers[0].formatter, logs.TextFormatter)


def test_a_json_record_carries_bound_fields_its_extras_and_its_error() -> None:
    logs.bind(run_id="r1")
    try:
        msg = "bad prices"
        raise InvalidData(msg)  # noqa: TRY301 -- the error the record describes
    except InvalidData as error:
        error.add_note("while loading prices")
        failed = record("load failed", dataset="prices")
        failed.exc_info = (type(error), error, error.__traceback__)
    with logs.fields(portfolio="P1"):
        entry = json.loads(logs.JsonFormatter().format(failed))

    assert entry["run_id"] == "r1"
    assert entry["portfolio"] == "P1"
    assert entry["dataset"] == "prices"
    assert entry["error"] == "fi_core.errors.InvalidData: bad prices"
    assert entry["notes"] == ["while loading prices"]
    assert "Traceback" in entry["traceback"]


def test_a_text_line_is_time_level_message_and_fields_without_the_bound_ones_or_the_logger() -> None:
    logs.bind(run_id="r1")
    with logs.fields(portfolio="P1"):
        line = logs.TextFormatter().format(record("loaded", dataset="prices", rows=3, note="two words"))

    time, rest = line.split(" ", 1)
    assert re.fullmatch(r"\d\d:\d\d:\d\d", time)
    assert rest == 'INFO loaded portfolio=P1 dataset=prices rows=3 note="two words"'


def test_a_text_line_ends_with_the_traceback() -> None:
    try:
        msg = "bad prices"
        raise ValueError(msg)  # noqa: TRY301 -- the error the record shows
    except ValueError as error:
        failed = record("load failed")
        failed.exc_info = (type(error), error, error.__traceback__)

    first, *rest = logs.TextFormatter().format(failed).splitlines()

    assert first.endswith(" INFO load failed")
    assert rest[0] == "Traceback (most recent call last):"
    assert rest[-1] == "ValueError: bad prices"


def test_an_outcome_is_one_warning_line_with_its_notes(caplog: pytest.LogCaptureFixture) -> None:
    error = NotReady("prices have not landed")
    error.add_note("as of 2026-11-05")

    logs.failure(logging.getLogger("fi_core.test"), "run stopped", error)

    (logged,) = caplog.records
    assert (logged.levelname, logged.getMessage(), logged.exc_info) == ("WARNING", "run stopped: prices have not landed; as of 2026-11-05", None)


@pytest.mark.parametrize("error", [RunError("a bug"), KeyError("price")], ids=["exit-1", "plain"])
def test_a_bug_is_an_error_with_its_traceback(caplog: pytest.LogCaptureFixture, error: BaseException) -> None:
    logs.failure(logging.getLogger("fi_core.test"), "run failed", error)

    (logged,) = caplog.records
    assert (logged.levelname, logged.getMessage()) == ("ERROR", "run failed")
    assert isinstance(logged.exc_info, tuple)
    assert logged.exc_info[1] is error


def test_timed_logs_once_the_block_ends_with_what_it_adds(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="fi_core.test")
    with logs.timed(logging.getLogger("fi_core.test"), "loaded", dataset="prices") as logged:
        logged["rows"] = 3

    assert caplog.records[-1].getMessage() == "loaded"
    assert vars(caplog.records[-1])["rows"] == 3
    assert "ms" in vars(caplog.records[-1])


def test_brief_shortens_a_long_list_only() -> None:
    assert logs.brief({"ids": ["A", "B", "C", "D"], "few": ("A",), "day": "2026-11-05"}) == {"ids": "4 ids: A, B, C, ...", "few": ("A",), "day": "2026-11-05"}


SOURCES = {
    "warehouse": {"kind": "mssql", "host": "${CONTOSO_DB_HOST}", "password": "${CONTOSO_DB_PWD}", "write": {"password": "${CONTOSO_DB_WRITE_PWD}"}},
    "unused": {"kind": "mssql", "host": "${UNUSED_HOST}"},
}


ENVIRONMENT = Environment(
    "prod",
    "environments.toml",
    sources=SOURCES,
    destinations={"lake": {"kind": "parquet", "root": "abfs://lake@contoso.dfs.core.windows.net/x", "key": "${CONTOSO_LAKE_KEY}"}},
    snapshot_root="${CONTOSO_SNAPSHOTS}",
)


@pytest.mark.parametrize(
    ("source_writes", "secrets"), [(False, ("CONTOSO_DB_PWD", "CONTOSO_LAKE_KEY")), (True, ("CONTOSO_DB_PWD", "CONTOSO_DB_WRITE_PWD", "CONTOSO_LAKE_KEY"))], ids=["read-only", "writes"]
)
def test_the_variables_are_those_of_what_the_run_uses(*, source_writes: bool, secrets: tuple[str, ...]) -> None:
    found = variables(ENVIRONMENT, sources=["warehouse"], destinations=["lake"], source_writes=source_writes, plain=(*SELECTORS, "CONTOSO_SNAPSHOT_ROOT"))

    assert found.plain == ("CONTOSO_DB_HOST", "CONTOSO_SNAPSHOTS", "CONTOSO_SNAPSHOT_ROOT", "FI_ENVIRONMENT", "FI_ENVIRONMENTS")
    assert found.secrets == secrets


def test_a_source_written_as_a_destination_asks_for_its_write_secrets() -> None:
    found = variables(ENVIRONMENT, sources=[], destinations=["warehouse"], snapshot_root=False)

    assert (found.plain, found.secrets) == (("CONTOSO_DB_HOST",), ("CONTOSO_DB_PWD", "CONTOSO_DB_WRITE_PWD"))


def test_write_only_variables_are_those_no_read_names() -> None:
    found = variables(ENVIRONMENT, source_writes=True, snapshot_root=False)

    assert found.write_only == ("CONTOSO_DB_WRITE_PWD", "CONTOSO_LAKE_KEY")
    assert "UNUSED_HOST" in found.plain


OWNER = Owner(team="Contoso Quant", primary="dana", email="quant@contoso.com")
JOB = JobManifest(name="prices", framework="contoso-framework", module="jobs.prices", args=("run", "prices"), produces=(Asset.table("warehouse", "prices"),), compute_profile="small")


def test_a_job_without_meta_is_itself_dated_by_its_partitioning() -> None:
    assert scheduled(JOB, None, args=lambda _: ()) == [JOB]
    assert scheduled(JOB.model_copy(update={"partitioning": "none"}), None, args=lambda _: ())[0].date_arg is None


def test_meta_overrides_the_frameworks_defaults_and_names_the_blast_radius() -> None:
    meta = Meta(owner=OWNER, runbook="Prices stop", sla="07:30", schedule="0 6 * * 1-5", compute_profile="large", retry_safe=True, partitioning="none")

    (job,) = scheduled(JOB, meta, args=lambda _: ())

    assert (job.schedule, job.compute_profile, job.retry_safe, job.partitioning, job.date_arg) == ("0 6 * * 1-5", "large", True, "none", None)
    assert (job.owner, job.sla, job.blast_radius) == (OWNER, meta.sla, ("warehouse.prices",))


def test_each_schedule_is_a_job_that_takes_its_own_settings_first() -> None:
    meta = Meta(
        owner=OWNER,
        runbook="Prices stop",
        sla="07:30",
        timeout_minutes=30,
        schedules=(Schedule(name="pm", consumes=("contoso.trades",)), Schedule(name="am", cron="0 6 * * 1-5", sla="06:30", compute_profile="large")),
    )

    am, pm = scheduled(JOB, meta, args=lambda schedule: ("run", "prices", "--params", schedule.params))

    assert (am.name, am.schedule, am.schedule_timezone, am.consumes, am.compute_profile, am.timeout_minutes) == ("prices_am", "0 6 * * 1-5", "America/New_York", (), "large", 30)
    assert am.sla is not None
    assert am.sla.deadline.hour == 6
    assert (pm.name, pm.schedule, pm.schedule_timezone, pm.consumes, pm.compute_profile, pm.sla) == ("prices_pm", None, None, (Asset.declared("contoso.trades"),), "small", meta.sla)
    assert pm.args == ("run", "prices", "--params", "params/default.json")


def test_a_manifest_is_written_whole_and_reads_back(tmp_path: Path) -> None:
    meta = Meta(owner=OWNER, runbook="Prices stop", sla="07:30", schedule="0 6 * * 1-5")
    manifest = Manifest(framework="contoso-framework", framework_version="0.1.0", repo="contoso-jobs", jobs=tuple(scheduled(JOB, meta, args=lambda _: ())))

    write_manifest(tmp_path / "out" / "manifest.json", manifest)

    assert Manifest.model_validate_json((tmp_path / "out" / "manifest.json").read_text()) == manifest
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["schema_version"] == 3
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["manifest.json"]


def test_the_repo_is_the_nearest_folder_with_a_pyproject(tmp_path: Path) -> None:
    (repo := tmp_path / "contoso-models").mkdir()
    (repo / "pyproject.toml").write_text("")
    (deep := repo / "src" / "models").mkdir(parents=True)

    assert repo_root(deep) == repo
    assert repo_name(deep) == "contoso-models"
    assert repo_root(tmp_path) == tmp_path


def test_check_imports_names_the_chain_to_a_forbidden_module() -> None:
    check_imports("fi_core.data.row", ["fi_core.storage", "httpx", "oracledb"])

    with pytest.raises(ContractError, match=r"fi_core.data.loader -> fi_core.data.layers -> fi_core.storage"):
        check_imports("fi_core.data.loader", ["fi_core.storage"])


def test_check_imports_handles_dotted_external_targets_and_refuses_ungraphable() -> None:
    with pytest.raises(ContractError, match=r"fi_core\.http -> email\.utils"):
        check_imports("fi_core.http", ["email.utils"])
    with pytest.raises(ValueError, match="not a Python package"):
        check_imports("fi_core.data.row", ["os.path"])
    with pytest.raises(ValueError, match="did not index it"):
        check_imports("fi_core.data.row", ["pyarrow._fs"])


@pytest.mark.usefixtures("root_handlers")
def test_logs_envelope_fallback_unbind_and_large_frame_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    logs.clear_bound()
    logs.bind(level="spoof", time="spoof", message="spoof", run_id="r9")
    entry = json.loads(logs.JsonFormatter().format(record("real msg", logger="spoof")))
    assert (entry["level"], entry["logger"], entry["message"], entry["run_id"]) == ("info", "fi_core.test", "real msg", "r9")
    assert entry["time"] != "spoof"
    logs.unbind("level", "time", "message", "missing")
    assert logs.bound() == {"run_id": "r9"}
    logs.clear_bound()
    assert logs.bound() == {}

    big_df = pd.DataFrame({"a": range(25), "b": range(25)})
    assert json.loads(logs.to_json({"df": big_df})) == {"df": "<DataFrame 25x2>"}

    monkeypatch.setenv("CONTOSO_LOG_LEVEL", "  ")
    monkeypatch.setenv("CONTOSO_LOG_FORMAT", "")
    monkeypatch.setenv("FI_LOG_LEVEL", "debug")
    monkeypatch.setenv("FI_LOG_FORMAT", "JSON")
    logs.setup(env_prefix="CONTOSO_LOG_", packages=("contoso_models",))
    assert logging.getLogger("contoso_models").level == logging.DEBUG
    assert isinstance(logging.getLogger().handlers[0].formatter, logs.JsonFormatter)


def test_manifest_validation_scheduled_fallbacks_and_used_sources() -> None:
    with pytest.raises(ValidationError, match="unsupported manifest schema_version"):
        Manifest(schema_version=2, framework="contoso", framework_version="1.0", repo="r", jobs=())
    with pytest.raises(ValidationError, match="repeats job names"):
        Manifest(framework="contoso", framework_version="1.0", repo="r", jobs=(JOB, JOB))
    with pytest.raises(ValidationError, match="sets both schedule and consumes"):
        JobManifest(name="j", framework="f", module="m", args=("run",), schedule="0 6 * * *", consumes=("contoso.prices",))  # ty: ignore[invalid-argument-type] -- validator coerces str

    custom_job = JOB.model_copy(update={"date_arg": "--date", "timeout_minutes": 45, "sla": Sla.model_validate({"deadline": "08:00"})})
    meta = Meta(
        owner=OWNER,
        runbook="Prices stop",
        produces=("contoso.extra",),
        schedule_timezone="Europe/London",
        schedules=(Schedule(name="am", cron="0 6 * * 1-5", timezone="UTC"), Schedule(name="pm", cron="0 16 * * 1-5")),
    )
    am, pm = scheduled(custom_job, meta, args=lambda item: ("run", item.name))
    assert (am.date_arg, am.timeout_minutes, am.sla, am.schedule_timezone) == ("--date", 45, custom_job.sla, "UTC")
    assert pm.schedule_timezone == "Europe/London"
    assert "contoso.extra" in am.blast_radius

    with pytest.raises(ValidationError, match="at least 1 item"):
        scheduled(JOB, meta, args=lambda _: ())

    class Item(Row):
        id: str

    ds_multi = Dataset("items", Item, providers={"wh": Provider("warehouse", "SELECT 1"), "api": Provider("vendor_api", "/v1/items"), "local": Provider("file", "x.csv")})
    assert used_sources({"items": ds_multi}) == ["vendor_api", "warehouse"]
    shadow_env = Environment("dev", "e.toml", providers={"items": ShadowRoute("wh", "api")})
    assert used_sources({"items": ds_multi}, shadow_env) == ["vendor_api", "warehouse"]
    single_env = Environment("dev", "e.toml", providers={"items": "wh"})
    assert used_sources({"items": ds_multi}, single_env) == ["warehouse"]
