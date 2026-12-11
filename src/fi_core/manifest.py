"""`manifest.json`: what a deploy needs to schedule a repo's jobs or models, read from their declarations alone.

A framework describes each job as it would run unscheduled, with its own defaults, as a `JobManifest`, and `scheduled`
applies the job's `Meta`: one job, or one per `Meta.schedules` entry, named `<job>_<schedule>`, each setting taken from
the schedule, else `Meta`, else the framework's default. Reading one back is `Manifest.model_validate_json`."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from fi_core.data.dataset import Dataset
from fi_core.data.loader import Loader
from fi_core.environments import FILE, Environment
from fi_core.meta import Asset, ComputeProfile, Meta, Owner, Partitioning, Runbook, Schedule, Sla, Tier, check_cron, produced_assets
from fi_core.storage import Root

SCHEMA_VERSION = 3

__all__ = ["SCHEMA_VERSION", "JobManifest", "Manifest", "repo_name", "repo_root", "scheduled", "used_sources", "write_manifest"]


def _coerce_consumes(value: object) -> object:
    if isinstance(value, str):
        return (Asset.declared(value),)
    if isinstance(value, Sequence):
        return tuple(Asset.declared(item) if isinstance(item, str) else item for item in value)
    return value


def _check_zone(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as error:
        msg = f"{value!r} is not an IANA time zone"
        raise ValueError(msg) from error
    return value


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True, revalidate_instances="always", allow_inf_nan=False)


class JobManifest(_Model):
    name: str = Field(min_length=1)
    framework: str = Field(min_length=1)
    module: str
    args: tuple[str, ...] = Field(min_length=1)
    """The command line after the image's entry point."""
    image: str | None = None
    partitioning: Partitioning = "daily"
    date_arg: str | None = "--as-of"
    """The flag that carries a run's date, for a daily job."""
    schedule: str | None = None
    """A 5-field cron; a job that waits on assets sets `consumes` instead."""
    schedule_timezone: str | None = None
    """IANA time zone for `schedule`; None when unscheduled or asset-triggered."""
    consumes: Annotated[tuple[Asset, ...], BeforeValidator(_coerce_consumes)] = ()
    produces: tuple[Asset, ...] = ()
    retry_safe: bool = False
    compute_profile: ComputeProfile = "small"
    timeout_minutes: int | None = Field(default=None, gt=0)
    sources: tuple[str, ...] = ()
    destinations: tuple[str, ...] = ()
    required_env_vars: tuple[str, ...] = ()
    required_secrets: tuple[str, ...] = ()
    owner: Owner | None = None
    tier: Tier = "standard"
    runbook: Runbook | None = None
    sla: Sla | None = None
    blast_radius: tuple[str, ...] = ()
    """What breaks when it fails: as `Meta` says, else the assets it produces."""

    @field_validator("name", "framework")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value

    @field_validator("schedule")
    @classmethod
    def _valid_schedule(cls, value: str | None) -> str | None:
        return None if value is None else check_cron(value)

    @field_validator("schedule_timezone")
    @classmethod
    def _valid_timezone(cls, value: str | None) -> str | None:
        return _check_zone(value)

    @model_validator(mode="after")
    def _exclusive_trigger(self) -> JobManifest:
        if self.schedule is not None and self.consumes:
            msg = f"job {self.name!r} sets both schedule and consumes; set one"
            raise ValueError(msg)
        return self


class Manifest(_Model):
    schema_version: int = SCHEMA_VERSION
    framework: str = Field(min_length=1)
    framework_version: str
    repo: str = Field(min_length=1)
    environment: str | None = None
    jobs: tuple[JobManifest, ...]

    @field_validator("schema_version")
    @classmethod
    def _supported_version(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            msg = f"unsupported manifest schema_version {value}; expected {SCHEMA_VERSION}"
            raise ValueError(msg)
        return value

    @field_validator("framework", "repo")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value

    @field_validator("jobs")
    @classmethod
    def _unique_jobs(cls, value: tuple[JobManifest, ...]) -> tuple[JobManifest, ...]:
        names = [job.name for job in value]
        if repeated := sorted({name for name in names if names.count(name) > 1}):
            msg = f"manifest repeats job names {repeated}"
            raise ValueError(msg)
        return value


def _job_fields(job: JobManifest) -> dict[str, object]:
    return {name: getattr(job, name) for name in JobManifest.model_fields}


def _date_arg(job: JobManifest, partitioning: Partitioning) -> str | None:
    return (job.date_arg or "--as-of") if partitioning == "daily" else None


def scheduled(job: JobManifest, meta: Meta | None, *, args: Callable[[Schedule], Sequence[str]]) -> list[JobManifest]:
    """`job` as `meta` schedules it: one job, or one per schedule, ordered by name, each with the command line `args`
    gives for its schedule. `job` carries the framework's defaults and what it derived: what it produces, its compute
    profile and partitioning, and whether a rerun is safe."""
    if meta is None:
        return [JobManifest.model_validate(_job_fields(job) | {"date_arg": _date_arg(job, job.partitioning)})]
    partitioning = meta.partitioning or job.partitioning
    produces = produced_assets(job.produces, meta)
    base = _job_fields(job) | {
        "partitioning": partitioning,
        "date_arg": _date_arg(job, partitioning),
        "produces": produces,
        "retry_safe": job.retry_safe if meta.retry_safe is None else meta.retry_safe,
        "owner": meta.owner,
        "tier": meta.tier,
        "runbook": meta.runbook,
        "blast_radius": meta.blast_radius or tuple(asset.name for asset in produces),
    }
    if not meta.schedules:
        return [
            JobManifest.model_validate(
                base
                | {
                    "schedule": meta.schedule,
                    "schedule_timezone": meta.schedule_timezone if meta.schedule is not None else None,
                    "consumes": tuple(Asset.declared(item) for item in meta.consumes),
                    "sla": meta.sla if meta.sla is not None else job.sla,
                    "compute_profile": meta.compute_profile or job.compute_profile,
                    "timeout_minutes": meta.timeout_minutes if meta.timeout_minutes is not None else job.timeout_minutes,
                }
            )
        ]
    return [
        JobManifest.model_validate(
            base
            | {
                "name": f"{job.name}_{item.name}",
                "args": tuple(args(item)),
                "schedule": item.cron,
                "schedule_timezone": (item.timezone or meta.schedule_timezone) if item.cron is not None else None,
                "consumes": tuple(Asset.declared(asset) for asset in item.consumes),
                "sla": item.sla if item.sla is not None else (meta.sla if meta.sla is not None else job.sla),
                "compute_profile": item.compute_profile or meta.compute_profile or job.compute_profile,
                "timeout_minutes": item.timeout_minutes if item.timeout_minutes is not None else (meta.timeout_minutes if meta.timeout_minutes is not None else job.timeout_minutes),
            }
        )
        for item in sorted(meta.schedules, key=lambda item: item.name)
    ]


def used_sources(datasets: Mapping[str, Dataset], env: Environment | None = None) -> list[str]:
    """The sources a run reads for `datasets`: for a dataset with several providers, the one `env` chooses and any
    shadow it compares it with, as `Loader` resolves them; without `env`, every provider's. Excludes `"file"`."""
    names: set[str] = set()
    routes = Loader({}, default_provider=env.provider, providers=env.providers) if env is not None else None
    for dataset in datasets.values():
        if routes is None:
            names.update(provider.source for provider in dataset.all_providers().values())
            continue
        names.add(routes.resolve(dataset)[1].source)
        if (shadow := routes.shadow_route(dataset)) is not None:
            names.add(dataset.provider(shadow.shadow).source)
    return sorted(names - {FILE})


def write_manifest(path: str | Path, manifest: Manifest) -> None:
    """`manifest` as JSON at `path`, atomically."""
    Root.at(path).write_bytes((manifest.model_dump_json(indent=2) + "\n").encode())


def repo_root(directory: Path) -> Path:
    """The nearest folder at or above `directory` that holds a `pyproject.toml`; without one, `directory`."""
    return next((parent for parent in (directory, *directory.parents) if (parent / "pyproject.toml").exists()), directory)


def repo_name(directory: Path) -> str:
    return repo_root(directory).name
