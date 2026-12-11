"""`manifest.json`: what a deploy needs to schedule a repo's jobs or models, read from their declarations alone.

A framework describes each job as it would run unscheduled, with its own defaults, as a `JobManifest`, and `scheduled`
applies the job's `Meta`: one job, or one per `Meta.schedules` entry, named `<job>_<schedule>`, each setting taken from
the schedule, else `Meta`, else the framework's default. Reading one back is `Manifest.model_validate_json`."""

from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from fi_core.meta import Asset, ComputeProfile, Meta, Owner, Partitioning, Runbook, Schedule, Sla, Tier
from fi_core.storage import Root

SCHEMA_VERSION = 3


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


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
    consumes: tuple[str, ...] = ()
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


class Manifest(_Model):
    schema_version: int = SCHEMA_VERSION
    framework: str = Field(min_length=1)
    framework_version: str
    repo: str = Field(min_length=1)
    environment: str | None = None
    jobs: tuple[JobManifest, ...]


def scheduled(job: JobManifest, meta: Meta | None, *, args: Callable[[Schedule], Sequence[str]]) -> list[JobManifest]:
    """`job` as `meta` schedules it: one job, or one per schedule, ordered by name, each with the command line `args`
    gives for its schedule. `job` carries the framework's defaults and what it derived: what it produces, its compute
    profile and partitioning, and whether a rerun is safe."""
    if meta is None:
        return [_dated(job)]
    partitioning = meta.partitioning or job.partitioning
    base = job.model_copy(
        update={
            "partitioning": partitioning,
            "retry_safe": job.retry_safe if meta.retry_safe is None else meta.retry_safe,
            "owner": meta.owner,
            "tier": meta.tier,
            "runbook": meta.runbook,
            "blast_radius": meta.blast_radius or tuple(asset.name for asset in job.produces),
        }
    )
    if not meta.schedules:
        return [
            _dated(
                base.model_copy(
                    update={
                        "schedule": meta.schedule,
                        "consumes": meta.consumes,
                        "sla": meta.sla,
                        "compute_profile": meta.compute_profile or job.compute_profile,
                        "timeout_minutes": meta.timeout_minutes,
                    }
                )
            )
        ]
    return [
        _dated(
            base.model_copy(
                update={
                    "name": f"{job.name}_{item.name}",
                    "args": tuple(args(item)),
                    "schedule": item.cron,
                    "consumes": item.consumes,
                    "sla": item.sla or meta.sla,
                    "compute_profile": item.compute_profile or meta.compute_profile or job.compute_profile,
                    "timeout_minutes": item.timeout_minutes or meta.timeout_minutes,
                }
            )
        )
        for item in sorted(meta.schedules, key=lambda item: item.name)
    ]


def _dated(job: JobManifest) -> JobManifest:
    return job.model_copy(update={"date_arg": "--as-of" if job.partitioning == "daily" else None})


def write_manifest(path: str | Path, manifest: Manifest) -> None:
    """`manifest` as JSON at `path`, atomically."""
    Root.at(path).write_bytes((manifest.model_dump_json(indent=2) + "\n").encode())


def repo_root(directory: Path) -> Path:
    """The nearest folder at or above `directory` that holds a `pyproject.toml`; without one, `directory`."""
    return next((parent for parent in (directory, *directory.parents) if (parent / "pyproject.toml").exists()), directory)


def repo_name(directory: Path) -> str:
    return repo_root(directory).name
