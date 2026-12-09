"""What a deployment manifest needs from the runtime: the environment variables a run reads, split into plain settings
(a ConfigMap) and secrets, classified fail-closed by `fi_job_contract.env_secrets`; an atomic write; and the repo a
job or model lives in. A framework builds its jobs' `fi_job_contract.manifest.JobManifest`s; nothing here knows one."""

from collections.abc import Iterable, Mapping
from pathlib import Path

from fi_job_contract.env_secrets import extract_env_vars
from fi_job_contract.environments import FI_ENVIRONMENT_ENV, FI_ENVIRONMENTS_ENV
from fi_job_contract.manifest import RepoManifest, dump_manifest

from fi_core.storage import Root

WRITE = "write"
"""A source's sub-table of what only a writer needs, as its login that writes."""


def extract_required_vars(
    sources: Iterable[str],
    destinations: Iterable[str],
    *,
    env_sources: Mapping[str, Mapping[str, object]] = {},
    env_destinations: Mapping[str, Mapping[str, object]] = {},
    env_snapshot_root: str | None = None,
    read_only_sources: bool = True,
    snapshot_root_var: str | None = None,
) -> tuple[list[str], list[str]]:
    """The variables a run reads, as `(plain, secrets)`, each sorted: `FI_ENVIRONMENTS` and `FI_ENVIRONMENT`, the
    framework's `snapshot_root_var`, and every `${VAR}` in the environment's definitions of the `sources` and
    `destinations` it uses and in its `snapshot_root`. A source read only never asks for its `write` sub-table; a
    destination that is not under `env_destinations` is the source of that name, written with its `write` login, as
    `open_destination` opens it."""
    plain: set[str] = {FI_ENVIRONMENTS_ENV, FI_ENVIRONMENT_ENV}
    if snapshot_root_var is not None:
        plain.add(snapshot_root_var)
    written = {**env_sources, **env_destinations}
    used = {
        "sources": {name: {key: value for key, value in env_sources[name].items() if not (read_only_sources and key == WRITE)} for name in sorted(set(sources)) if name in env_sources},
        "destinations": {name: dict(written[name]) for name in sorted(set(destinations)) if name in written},
        "snapshot_root": env_snapshot_root,
    }
    found, secrets = extract_env_vars(used)
    return sorted((plain | found) - secrets), sorted(secrets)


def write_manifest(path: str | Path, manifest: RepoManifest) -> None:
    """`manifest` as JSON at `path`, atomically."""
    Root.at(path).write_bytes(dump_manifest(manifest).encode())


def repo_root(directory: Path) -> Path:
    """The nearest folder at or above `directory` that holds a `pyproject.toml`; without one, `directory`."""
    return next((parent for parent in (directory, *directory.parents) if (parent / "pyproject.toml").exists()), directory)


def repo_name(directory: Path) -> str:
    return repo_root(directory).name
