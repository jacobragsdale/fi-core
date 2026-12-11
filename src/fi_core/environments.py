"""The environments file: every source and destination, named, with a section per environment, so a model or job repo
holds no address or limit, only credentials and which environment to use. The file's dialect is
one pydantic model: a key a section may not hold, such as a misspelled `providers`, fails.

    [environments.prod.sources.warehouse]
    kind = "mssql"
    server = "sql.contoso.com"
    database = "warehouse"
    user = "${WAREHOUSE_USER}"
    password = "${WAREHOUSE_PASSWORD}"

    [environments.prod.sources.warehouse.write]
    user = "${WAREHOUSE_WRITER}"
    password = "${WAREHOUSE_WRITER_PASSWORD}"

`FI_ENVIRONMENTS` names the file, as a path or `package:file.toml`, and `FI_ENVIRONMENT` the section; a framework may
name its own variables as fallbacks (`resolve_environment_selector`).

`${VAR}` is replaced when a source or destination is first opened, so an unused one's credentials need not be set. A
source opened to read leaves its `write` table as written, so a run that only reads never needs the login that writes;
the same source opened as a destination replaces the variables of both, naming any that are not set. `preflight` finds
what would stop them opening without opening any.

A relative path in the file (a `data` folder, a `root`, `snapshot_root`) is relative to the file's folder, whatever the
working directory, once its `${VAR}`s are replaced.

Sources: `file` (which always exists, as files by path), `http`, `mssql`, `oracle` (the `[mssql]` and `[oracle]`
extras, imported only when used), or an adapter class, `package.module:ClassName`, whose `open(config)` is a context
manager that yields its source. Destinations: `mssql` (and its legacy spelling `mssql-table`), `oracle`, `file`, `http`,
`noop`, `parquet-table` (a dev stand-in for a SQL table, refused in `prod`), or an adapter."""

import importlib
import importlib.metadata
import importlib.resources
import os
import re
import threading
import tomllib
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast, override

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, ValidationInfo, field_validator

from fi_core._vars import VAR_PATTERN, find_vars, substitute
from fi_core.auth import KeyVaultEnviron, entra_token_provider, resolve_environ
from fi_core.data.layers import FolderLayer, Layer
from fi_core.data.loader import Cache, Loader, Policy
from fi_core.data.shadow import ShadowReport, ShadowRoute
from fi_core.data.source import Source, SourceConfig
from fi_core.files import CredentialKind, FileConfig, FileSource, ParquetDestination
from fi_core.http import HttpConfig, HttpSource, open_client
from fi_core.storage import Root

FI_ENVIRONMENTS_ENV = "FI_ENVIRONMENTS"
FI_ENVIRONMENT_ENV = "FI_ENVIRONMENT"
SELECTORS = (FI_ENVIRONMENTS_ENV, FI_ENVIRONMENT_ENV)
"""The variables that choose the file and its section, which every run reads."""
FILE = "file"
"""The source that always exists: files by path or URL."""
WRITE = "write"
"""A SQL source's table of what differs for the login that writes, such as its user and password."""
PROD = "prod"
"""The environment `parquet-table` is refused in."""
_MSSQL = frozenset({"mssql", "mssql-table"})
_LEGACY_TABLE_KEYS = frozenset({"table", "mode"})
"""What a legacy `mssql-table` destination says of its one table, not of the database."""
SOURCE_KINDS = frozenset({"mssql", "oracle", "file", "http"})
DESTINATION_KINDS = frozenset({"mssql", "oracle", "file", "http", "mssql-table", "parquet-table", "noop"})
"""`mssql-table` is the legacy spelling of `mssql`; any kind with a `:` names an adapter class."""
_PACKAGE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ADAPTER_KIND = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")
_DRIVE = re.compile(r"^[A-Za-z]:")
_SOURCE_SETTING_KEYS = frozenset({"max_concurrent", "timeout_s", "max_rows", "batch_size", "retries", "whole", "sparse"})

__all__ = [
    "DESTINATION_KINDS",
    "FILE",
    "FI_ENVIRONMENTS_ENV",
    "FI_ENVIRONMENT_ENV",
    "PROD",
    "SELECTORS",
    "SOURCE_KINDS",
    "WRITE",
    "Environment",
    "FileDestinationConfig",
    "HttpDestinationConfig",
    "KeyVaultConfig",
    "NoopDestination",
    "OpenedSources",
    "ParquetTableConfig",
    "Variables",
    "discover_default_location",
    "load_env_file",
    "merge",
    "open_destination",
    "open_loader",
    "open_source",
    "open_sources",
    "preflight",
    "read",
    "resolve_environment_selector",
    "substitute",
    "variables",
]


class _PolicyConfig(SourceConfig):
    """`SourceConfig` plus optional `whole`/`sparse` flags that custom adapters can declare."""

    whole: bool | None = None
    sparse: bool | None = None


class KeyVaultConfig(BaseModel):
    """Azure Key Vault settings declared on an environment section: its URL alone, or a table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(min_length=1)
    secrets: dict[str, str] = {}
    """Optional `{ENV_VAR: keyvault-secret-name}` overrides; unlisted vars map to `var.lower().replace('_', '-')`."""


class _Section(BaseModel):
    """One `[environments.<name>]` section as written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_root: str | None = Field(default=None, min_length=1)
    sources: dict[str, dict[str, object]] = {}
    destinations: dict[str, dict[str, object]] = {}
    alerting: dict[str, object] = {}
    data: list[str] = []
    provider: str | None = Field(default=None, min_length=1)
    providers: dict[str, object] = {}
    keyvault: KeyVaultConfig | None = None

    @field_validator("keyvault", mode="before")
    @classmethod
    def _url_alone(cls, value: object) -> object:
        return {"url": value} if isinstance(value, str) else value

    @field_validator("sources", "destinations")
    @classmethod
    def _kinds(cls, value: dict[str, dict[str, object]], info: ValidationInfo) -> dict[str, dict[str, object]]:
        allowed = SOURCE_KINDS if info.field_name == "sources" else DESTINATION_KINDS
        for name, definition in value.items():
            kind = definition.get("kind")
            if not isinstance(kind, str) or (kind not in allowed and not _ADAPTER_KIND.fullmatch(kind)):
                msg = f"{info.field_name}.{name}: kind {kind!r} is none of {sorted(allowed)}, nor an adapter class as package.module:ClassName"
                raise ValueError(msg)
        return value


@dataclass(frozen=True)
class Environment:
    """One section of the environments file, `${VAR}` not yet replaced."""

    name: str
    file: str
    """Where it was read from, for messages."""
    base: Path = field(default_factory=Path.cwd)
    """The folder a relative path in it is relative to: the file's own."""
    snapshot_root: str | None = None
    """As written; `resolved_snapshot_root` replaces its variables and applies the overrides."""
    sources: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    """Each source's definition, by name; checked against `SourceConfig` when read."""
    destinations: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    data: tuple[Path, ...] = ()
    """Folders of files, one per dataset, that answer a dataset before its source does, as a laptop's environment serves
    a SQL dataset from files. A relative folder is the environments file's folder's."""
    provider: str | None = None
    """The provider that answers each dataset that has it; None: each dataset's own default."""
    providers: Mapping[str, str | ShadowRoute] = field(default_factory=dict)
    """Per dataset, by name: a provider, or a `ShadowRoute` comparing two."""
    alerting: Mapping[str, object] | None = None
    keyvault: KeyVaultConfig | None = None
    """Optional Key Vault for desktop opt-in secret lookup."""

    def where(self, section: str, name: str | None = None) -> str:
        return f"{self.file} [environments.{self.name}.{section}{f'.{name}' if name is not None else ''}]"

    def resolved_snapshot_root(self, *, explicit: str | None = None, env_var_value: str | None = None, fallback: str | None = None, environ: Mapping[str, str] | None = None) -> str | None:
        """The snapshot root: `explicit`, else `env_var_value` (a framework's variable), else this environment's (its
        `${VAR}` replaced, and relative to `base`), else `fallback`. The caller anchors the others."""
        if (given := _blank_none(explicit) or _blank_none(env_var_value)) is not None:
            return given
        if (own := _blank_none(self.snapshot_root)) is None:
            return fallback
        return _rooted(cast("str", substitute(own, where=f"{self.file} [environments.{self.name}] snapshot_root", environ=environ)), self.base)


def load_env_file(env_file: str | Path | None = None, *, base_dir: Path | None = None, environ: Mapping[str, str] | None = None, required: bool = False) -> tuple[dict[str, str], Path]:
    """Load a `.env` file under `environ` (default `os.environ`, which always wins over `.env`).

    When `env_file` is None, loads `(base_dir or cwd) / ".env"` if present. When `env_file` is given, resolves it
    relative to `base_dir` (default cwd), raising `FileNotFoundError` if missing and `required=True`. Returns
    `(merged_environ, env_base_dir)`."""
    effective_base = Path.cwd() if base_dir is None else base_dir
    base_env = dict(os.environ if environ is None else environ)
    if env_file is None:
        candidate = effective_base / ".env"
        if not candidate.is_file():
            return base_env, effective_base
        path = candidate
    else:
        path = Path(env_file)
        if not path.is_absolute():
            path = effective_base / path
        if not path.is_file():
            if required:
                msg = f"env_file={env_file}: there is no file {path}"
                raise FileNotFoundError(msg)
            return base_env, effective_base
    loaded = {key: value for key, value in dotenv_values(path).items() if value is not None}
    return {**loaded, **base_env}, path.parent


def resolve_environment_selector(
    location: str | None = None, environment: str | None = None, *, location_vars: Sequence[str] = (), environment_vars: Sequence[str] = (), environ: Mapping[str, str] | None = None
) -> tuple[str | None, str | None]:
    """The environments file and section to use: each as given, else `FI_ENVIRONMENTS` and `FI_ENVIRONMENT`, else the
    first of a framework's own variables that is set (`location_vars`, `environment_vars`). Blank counts as unset;
    None where nothing names one."""
    env = os.environ if environ is None else environ

    def first(given: str | None, names: Sequence[str]) -> str | None:
        return _blank_none(given) or next((found for name in names if (found := _blank_none(env.get(name))) is not None), None)

    return first(location, (FI_ENVIRONMENTS_ENV, *location_vars)), first(environment, (FI_ENVIRONMENT_ENV, *environment_vars))


def _without_var_settings(definition: Mapping[str, object]) -> dict[str, object]:
    """Drop numeric/bool `SourceConfig` fields that hold `${VAR}` placeholders so `read()` validates static fields now."""
    return {key: value for key, value in definition.items() if not (key in _SOURCE_SETTING_KEYS and isinstance(value, str) and VAR_PATTERN.search(value) is not None)}


def _resolve_setting_vars(definition: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None) -> dict[str, object]:
    """Substitute `${VAR}` in `SourceConfig` fields whose variables are set; skip unset ones so unused sources do not fail."""
    env = os.environ if environ is None else environ
    resolved: dict[str, object] = {}
    for key, value in definition.items():
        if key in _SOURCE_SETTING_KEYS and isinstance(value, str) and VAR_PATTERN.search(value) is not None:
            names = [match.group(1) for match in VAR_PATTERN.finditer(value)]
            if all(name in env for name in names):
                resolved[key] = substitute(value, where=where, environ=env)
        else:
            resolved[key] = value
    return resolved


def read(location: str | Path, environment: str, *, relative_to: Path | None = None, environ: Mapping[str, str] | None = None) -> Environment:
    """The section `environment` of the environments file at `location`: a path, relative to `relative_to` or the
    working directory, or `package:file.toml`."""
    text, where, folder = _read_text(str(location), relative_to=relative_to)
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        msg = f"{where} is not valid TOML: {error}"
        raise ValueError(msg) from error
    sections = parsed.get("environments", {})
    if not isinstance(sections, dict) or environment not in sections:
        found = sorted(cast("dict[str, object]", sections)) if isinstance(sections, dict) else []
        msg = f"{where} has no environment {environment!r}: it has {found or 'none'}; set {FI_ENVIRONMENT_ENV} to one of them"
        raise LookupError(msg)
    raw = _validated(_Section, cast("dict[str, object]", sections[environment]), where=f"{where} [environments.{environment}]")
    for name, definition in raw.sources.items():
        if name == FILE:
            msg = f"{where} [environments.{environment}.sources.{FILE}]: the source named {FILE} always exists, as files by path; name this one otherwise"
            raise ValueError(msg)
        _validated(_PolicyConfig, _without_var_settings(definition), where=f"{where} [environments.{environment}.sources.{name}]")
    base = (folder if folder is not None else relative_to or Path.cwd()).absolute()
    data_where = f"{where} [environments.{environment}] data"
    data_folders = tuple(_folder(cast("str", substitute(item, where=data_where, environ=environ)) if VAR_PATTERN.search(item) else item, base, where=where) for item in raw.data)
    return Environment(
        name=environment,
        file=where,
        base=base,
        snapshot_root=raw.snapshot_root,
        sources=raw.sources,
        destinations=raw.destinations,
        data=data_folders,
        provider=raw.provider,
        providers=_providers(raw.providers, where=f"{where} [environments.{environment}.providers"),
        alerting=raw.alerting or None,
        keyvault=raw.keyvault,
    )


def _read_text(location: str, *, relative_to: Path | None) -> tuple[str, str, Path | None]:
    """The file at `location` (a path, or `package:file.toml`): its text, its name for messages, and the folder its
    relative paths are relative to, None for a package's file that is not on disk."""
    package, colon, resource = location.partition(":")
    if colon and resource and not _DRIVE.match(location) and _PACKAGE.match(package):
        try:
            target = importlib.resources.files(package).joinpath(resource)
            text = target.read_text(encoding="utf-8")
        except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError) as error:
            msg = f"{FI_ENVIRONMENTS_ENV}={location}: there is no {resource} in package {package}: is it installed?"
            raise FileNotFoundError(msg) from error
        return text, location, target.parent if isinstance(target, Path) else None
    path = Path(location)
    if not path.is_absolute() and relative_to is not None:
        path = relative_to / path
    if not path.is_file():
        msg = f"{FI_ENVIRONMENTS_ENV}={location}: there is no file {path}"
        raise FileNotFoundError(msg)
    return path.read_text(encoding="utf-8"), str(path), path.parent


def _blank_none(value: str | None) -> str | None:
    return value.strip() if value is not None and value.strip() else None


def discover_default_location() -> str | None:
    """Return a bundled default environments location registered via the `fi_core.environments` entry-point group."""
    eps = sorted(importlib.metadata.entry_points(group="fi_core.environments"), key=lambda ep: ep.name)
    return eps[0].value if eps else None


def _anchor_relative(value: str, base: Path) -> str:
    if VAR_PATTERN.search(value) or "://" in value or Path(value).is_absolute():
        return value
    return str(base / value)


def _anchor_definitions(entries: Mapping[str, Mapping[str, object]], base: Path) -> dict[str, dict[str, object]]:
    anchored: dict[str, dict[str, object]] = {}
    for name, definition in entries.items():
        updated = dict(definition)
        if isinstance(root := updated.get("root"), str):
            updated["root"] = _anchor_relative(root, base)
        anchored[name] = updated
    return anchored


def merge(base: Environment, overlay: Environment) -> Environment:
    """Layer `overlay` over `base`: each source or destination in `overlay` replaces `base`'s whole entry by name
    (never key-by-key), so error messages and manifest variable lists stay unambiguous. Relative paths from `base`
    (non-VAR, non-URL) are anchored to `base.base` so they do not drift to `overlay.base`."""
    base_snapshot = _anchor_relative(base.snapshot_root, base.base) if base.snapshot_root is not None else None
    return Environment(
        name=overlay.name,
        file=f"{base.file} + {overlay.file}",
        base=overlay.base,
        snapshot_root=overlay.snapshot_root if overlay.snapshot_root is not None else base_snapshot,
        sources={**_anchor_definitions(base.sources, base.base), **overlay.sources},
        destinations={**_anchor_definitions(base.destinations, base.base), **overlay.destinations},
        data=(*overlay.data, *base.data),
        provider=overlay.provider if overlay.provider is not None else base.provider,
        providers={**base.providers, **overlay.providers},
        alerting=overlay.alerting if overlay.alerting is not None else base.alerting,
        keyvault=overlay.keyvault if overlay.keyvault is not None else base.keyvault,
    )


@dataclass(frozen=True)
class Variables:
    """The `${VAR}`s a run reads, each sorted, classified fail-closed: a variable is a secret unless its name or key
    shows it is safe."""

    plain: tuple[str, ...]
    """Settings, as a ConfigMap holds them."""
    secrets: tuple[str, ...]
    write_only: tuple[str, ...]
    """Those only a write needs (a `write` login, a destination), which a read-only Key Vault must not hold."""


def variables(
    environment: Environment | None,
    *,
    sources: Iterable[str] | None = None,
    destinations: Iterable[str] | None = None,
    source_writes: bool = False,
    snapshot_root: bool = True,
    alerting: bool = False,
    plain: Iterable[str] = (),
) -> Variables:
    """The variables `environment`'s definitions name: of `sources` (None: all), read only unless `source_writes`, of
    `destinations` (None: all; one not defined as a destination is the source of that name, written with its `write`
    login), of its `snapshot_root` unless told not to, and optionally of `alerting`. `plain` adds variables a framework
    reads itself."""
    reads: dict[str, object] = {}
    writes: dict[str, object] = {}
    if environment is not None:
        for name in environment.sources if sources is None else sources:
            if (definition := environment.sources.get(name)) is not None:
                reads[f"sources.{name}"] = {key: value for key, value in definition.items() if key != WRITE}
                if source_writes and WRITE in definition:
                    writes[f"sources.{name}.{WRITE}"] = definition[WRITE]
        for name in environment.destinations if destinations is None else destinations:
            if (definition := environment.destinations.get(name) or environment.sources.get(name)) is not None:
                writes[f"destinations.{name}"] = definition
        if snapshot_root:
            reads["snapshot_root"] = environment.snapshot_root
        if alerting and environment.alerting is not None:
            reads["alerting"] = environment.alerting
    read_plain, read_secrets = find_vars(reads)
    write_plain, write_secrets = find_vars(writes)
    secrets = read_secrets | write_secrets
    return Variables(
        plain=tuple(sorted((read_plain | write_plain | set(plain)) - secrets)), secrets=tuple(sorted(secrets)), write_only=tuple(sorted((write_plain | write_secrets) - read_plain - read_secrets))
    )


def _folder(folder: str, base: Path, *, where: str) -> Path:
    path = Path(folder)
    if not path.is_absolute():
        path = base / path
    if not path.is_dir():
        msg = f"{where}: data folder {folder} is not a folder; there is no {path}"
        raise FileNotFoundError(msg)
    return path


def _rooted(root: str, base: Path) -> str:
    """A URL or an absolute path as written; any other path joined to `base`."""
    return root if "://" in root or Path(root).is_absolute() else str(base / root)


def _providers(raw: Mapping[str, object], *, where: str) -> dict[str, str | ShadowRoute]:
    parsed: dict[str, str | ShadowRoute] = {}
    for dataset, spec in raw.items():
        here = f"{where}.{dataset}]"
        match spec:
            case str() if spec:
                parsed[dataset] = spec
            case dict():
                parsed[dataset] = _shadow(cast("dict[str, object]", spec), where=here)
            case _:
                msg = f"{here}: a provider's name, or a shadow route as {{ primary = ..., shadow = ..., atol = ..., rtol = ... }}"
                raise TypeError(msg)
    return parsed


def _check_tolerance(value: object, *, name: str, where: str) -> float | dict[str, float]:
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for col, num in cast("dict[object, object]", value).items():
            if not isinstance(col, str) or isinstance(num, bool) or not isinstance(num, int | float):
                msg = f"{where}: {name} is a number, or a table of numbers by column, not {value!r}"
                raise TypeError(msg)
            out[col] = float(num)
        return out
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{where}: {name} is a number, or a table of numbers by column, not {value!r}"
        raise TypeError(msg)
    return float(value)


def _shadow(spec: dict[str, object], *, where: str) -> ShadowRoute:
    if unknown := sorted(set(spec) - {"primary", "shadow", "atol", "rtol"}):
        msg = f"{where}: unknown keys {unknown}; a shadow route has primary, shadow, atol and rtol"
        raise ValueError(msg)
    primary, shadow = spec.get("primary"), spec.get("shadow")
    if not isinstance(primary, str) or not isinstance(shadow, str):
        msg = f"{where}: a shadow route names its primary and shadow providers"
        raise TypeError(msg)
    atol = _check_tolerance(spec.get("atol", 0.0), name="atol", where=where)
    rtol = _check_tolerance(spec.get("rtol", 0.0), name="rtol", where=where)
    try:
        return ShadowRoute(primary, shadow, atol=atol, rtol=rtol)
    except ValueError as error:
        msg = f"{where}: {error}"
        raise ValueError(msg) from None


def _substitute(value: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, skip_write: bool) -> dict[str, object]:
    try:
        return cast("dict[str, object]", substitute(value, where=where, environ=environ, skip_keys=(WRITE,) if skip_write else ()))
    except LookupError as error:
        msg = f"{error}: set it in the process's environment, such as from a .env file or a secret"
        raise LookupError(msg) from None


def _validated[M: BaseModel](model: type[M], values: Mapping[str, object], *, where: str) -> M:
    try:
        return model.model_validate(dict(values))
    except ValidationError as error:
        msg = f"{where}: {error}"
        raise ValueError(msg) from None


def _validate_adapter_kind(kind: str, *, where: str) -> tuple[str, str]:
    if not _ADAPTER_KIND.fullmatch(kind):
        msg = f"{where}: adapter kind {kind!r} must be a valid import path as package.module:ClassName"
        raise ValueError(msg)
    module, _, name = kind.partition(":")
    return module, name


def _adapter(kind: str, values: Mapping[str, object], *, where: str) -> AbstractContextManager[object]:
    """`package.module:name`: a class whose `open(config)` is a context manager that yields what it opens, or a
    callable that returns one."""
    module, name = _validate_adapter_kind(kind, where=where)
    try:
        found: object = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        msg = f"{where}: kind {kind!r} names nothing: {error}"
        raise LookupError(msg) from error
    opener = getattr(found, "open", None)
    if not callable(opener):
        if not callable(found):
            msg = f"{where}: {kind} has no open(config), the context manager that yields it, and is not callable"
            raise TypeError(msg)
        opener = found
    opened = cast("Callable[[dict[str, object]], object]", opener)(dict(values))
    return opened if isinstance(opened, AbstractContextManager) else nullcontext(opened)


def _sql_module_and_configs(kind: str, values: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, write: bool) -> tuple[Callable[..., object], object, object | None]:
    module_name = "mssql" if kind in _MSSQL else "oracle"
    try:
        module = importlib.import_module(f"fi_core.drivers.{module_name}")
    except ImportError as error:
        msg = f"{where}: kind {kind!r} needs the {module_name} extra: install fi-core[{module_name}]"
        raise ImportError(msg) from error
    config_class, open_database = (getattr(module, attribute) for attribute in (f"{module_name.capitalize()}Config", "open_database"))
    if kind == "mssql-table":  # legacy: its `table` and `mode` belong to the output, which reads them from the definition
        values = {key: value for key, value in values.items() if key not in _LEGACY_TABLE_KEYS}
    config = _validated(config_class, {**values, "kind": module_name}, where=where)
    write_config = config.write_login(environ) if write else None
    return cast("Callable[..., object]", open_database), config, write_config


def _driver(kind: str, values: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, write: bool) -> AbstractContextManager[object]:
    """A database from `fi_core.drivers`, imported only now: its extra need not be installed for a run that does not
    use it. `values` has its `write` table as written; that table's `${VAR}`s are replaced once, from `environ`: now
    for a destination (`write`), else as a write begins."""
    open_database, config, write_config = _sql_module_and_configs(kind, values, where=where, environ=environ, write=write)
    return cast("AbstractContextManager[object]", open_database(config, write_config=write_config, environ=environ))


def _policy(definition: Mapping[str, object], *, where: str = "source", environ: Mapping[str, str] | None = None) -> Policy:
    config = _validated(_PolicyConfig, _resolve_setting_vars(definition, where=where, environ=environ), where=where)
    whole = config.whole if config.whole is not None else (config.kind == FILE)
    sparse = config.sparse if config.sparse is not None else (config.kind == "http")
    return Policy(retries=config.retries, batch_size=config.batch_size, whole=whole, sparse=sparse, timeout_s=config.timeout_s)


def _max_concurrent(definition: Mapping[str, object], *, where: str = "source", environ: Mapping[str, str] | None = None) -> int:
    return _validated(_PolicyConfig, _resolve_setting_vars(definition, where=where, environ=environ), where=where).max_concurrent


def _effective_environ(environment: Environment | None, environ: Mapping[str, str] | None) -> Mapping[str, str] | None:
    if environment is None or environment.keyvault is None or isinstance(environ, KeyVaultEnviron):
        return environ
    return resolve_environ(environment.keyvault.url, secret_map=environment.keyvault.secrets, base=environ)


class OpenedSources(Mapping[str, Source]):
    """Every source the environment defines, and `file`, each opened on first use, one thread at a time, and closed when
    `open_sources` ends. Iterating gives the names without opening any. `policies` and `limits` are what a `Loader`
    takes for them."""

    def __init__(self, environment: Environment | None, stack: ExitStack, *, environ: Mapping[str, str] | None = None) -> None:
        self.environment = environment
        self._stack = stack
        self._environ = environ
        self._open: dict[str, Source] = {FILE: FileSource()}
        self._lock = threading.Lock()
        defined = environment.sources if environment is not None else {}
        self.policies: Mapping[str, Policy] = {
            FILE: Policy(whole=True),
            **{name: _policy(definition, where=environment.where("sources", name) if environment is not None else name, environ=environ) for name, definition in defined.items()},
        }
        """Retries, batch size, timeout, and whether a source returns every row (`file`) or omits null fields (`http`)."""
        self.limits: Mapping[str, threading.Semaphore] = {
            name: threading.Semaphore(_max_concurrent(definition, where=environment.where("sources", name) if environment is not None else name, environ=environ))
            for name, definition in defined.items()
        }
        """Calls each source may serve at once, its `max_concurrent`."""

    @override
    def __getitem__(self, name: str) -> Source:
        with self._lock:
            if name in self._open:
                return self._open[name]
            environment = self.environment
            if environment is None or (definition := environment.sources.get(name)) is None:
                raise KeyError(name)
            self._open[name] = self._stack.enter_context(open_source(definition, where=environment.where("sources", name), environ=self._environ, base=environment.base))
            return self._open[name]

    @override
    def __contains__(self, name: object) -> bool:  # without opening it
        return name == FILE or (self.environment is not None and name in self.environment.sources)

    @override
    def __iter__(self) -> Iterator[str]:
        return iter([FILE, *(self.environment.sources if self.environment is not None else ())])

    @override
    def __len__(self) -> int:
        return 1 + len(self.environment.sources if self.environment is not None else ())


@contextmanager
def open_sources(environment: Environment | None, *, environ: Mapping[str, str] | None = None) -> Generator[OpenedSources]:
    """The environment's sources, and `file` (without an environment, `file` alone), each opened on first use and all
    closed when the block ends."""
    effective_environ = _effective_environ(environment, environ)
    with ExitStack() as stack:
        yield OpenedSources(environment, stack, environ=effective_environ)


@contextmanager
def open_loader(
    environment: Environment | None,
    *,
    environ: Mapping[str, str] | None = None,
    layers: Sequence[Layer] = (),
    deadline_s: float | None = None,
    cache: Cache | None = None,
    on_shadow: Callable[[ShadowReport], None] | None = None,
) -> Generator[Loader]:
    """A `Loader` over the environment's sources (`open_sources`), with their limits and policies, its data folders as
    layers after `layers`, and its provider choices; the sources close when the block ends."""
    effective_environ = _effective_environ(environment, environ)
    with open_sources(environment, environ=effective_environ) as sources:
        folders = [FolderLayer(Root.at(folder)) for folder in environment.data] if environment is not None else []
        yield Loader(
            sources,
            limits=sources.limits,
            policies=sources.policies,
            layers=[*layers, *folders],
            default_provider=environment.provider if environment is not None else None,
            providers=environment.providers if environment is not None else {},
            deadline_s=deadline_s,
            cache=cache,
            on_shadow=on_shadow,
            environment=environment.name if environment is not None else None,
        )


def open_source(definition: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None = None, base: Path | None = None) -> AbstractContextManager[Source]:
    """A source from its definition, its `${VAR}` replaced except in its `write` table, as a context manager that closes
    it. A relative `root` is relative to `base`, else the working directory."""
    values = _substitute(definition, where=where, environ=environ, skip_write=True)
    kind = str(values.get("kind"))
    match kind:
        case "file":
            files = _validated(FileConfig, values, where=where)
            root = _rooted(files.root, base) if files.root is not None and base is not None else files.root
            return nullcontext(FileSource(root, files.credential_kind))
        case "http":
            return _http_source(_validated(HttpConfig, values, where=where))
        case "mssql" | "oracle":
            return cast("AbstractContextManager[Source]", _driver(kind, values, where=where, environ=environ, write=False))
        case _ if ":" in kind:
            _validated(_PolicyConfig, values, where=where)
            return cast("AbstractContextManager[Source]", _adapter(kind, values, where=where))
        case _:
            msg = f"{where}: kind {kind!r} is not a source: file, http, mssql, oracle, or an adapter class as package.module:ClassName"
            raise ValueError(msg)


@contextmanager
def _http_source(config: HttpConfig) -> Generator[Source]:
    """A client whose transport never retries: the loader's is the one retry loop, within the load's deadline."""
    token_provider = entra_token_provider(config.scope) if config.scope is not None else None
    with open_client(str(config.url), headers=config.headers, timeout_s=config.timeout_s, retries=0, token_provider=token_provider) as client:
        yield HttpSource(client, max_rows=config.max_rows, timeout_s=config.timeout_s)


class _Destination(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: str


class ParquetTableConfig(_Destination):
    kind: Literal["parquet-table"] = "parquet-table"
    root: str
    """The folder that holds one `NAME.parquet` per table."""


class FileDestinationConfig(_Destination):
    kind: Literal["file"] = "file"
    root: str
    """The folder or URL that outputs are written under."""
    credential_kind: CredentialKind | None = None


class HttpDestinationConfig(_Destination):
    kind: Literal["http"] = "http"
    url: HttpUrl
    """The API's base URL; each output posts to a path under it."""
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=120.0, gt=0)
    scope: str | None = None
    """Optional Entra OAuth2 scope (such as `api://contoso-orders/.default`) for bearer-token SSO APIs."""


@dataclass(frozen=True)
class NoopDestination:
    """A destination that is skipped on purpose, as an output a `dev` or `qa` environment does not deliver."""

    name: str


def open_destination(environment: Environment, name: str, *, environ: Mapping[str, str] | None = None) -> AbstractContextManager[object]:
    """The destination `name`, from the environment's destinations, else its sources (a SQL source written with its
    `write` login), every `${VAR}` replaced, as a context manager that closes it. It yields, by kind:

    | Kind | Yields |
    |---|---|
    | `mssql`, `mssql-table`, `oracle` | the driver's database: a `fi_core.data.table.Destination` |
    | `parquet-table` | `fi_core.files.ParquetDestination`; refused in `prod` |
    | `file` | the `fi_core.storage.Root` that outputs are written under |
    | `http` | an `httpx.Client` from `open_client`, for `fi_core.http.HttpPoster` |
    | `noop` | `NoopDestination` |
    | `package.module:name` | what its `open(config)` yields |
    """
    effective_environ = _effective_environ(environment, environ)
    values, where = _resolved_destination(environment, name, environ=effective_environ)
    kind = str(values.get("kind"))
    match kind:
        case "parquet-table":
            return nullcontext(ParquetDestination(Root.at(_rooted(_validated(ParquetTableConfig, values, where=where).root, environment.base))))
        case "file":
            if "path" in values:
                msg = f"{where}: a file destination names the folder outputs are written under as root, not path; each output names its own file"
                raise ValueError(msg)
            files = _validated(FileDestinationConfig, values, where=where)
            return nullcontext(FileSource(credential_kind=files.credential_kind).locate(_rooted(files.root, environment.base)))
        case "http":
            config = _validated(HttpDestinationConfig, values, where=where)
            token_provider = entra_token_provider(config.scope) if config.scope is not None else None
            return cast("AbstractContextManager[object]", open_client(str(config.url), headers=config.headers, timeout_s=config.timeout_s, token_provider=token_provider))
        case "noop":
            _validated(_Destination, values, where=where)
            return nullcontext(NoopDestination(name))
        case _ if kind in _MSSQL or kind == "oracle":
            return _driver(kind, values, where=where, environ=effective_environ, write=True)
        case _ if ":" in kind:
            return _adapter(kind, values, where=where)
        case _:
            msg = f"{where}: kind {kind!r} is not a destination: mssql, oracle, file, http, noop, parquet-table, or an adapter as package.module:name"
            raise ValueError(msg)


def _resolved_destination(environment: Environment, name: str, *, environ: Mapping[str, str] | None) -> tuple[dict[str, object], str]:
    """The destination's definition, from its destinations else its sources, its `${VAR}`s replaced, and where it is
    defined; a `parquet-table` in `prod` is refused."""
    if (definition := environment.destinations.get(name)) is not None:
        where = environment.where("destinations", name)
    elif (definition := environment.sources.get(name)) is not None:
        where = environment.where("sources", name)
    else:
        msg = f"destination {name!r} is not defined in {environment.file} [environments.{environment.name}]: define it under destinations"
        raise LookupError(msg)
    sql = str(definition.get("kind")) in {*_MSSQL, "oracle"}
    values = _substitute(definition, where=where, environ=environ, skip_write=sql)  # a SQL `write` table: by its driver, once
    if values.get("kind") == "parquet-table" and environment.name == PROD:
        msg = f"{where}: parquet-table is a dev stand-in for a SQL table, and is refused in {PROD}"
        raise ValueError(msg)
    return values, where


def _validate_source_values(values: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None) -> None:
    kind = str(values.get("kind"))
    match kind:
        case "file":
            _validated(FileConfig, values, where=where)
        case "http":
            _validated(HttpConfig, values, where=where)
        case "mssql" | "oracle":
            _sql_module_and_configs(kind, values, where=where, environ=environ, write=False)
        case _ if ":" in kind:
            _validate_adapter_kind(kind, where=where)
            _validated(_PolicyConfig, values, where=where)
        case _:
            msg = f"{where}: kind {kind!r} is not a source: file, http, mssql, oracle, or an adapter class as package.module:ClassName"
            raise ValueError(msg)


def _validate_destination_values(values: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None) -> None:
    kind = str(values.get("kind"))
    match kind:
        case "parquet-table":
            _validated(ParquetTableConfig, values, where=where)
        case "file":
            if "path" in values:
                msg = f"{where}: a file destination names the folder outputs are written under as root, not path; each output names its own file"
                raise ValueError(msg)
            _validated(FileDestinationConfig, values, where=where)
        case "http":
            _validated(HttpDestinationConfig, values, where=where)
        case "noop":
            _validated(_Destination, values, where=where)
        case _ if kind in _MSSQL or kind == "oracle":
            _sql_module_and_configs(kind, values, where=where, environ=environ, write=True)
        case _ if ":" in kind:
            _validate_adapter_kind(kind, where=where)
        case _:
            msg = f"{where}: kind {kind!r} is not a destination: mssql, oracle, file, http, noop, parquet-table, or an adapter as package.module:name"
            raise ValueError(msg)


def preflight(environment: Environment, *, sources: Iterable[str] = (), destinations: Iterable[str] = (), environ: Mapping[str, str] | None = None) -> list[str]:
    """Every reason these sources and destinations cannot open here, found without opening one: a name the environment
    does not define, a `${VAR}` that is not set (including SQL `write` credentials for destinations), an invalid config
    model, or a `parquet-table` in `prod`. Empty when none."""
    effective_environ = _effective_environ(environment, environ)
    reasons: list[str] = []
    for name in sources:
        if name == FILE:
            continue
        if (definition := environment.sources.get(name)) is None:
            reasons.append(f"source {name!r} is not defined in {environment.file} [environments.{environment.name}]: define it under sources")
            continue
        where = environment.where("sources", name)
        try:
            values = _substitute(definition, where=where, environ=effective_environ, skip_write=True)
            _validate_source_values(values, where=where, environ=effective_environ)
        except (LookupError, ValueError, ImportError) as error:
            reasons.append(str(error))
    for name in destinations:
        try:
            values, where = _resolved_destination(environment, name, environ=effective_environ)
            _validate_destination_values(values, where=where, environ=effective_environ)
        except (LookupError, ValueError, ImportError) as error:
            reasons.append(str(error))
    return reasons
