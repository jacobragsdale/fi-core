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
the same source opened as a destination replaces the variables of both, naming any that are not set.

A relative path in the file (a `data` folder, a `root`, `snapshot_root`) is relative to the file's folder, whatever the
working directory, once its `${VAR}`s are replaced.

Sources: `file` (which always exists, as files by path), `mssql`, `oracle` (the `[mssql]` and `[oracle]` extras,
imported only when used), or an adapter class, `package.module:ClassName`, whose `open(config)` is a context manager
that yields its source. Destinations: `mssql` (and its legacy spelling `mssql-table`), `oracle`, `file`, `noop`,
`parquet-table` (a dev stand-in for a SQL table, refused in `prod`), or an adapter."""

import importlib
import importlib.metadata
import importlib.resources
import os
import re
import sys
import threading
import tomllib
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, cast, override

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from fi_core._vars import VAR_PATTERN, substitute
from fi_core.data.layers import FolderLayer, Layer
from fi_core.data.loader import Cache, Loader, Policy
from fi_core.data.source import Source, SourceConfig
from fi_core.files import CredentialKind, FileConfig, FileSource, ParquetDestination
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
SOURCE_KINDS = frozenset({"mssql", "oracle", "file"})
DESTINATION_KINDS = frozenset({"mssql", "oracle", "file", "mssql-table", "parquet-table", "noop"})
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
    "NoopDestination",
    "OpenedSources",
    "ParquetTableConfig",
    "discover_default_location",
    "load_env_file",
    "open_destination",
    "open_loader",
    "open_source",
    "open_sources",
    "read",
    "repo_root",
    "resolve_environment_selector",
    "substitute",
]


class _PolicyConfig(SourceConfig):
    """`SourceConfig` plus optional `whole`/`sparse` flags that custom adapters can declare."""

    whole: bool | None = None
    sparse: bool | None = None


class _Section(BaseModel):
    """One `[environments.<name>]` section as written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_root: str | None = Field(default=None, min_length=1)
    windows_snapshot_root: str | None = Field(default=None, min_length=1)
    sources: dict[str, dict[str, object]] = {}
    destinations: dict[str, dict[str, object]] = {}
    alerting: dict[str, object] = {}
    data: list[str] = []
    provider: str | None = Field(default=None, min_length=1)
    providers: dict[str, Annotated[str, Field(min_length=1)]] = {}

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
    windows_snapshot_root: str | None = None
    """Optional Windows path or UNC share used instead of `snapshot_root` when running on Windows."""
    sources: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    """Each source's definition, by name; checked against `SourceConfig` when read."""
    destinations: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    data: tuple[Path, ...] = ()
    """Folders of files, one per dataset, that answer a dataset before its source does, as a laptop's environment serves
    a SQL dataset from files. A relative folder is the environments file's folder's."""
    provider: str | None = None
    """The provider that answers each dataset that has it; None: each dataset's own default."""
    providers: Mapping[str, str] = field(default_factory=dict)
    """Per dataset, by name: the provider that answers it."""
    alerting: Mapping[str, object] | None = None

    def where(self, section: str, name: str | None = None) -> str:
        return f"{self.file} [environments.{self.name}.{section}{f'.{name}' if name is not None else ''}]"

    def resolved_snapshot_root(self, *, explicit: str | None = None, env_var_value: str | None = None, fallback: str | None = None, environ: Mapping[str, str] | None = None) -> str | None:
        """The snapshot root: `explicit`, else `env_var_value` (a framework's variable), else this environment's (using
        `windows_snapshot_root` on Windows when set, with its `${VAR}` replaced and relative to `base`), else
        `fallback`. The caller anchors the others."""
        if (given := _blank_none(explicit) or _blank_none(env_var_value)) is not None:
            return given
        selected = _select_root(self.snapshot_root, self.windows_snapshot_root)
        if (own := _blank_none(selected)) is None:
            return fallback
        key = "windows_snapshot_root" if sys.platform == "win32" and self.windows_snapshot_root is not None else "snapshot_root"
        return _rooted(cast("str", substitute(own, where=f"{self.file} [environments.{self.name}] {key}", environ=environ)), self.base)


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
        windows_snapshot_root=raw.windows_snapshot_root,
        sources=raw.sources,
        destinations=raw.destinations,
        data=data_folders,
        provider=raw.provider,
        providers=raw.providers,
        alerting=raw.alerting or None,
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


def repo_root(directory: Path) -> Path:
    """The nearest folder at or above `directory` that holds a `pyproject.toml`; without one, `directory`."""
    return next((parent for parent in (directory, *directory.parents) if (parent / "pyproject.toml").exists()), directory)


def discover_default_location() -> str | None:
    """Return a bundled default environments location registered via the `fi_core.environments` entry-point group."""
    eps = sorted(importlib.metadata.entry_points(group="fi_core.environments"), key=lambda ep: ep.name)
    return eps[0].value if eps else None


def _is_absolute_or_url(value: str) -> bool:
    return "://" in value or Path(value).is_absolute() or value.startswith(("\\\\", "//")) or bool(_DRIVE.match(value))


def _select_root(root: str | None, windows_root: str | None) -> str | None:
    return windows_root if sys.platform == "win32" and windows_root is not None else root


def _folder(folder: str, base: Path, *, where: str) -> Path:
    path = Path(folder)
    if not path.is_absolute():
        path = base / path
    if not path.is_dir():
        msg = f"{where}: data folder {folder} is not a folder; there is no {path}"
        raise FileNotFoundError(msg)
    return path


def _rooted(root: str, base: Path) -> str:
    """A URL, Windows drive/UNC path, or absolute path as written; any other path joined to `base`."""
    return root if _is_absolute_or_url(root) else str(base / root)


def _skip_keys_for_platform(value: Mapping[str, object], *, skip_write: bool) -> tuple[str, ...]:
    skip: list[str] = [WRITE] if skip_write else []
    if value.get("kind") in {"file", "parquet-table"}:
        if sys.platform == "win32" and value.get("windows_root") is not None:
            skip.append("root")
        elif sys.platform != "win32":
            skip.append("windows_root")
    return tuple(skip)


def _substitute(value: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, skip_write: bool) -> dict[str, object]:
    try:
        return cast("dict[str, object]", substitute(value, where=where, environ=environ, skip_keys=_skip_keys_for_platform(value, skip_write=skip_write)))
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
    return Policy(retries=config.retries, batch_size=config.batch_size, whole=whole, sparse=bool(config.sparse), timeout_s=config.timeout_s)


def _max_concurrent(definition: Mapping[str, object], *, where: str = "source", environ: Mapping[str, str] | None = None) -> int:
    return _validated(_PolicyConfig, _resolve_setting_vars(definition, where=where, environ=environ), where=where).max_concurrent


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
        """Retries, batch size, timeout, and whether a source returns every row (`file`) or omits null fields."""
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
    with ExitStack() as stack:
        yield OpenedSources(environment, stack, environ=environ)


@contextmanager
def open_loader(
    environment: Environment | None, *, environ: Mapping[str, str] | None = None, layers: Sequence[Layer] = (), deadline_s: float | None = None, cache: Cache | None = None
) -> Generator[Loader]:
    """A `Loader` over the environment's sources (`open_sources`), with their limits and policies, its data folders as
    layers after `layers`, and its provider choices; the sources close when the block ends."""
    with open_sources(environment, environ=environ) as sources:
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
            chosen = _select_root(files.root, files.windows_root)
            root = _rooted(chosen, base) if chosen is not None and base is not None else chosen
            return nullcontext(FileSource(root, files.credential_kind))
        case "mssql" | "oracle":
            return cast("AbstractContextManager[Source]", _driver(kind, values, where=where, environ=environ, write=False))
        case _ if ":" in kind:
            _validated(_PolicyConfig, values, where=where)
            return cast("AbstractContextManager[Source]", _adapter(kind, values, where=where))
        case _:
            msg = f"{where}: kind {kind!r} is not a source: file, mssql, oracle, or an adapter class as package.module:ClassName"
            raise ValueError(msg)


class _Destination(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: str


class ParquetTableConfig(_Destination):
    kind: Literal["parquet-table"] = "parquet-table"
    root: str
    """The folder that holds one `NAME.parquet` per table."""
    windows_root: str | None = None
    """Optional Windows path or UNC share used instead of `root` on Windows."""


class FileDestinationConfig(_Destination):
    kind: Literal["file"] = "file"
    root: str
    """The folder or URL that outputs are written under."""
    windows_root: str | None = None
    """Optional Windows path or UNC share (`\\\\server\\share\\...`) used instead of `root` on Windows."""
    credential_kind: CredentialKind | None = None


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
    | `noop` | `NoopDestination` |
    | `package.module:name` | what its `open(config)` yields |
    """
    values, where = _resolved_destination(environment, name, environ=environ)
    kind = str(values.get("kind"))
    match kind:
        case "parquet-table":
            config = _validated(ParquetTableConfig, values, where=where)
            chosen = _select_root(config.root, config.windows_root) or config.root
            return nullcontext(ParquetDestination(Root.at(_rooted(chosen, environment.base))))
        case "file":
            if "path" in values:
                msg = f"{where}: a file destination names the folder outputs are written under as root, not path; each output names its own file"
                raise ValueError(msg)
            files = _validated(FileDestinationConfig, values, where=where)
            chosen = _select_root(files.root, files.windows_root) or files.root
            return nullcontext(FileSource(credential_kind=files.credential_kind).locate(_rooted(chosen, environment.base)))
        case "noop":
            _validated(_Destination, values, where=where)
            return nullcontext(NoopDestination(name))
        case _ if kind in _MSSQL or kind == "oracle":
            return _driver(kind, values, where=where, environ=environ, write=True)
        case _ if ":" in kind:
            return _adapter(kind, values, where=where)
        case _:
            msg = f"{where}: kind {kind!r} is not a destination: mssql, oracle, file, noop, parquet-table, or an adapter as package.module:name"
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
