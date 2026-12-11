"""The environments file: every source and destination, named, with a section per environment, so a model or job repo
holds no address or limit, only credentials and which environment to use. The file's dialect is
`fi_job_contract.environments`': a key a section may not hold, such as a misspelled `providers`, fails.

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
import os
import threading
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast, override

import httpx
from fi_job_contract.env_secrets import extract_env_vars
from fi_job_contract.environments import FI_ENVIRONMENT_ENV, environment_base_dir, read_environment_section, resolve_environments_location, resolve_snapshot_root, substitute_env_vars
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from fi_core.auth import entra_token_provider, resolve_environ
from fi_core.data.layers import FolderLayer, Layer
from fi_core.data.loader import Cache, Loader, Policy
from fi_core.data.shadow import ShadowReport, ShadowRoute
from fi_core.data.source import Source, SourceConfig
from fi_core.files import CredentialKind, FileConfig, FileSource, ParquetDestination
from fi_core.http import HttpConfig, HttpSource, open_client, tls_context
from fi_core.storage import Root

FILE = "file"
"""The source that always exists: files by path or URL."""
WRITE = "write"
"""A SQL source's table of what differs for the login that writes, such as its user and password."""
PROD = "prod"
"""The environment `parquet-table` is refused in."""
_MSSQL = frozenset({"mssql", "mssql-table"})
_LEGACY_TABLE_KEYS = frozenset({"table", "mode"})
"""What a legacy `mssql-table` destination says of its one table, not of the database."""


@dataclass(frozen=True)
class KeyVaultConfig:
    """Azure Key Vault settings declared on an environment section."""

    url: str
    secrets: Mapping[str, str] = field(default_factory=dict)
    """Optional `{ENV_VAR: keyvault-secret-name}` overrides; unlisted vars map to `var.lower().replace('_', '-')`."""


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
        if (given := resolve_snapshot_root(explicit=explicit, env_var_value=env_var_value)) is not None:
            return given
        own = resolve_snapshot_root(environment_snapshot_root=self.snapshot_root, environ=environ, where=f"{self.file} [environments.{self.name}] snapshot_root")
        return _rooted(own, self.base) if own is not None else fallback


def resolve_environment_selector(
    location: str | None = None, environment: str | None = None, *, location_vars: Sequence[str] = (), environment_vars: Sequence[str] = (), environ: Mapping[str, str] | None = None
) -> tuple[str | None, str | None]:
    """The environments file and section to use: each as given, else `FI_ENVIRONMENTS` and `FI_ENVIRONMENT`, else the
    first of a framework's own variables that is set (`location_vars`, `environment_vars`). Blank counts as unset;
    None where nothing names one."""
    env = os.environ if environ is None else environ
    found = resolve_environments_location(location, env_var_names=location_vars, environ=env)
    if environment is not None and environment.strip():
        return found, environment.strip()
    named = (value.strip() for name in (FI_ENVIRONMENT_ENV, *environment_vars) if (value := env.get(name)) is not None and value.strip())
    return found, next(named, None)


def read(location: str | Path, environment: str, *, relative_to: Path | None = None) -> Environment:
    """The section `environment` of the environments file at `location`: a path, relative to `relative_to` or the
    working directory, or `package:file.toml`."""
    raw = read_environment_section(str(location), environment, relative_to=relative_to)
    where = raw.file
    sources: dict[str, Mapping[str, object]] = {}
    for name, definition in raw.sources.items():
        if name == FILE:
            msg = f"{where} [environments.{environment}.sources.{FILE}]: the source named {FILE} always exists, as files by path; name this one otherwise"
            raise ValueError(msg)
        try:
            SourceConfig.model_validate(dict(definition))
        except ValidationError as error:
            msg = f"{where} [environments.{environment}.sources.{name}]: {error}"
            raise ValueError(msg) from None
        sources[name] = dict(definition)
    resolved_base = environment_base_dir(str(location), relative_to=relative_to)
    base = (resolved_base if resolved_base is not None else relative_to or Path.cwd()).absolute()
    return Environment(
        name=raw.name,
        file=where,
        base=base,
        snapshot_root=raw.snapshot_root,
        sources=sources,
        destinations={name: dict(definition) for name, definition in raw.destinations.items()},
        data=tuple(_folder(folder, base, where=where) for folder in raw.data),
        provider=raw.provider,
        providers=_providers(raw.providers, where=f"{where} [environments.{environment}.providers"),
        alerting=dict(raw.alerting) or None,
        keyvault=_keyvault_config(raw.keyvault),
    )


def _keyvault_config(raw: str | Mapping[str, object] | None) -> KeyVaultConfig | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return KeyVaultConfig(url=raw)
    url = str(raw["url"])
    raw_secrets = raw.get("secrets", {})
    secrets = {str(k): str(v) for k, v in cast("Mapping[object, object]", raw_secrets).items()} if isinstance(raw_secrets, Mapping) else {}
    return KeyVaultConfig(url=url, secrets=secrets)


def discover_default_location() -> str | None:
    """Return a bundled default environments location registered via the `fi_core.environments` entry-point group."""
    eps = sorted(importlib.metadata.entry_points(group="fi_core.environments"), key=lambda ep: ep.name)
    return eps[0].value if eps else None


def merge(base: Environment, overlay: Environment) -> Environment:
    """Layer `overlay` over `base`: each source or destination in `overlay` replaces `base`'s whole entry by name
    (never key-by-key), so error messages and manifest variable lists stay unambiguous."""
    return Environment(
        name=overlay.name,
        file=f"{base.file} + {overlay.file}",
        base=overlay.base,
        snapshot_root=overlay.snapshot_root if overlay.snapshot_root is not None else base.snapshot_root,
        sources={**base.sources, **overlay.sources},
        destinations={**base.destinations, **overlay.destinations},
        data=(*overlay.data, *base.data),
        provider=overlay.provider if overlay.provider is not None else base.provider,
        providers={**base.providers, **overlay.providers},
        alerting=overlay.alerting if overlay.alerting is not None else base.alerting,
        keyvault=overlay.keyvault if overlay.keyvault is not None else base.keyvault,
    )


def split_required_vars(environment: Environment) -> tuple[list[str], list[str]]:
    """Return `(read_only_vars, write_only_vars)`: variables needed by read-only sources versus variables needed only by
    source `write` blocks or destinations. CI asserts a read-only quant Key Vault holds none of `write_only_vars`."""
    read_vars: set[str] = set()
    for definition in environment.sources.values():
        read_only_def = {k: v for k, v in definition.items() if k != WRITE}
        non_secrets, secrets = extract_env_vars(read_only_def)
        read_vars.update(non_secrets, secrets)
    write_vars: set[str] = set()
    for definition in environment.sources.values():
        if WRITE in definition:
            non_secrets, secrets = extract_env_vars(definition[WRITE])
            write_vars.update(non_secrets, secrets)
    for definition in environment.destinations.values():
        non_secrets, secrets = extract_env_vars(definition)
        write_vars.update(non_secrets, secrets)
    return sorted(read_vars), sorted(write_vars - read_vars)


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
                msg = f"{here}: a provider's name, or a shadow route as {{ primary = ..., shadow = ..., tolerance = ... }}"
                raise TypeError(msg)
    return parsed


def _shadow(spec: dict[str, object], *, where: str) -> ShadowRoute:
    if unknown := sorted(set(spec) - {"primary", "shadow", "tolerance"}):
        msg = f"{where}: unknown keys {unknown}; a shadow route has primary, shadow and tolerance"
        raise ValueError(msg)
    primary, shadow, tolerance = spec.get("primary"), spec.get("shadow"), spec.get("tolerance", 0.0)
    if not isinstance(primary, str) or not isinstance(shadow, str):
        msg = f"{where}: a shadow route names its primary and shadow providers"
        raise TypeError(msg)
    numbers = cast("dict[str, object]", tolerance).values() if isinstance(tolerance, dict) else [tolerance]
    if any(isinstance(value, bool) or not isinstance(value, int | float) for value in numbers):
        msg = f"{where}: tolerance is a number, or a table of numbers by column, not {tolerance!r}"
        raise TypeError(msg)
    try:
        return ShadowRoute(primary, shadow, cast("float | dict[str, float]", tolerance))
    except ValueError as error:
        msg = f"{where}: {error}"
        raise ValueError(msg) from None


def _substitute(value: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, skip_write: bool) -> dict[str, object]:
    try:
        return cast("dict[str, object]", substitute_env_vars(value, where=where, environ=environ, skip_keys=(WRITE,) if skip_write else ()))
    except LookupError as error:
        msg = f"{error}: set it in the process's environment, such as from a .env file or a secret"
        raise LookupError(msg) from None


def _validated[M: BaseModel](model: type[M], values: Mapping[str, object], *, where: str) -> M:
    try:
        return model.model_validate(dict(values))
    except ValidationError as error:
        msg = f"{where}: {error}"
        raise ValueError(msg) from None


def _adapter(kind: str, values: Mapping[str, object], *, where: str) -> AbstractContextManager[object]:
    """`package.module:name`: a class whose `open(config)` is a context manager that yields what it opens, or a
    callable that returns one."""
    module, _, name = kind.partition(":")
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


def _driver(kind: str, values: Mapping[str, object], *, where: str, environ: Mapping[str, str] | None, write: bool) -> AbstractContextManager[object]:
    """A database from `fi_core.drivers`, imported only now: its extra need not be installed for a run that does not
    use it. `values` has its `write` table as written; that table's `${VAR}`s are replaced once, from `environ`: now
    for a destination (`write`), else as a write begins."""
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
    return cast("AbstractContextManager[object]", open_database(config, write_config=write_config, environ=environ))


def _policy(definition: Mapping[str, object]) -> Policy:
    config = SourceConfig.model_validate(dict(definition))
    return Policy(retries=config.retries, batch_size=config.batch_size, whole=config.kind == FILE, sparse=config.kind == "http", timeout_s=config.timeout_s)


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
        self.policies: Mapping[str, Policy] = {FILE: Policy(whole=True), **{name: _policy(definition) for name, definition in defined.items()}}
        """Retries, batch size, timeout, and whether a source returns every row (`file`) or omits null fields (`http`)."""
        self.limits: Mapping[str, threading.Semaphore] = {name: threading.Semaphore(SourceConfig.model_validate(dict(definition)).max_concurrent) for name, definition in defined.items()}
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
    effective_environ = resolve_environ(environment.keyvault.url, secret_map=environment.keyvault.secrets, base=environ) if environment is not None and environment.keyvault is not None else environ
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
            return cast("AbstractContextManager[Source]", _adapter(kind, values, where=where))
        case _:
            msg = f"{where}: kind {kind!r} is not a source: file, http, mssql, oracle, or an adapter class as package.module:ClassName"
            raise ValueError(msg)


@contextmanager
def _http_source(config: HttpConfig) -> Generator[Source]:
    """A client whose transport never retries: the loader's is the one retry loop, within the load's deadline."""
    token_provider = entra_token_provider(config.scope) if config.scope is not None else None
    with open_client(str(config.url), headers=config.headers, timeout_s=config.timeout_s, transport=httpx.HTTPTransport(verify=tls_context()), token_provider=token_provider) as client:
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
    values, where = _resolved_destination(environment, name, environ=environ)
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
            return cast("AbstractContextManager[object]", open_client(str(config.url), headers=config.headers, timeout_s=config.timeout_s))
        case "noop":
            _validated(_Destination, values, where=where)
            return nullcontext(NoopDestination(name))
        case _ if kind in _MSSQL or kind == "oracle":
            return _driver(kind, values, where=where, environ=environ, write=True)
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


def preflight(environment: Environment, *, sources: Iterable[str] = (), destinations: Iterable[str] = (), environ: Mapping[str, str] | None = None) -> list[str]:
    """Every reason these sources and destinations cannot open here, found without opening one: a name the environment
    does not define, a `${VAR}` that is not set, a `parquet-table` in `prod`. Empty when none."""
    reasons: list[str] = []
    for name in sources:
        if name == FILE:
            continue
        if (definition := environment.sources.get(name)) is None:
            reasons.append(f"source {name!r} is not defined in {environment.file} [environments.{environment.name}]: define it under sources")
            continue
        try:
            _substitute(definition, where=environment.where("sources", name), environ=environ, skip_write=True)
        except LookupError as error:
            reasons.append(str(error))
    for name in destinations:
        try:
            _resolved_destination(environment, name, environ=environ)
        except (LookupError, ValueError) as error:
            reasons.append(str(error))
    return reasons
