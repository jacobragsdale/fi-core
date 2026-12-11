"""Ergonomic I/O entry points for notebooks, scripts, and APIs: `load`, `load_arrow`, `load_many`, `compare`,
`explain`, and `session`.

This module is strictly I/O and is listed in `FORBIDDEN` for model and batch transform code. `Dataset` stays a pure
declaration; all loading flows through `fi_core.data.loader.Loader` and `fi_core.environments.open_loader`."""

import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import Self, cast
from urllib.parse import urlsplit

import pandas as pd
import pyarrow as pa

from fi_core.auth import KeyVaultEnviron, resolve_environ
from fi_core.data.dataset import Dataset, Http, Provider, sql_binds
from fi_core.data.layers import FolderLayer, Layer, Patches, SnapshotLayer, first_date
from fi_core.data.loader import Cache, DatasetRead, LoadBind, Loader, Reads, load_all
from fi_core.data.shadow import ShadowReport, ShadowRoute
from fi_core.data.source import Bind
from fi_core.diff import Tolerance
from fi_core.drivers import _login
from fi_core.environments import FI_ENVIRONMENTS_ENV, Environment, discover_default_location, load_env_file, open_loader, read, resolve_environment_selector, variables
from fi_core.storage import Root

type Entries = str | Path | Sequence[str | Path] | None
"""One path/URL or a sequence of them, for `data=` layers or `patches=` folders."""

__all__ = ["Entries", "LoadExplanation", "Session", "compare", "explain", "load", "load_arrow", "load_many", "session"]


@dataclass(frozen=True)
class LoadExplanation:
    """What `load(dataset, ...)` would do without fetching any data."""

    dataset: str
    environment: str | None
    environment_file: str | None
    layer: str | None
    provider: str | None
    provider_rule: str
    source: str
    source_kind: str | None
    source_target: str | None
    batches: int | None
    sql: str | None
    required_vars: Mapping[str, bool]
    """Each `${VAR}` the active source needs, mapped to whether it is currently set."""

    def summary(self) -> str:
        lines = [f"Dataset {self.dataset!r}"]
        if self.environment is not None:
            lines.append(f"  environment: {self.environment} ({self.environment_file})")
        if self.layer is not None:
            lines.append(f"  answered by layer: {self.layer}")
        else:
            prov = self.provider if self.provider is not None else "default"
            lines.append(f"  provider: {prov} ({self.provider_rule})")
            target = f" ({self.source_kind}: {self.source_target})" if self.source_target is not None else (f" ({self.source_kind})" if self.source_kind is not None else "")
            lines.append(f"  source: {self.source}{target}")
            if self.batches is not None:
                lines.append(f"  batches: {self.batches}")
            if self.required_vars:
                vars_text = ", ".join(f"{name}={'set' if ok else 'MISSING'}" for name, ok in sorted(self.required_vars.items()))
                lines.append(f"  vars: {vars_text}")
            if self.sql is not None:
                lines.append("  sql: " + self.sql.strip().splitlines()[0][:120])
        return "\n".join(lines)


class Session:
    """Reusable thread-safe loading session across notebook cells or a context-managed block.

    Holds open sources from `open_loader` until `.close()` or exit from `with`. Call `.load()`, `.load_arrow()`,
    `.load_many()`, `.compare()`, or `.explain()` repeatedly without paying per-call connection handshakes."""

    def __init__(
        self,
        *,
        environment: str | None = None,
        env_file: str | Path | None = None,
        environments: str | Path | None = None,
        data: Entries = None,
        patches: Entries = None,
        environ: Mapping[str, str] | None = None,
        base_dir: Path | None = None,
        deadline_s: float | None = None,
        cache: Cache | None = None,
        on_shadow: Callable[[ShadowReport], None] | None = None,
    ) -> None:
        self._base_dir = Path.cwd() if base_dir is None else base_dir
        raw_env = os.environ if environ is None else environ
        self._merged_environ: Mapping[str, str]
        if isinstance(raw_env, KeyVaultEnviron) and env_file is None:
            self._merged_environ, self._env_base = raw_env, self._base_dir
            from_env_file = False
        else:
            base_env = dict(raw_env)
            merged, env_base = load_env_file(env_file, base_dir=self._base_dir, environ=base_env, required=env_file is not None)
            self._merged_environ, self._env_base = merged, env_base
            from_env_file = environments is None and FI_ENVIRONMENTS_ENV not in base_env and FI_ENVIRONMENTS_ENV in merged
        relative_to = self._env_base if from_env_file else self._base_dir
        self._environment = _resolve_env(environment=environment, environments=environments, environ=self._merged_environ, relative_to=relative_to)
        self._layers = _build_layers(data, self._base_dir)
        self._patches = _build_patches(patches, self._base_dir)
        self._stack = ExitStack()
        self._loader: Loader = self._stack.enter_context(open_loader(self._environment, environ=self._merged_environ, layers=self._layers, deadline_s=deadline_s, cache=cache, on_shadow=on_shadow))
        self._closed = False
        self._lock = threading.Lock()
        self._last_read: DatasetRead | None = None

    @property
    def environment(self) -> Environment | None:
        return self._environment

    @property
    def last_read(self) -> DatasetRead | None:
        """The `DatasetRead` recorded by the most recent `.load()` or `.load_arrow()` call."""
        with self._lock:
            return self._last_read

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._stack.close()
                self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        self.close()

    def load(
        self,
        dataset: Dataset,
        *,
        as_of: date | str | None = None,
        portfolios: Sequence[str] | None = None,
        provider: str | None = None,
        data: Entries = None,
        patches: Entries = None,
        scope: Mapping[str, LoadBind] | None = None,
        fresh: bool = False,
        **needs: LoadBind,
    ) -> pd.DataFrame:
        """Load one standalone `Dataset` as a validated pandas `DataFrame`."""
        self._check_open()
        _validate_needs(dataset, needs)
        layers = [*_build_layers(data, self._base_dir), *self._loader.layers] if data is not None else self._loader.layers
        patch = _build_patches(patches, self._base_dir) if patches is not None else self._patches
        binds = _assemble_binds(as_of=as_of, portfolios=portfolios, scope=scope, needs=needs, layers=layers)
        reads = Reads()
        loader = self._scoped_loader(dataset, layers=layers, provider=provider, reads=reads)
        _check_sql_binds(dataset, loader, binds, layers=layers, environment=self._environment, base_dir=self._base_dir)
        result = loader.load(dataset, fresh=fresh, **binds)
        with self._lock:
            self._last_read = reads.get(dataset.name)
        if patch is not None:
            patch.check([dataset.name])
            resolved_date = binds.get("as_of_date")
            result = patch.apply(dataset, result, as_of_date=resolved_date if isinstance(resolved_date, date) else None)
        return result

    def load_arrow(
        self,
        dataset: Dataset,
        *,
        as_of: date | str | None = None,
        portfolios: Sequence[str] | None = None,
        provider: str | None = None,
        data: Entries = None,
        patches: Entries = None,
        scope: Mapping[str, LoadBind] | None = None,
        fresh: bool = False,
        **needs: LoadBind,
    ) -> pa.Table:
        """Load one standalone `Dataset` as a canonical PyArrow `Table` conforming to `dataset.arrow_schema()`."""
        self._check_open()
        _validate_needs(dataset, needs)
        layers = [*_build_layers(data, self._base_dir), *self._loader.layers] if data is not None else self._loader.layers
        patch = _build_patches(patches, self._base_dir) if patches is not None else self._patches
        binds = _assemble_binds(as_of=as_of, portfolios=portfolios, scope=scope, needs=needs, layers=layers)
        reads = Reads()
        loader = self._scoped_loader(dataset, layers=layers, provider=provider, reads=reads)
        _check_sql_binds(dataset, loader, binds, layers=layers, environment=self._environment, base_dir=self._base_dir)
        table = loader.load_arrow(dataset, fresh=fresh, **binds)
        with self._lock:
            self._last_read = reads.get(dataset.name)
        if patch is not None:
            patch.check([dataset.name])
            resolved_date = binds.get("as_of_date")
            table = patch.apply_table(dataset, table, as_of_date=resolved_date if isinstance(resolved_date, date) else None)
        return table

    def load_many(
        self,
        datasets: Mapping[str, Dataset],
        *,
        as_of: date | str | None = None,
        portfolios: Sequence[str] | None = None,
        data: Entries = None,
        patches: Entries = None,
        scope: Mapping[str, Bind] | None = None,
        fresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Load a dependency graph of named `Dataset`s (with `.given(...)` needs) in parallel under one session."""
        self._check_open()
        extra_layers = _build_layers(data, self._base_dir) if data is not None else []
        all_layers = [*extra_layers, *self._loader.layers]
        patch = _build_patches(patches, self._base_dir) if patches is not None else self._patches
        merged_scope = _build_scope(as_of=as_of, scope=scope, layers=all_layers)
        normalized = {key: (ds if ds.name else replace(ds, name=key)) for key, ds in datasets.items()}
        result = load_all(
            self._loader, {ds.name: ds for ds in normalized.values()}, merged_scope, portfolios=tuple(portfolios) if portfolios is not None else None, layers=extra_layers, patches=patch, fresh=fresh
        )
        return {key: result.frames[ds.name] for key, ds in normalized.items()}

    def compare(
        self,
        dataset: Dataset,
        primary: str,
        shadow: str,
        *,
        atol: Tolerance = 0.0,
        rtol: Tolerance = 0.0,
        as_of: date | str | None = None,
        portfolios: Sequence[str] | None = None,
        scope: Mapping[str, LoadBind] | None = None,
        **needs: LoadBind,
    ) -> ShadowReport:
        """Load two providers of `dataset` with identical binds and return their `ShadowReport`."""
        self._check_open()
        _validate_needs(dataset, needs)
        binds = _assemble_binds(as_of=as_of, portfolios=portfolios, scope=scope, needs=needs, layers=())
        route = ShadowRoute(primary, shadow, atol=atol, rtol=rtol)
        return self._loader.compare(dataset, route, **binds)

    def explain(
        self,
        dataset: Dataset,
        *,
        as_of: date | str | None = None,
        portfolios: Sequence[str] | None = None,
        provider: str | None = None,
        data: Entries = None,
        scope: Mapping[str, LoadBind] | None = None,
        **needs: LoadBind,
    ) -> LoadExplanation:
        """Describe how `load(dataset, ...)` would resolve without opening any source or fetching rows."""
        self._check_open()
        _validate_needs(dataset, needs)
        layers = [*_build_layers(data, self._base_dir), *self._loader.layers] if data is not None else self._loader.layers
        loader = self._scoped_loader(dataset, layers=layers, provider=provider, reads=None)
        answering = next((layer for layer in layers if layer.answers(dataset)), None)
        prov_name, spec, rule = loader.resolve_with_reason(dataset)
        source_def = self._environment.sources.get(spec.source) if self._environment is not None else None
        source_kind = _source_kind(self._environment, spec.source)
        source_target = _describe_source_target(source_def)
        req_vars: dict[str, bool] = {}
        if source_def is not None:
            effective_environ: Mapping[str, str] = (
                resolve_environ(self._environment.keyvault.url, secret_map=self._environment.keyvault.secrets, base=self._merged_environ)
                if self._environment is not None and self._environment.keyvault is not None and not isinstance(self._merged_environ, KeyVaultEnviron)
                else self._merged_environ
            )
            found = variables(self._environment, sources=[spec.source], destinations=(), snapshot_root=False)
            for var_name in sorted({*found.plain, *found.secrets}):
                req_vars[var_name] = var_name in effective_environ
        binds = _assemble_binds(as_of=as_of, portfolios=portfolios, scope=scope, needs=needs, layers=layers)
        batches = _estimate_batches(dataset, loader, binds)
        sql_text = _read_sql_text(spec, source_kind=source_kind, base_dir=self._base_dir)
        return LoadExplanation(
            dataset=dataset.name,
            environment=self._environment.name if self._environment is not None else None,
            environment_file=self._environment.file if self._environment is not None else None,
            layer=answering.name if answering is not None else None,
            provider=prov_name,
            provider_rule=rule,
            source=spec.source,
            source_kind=source_kind,
            source_target=source_target,
            batches=batches,
            sql=sql_text,
            required_vars=req_vars,
        )

    def _check_open(self) -> None:
        if self._closed:
            msg = "this fi_core.io.Session is closed"
            raise RuntimeError(msg)

    def _scoped_loader(self, dataset: Dataset, *, layers: Sequence[Layer], provider: str | None, reads: Reads | None) -> Loader:
        loader = self._loader
        if layers is not loader.layers:
            loader = replace(loader, layers=layers)
        if provider is not None:
            loader = replace(loader, providers={**loader.providers, dataset.name: provider})
        if reads is not None:
            loader = replace(loader, reads=reads)
        return loader


def session(
    environment: str | None = None,
    *,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    data: Entries = None,
    patches: Entries = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    deadline_s: float | None = None,
    cache: Cache | None = None,
    on_shadow: Callable[[ShadowReport], None] | None = None,
) -> Session:
    """Open a reusable loading session (context manager or manual `.close()` across notebook cells)."""
    return Session(
        environment=environment, env_file=env_file, environments=environments, data=data, patches=patches, environ=environ, base_dir=base_dir, deadline_s=deadline_s, cache=cache, on_shadow=on_shadow
    )


def load(
    dataset: Dataset,
    *,
    environment: str | None = None,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    as_of: date | str | None = None,
    portfolios: Sequence[str] | None = None,
    provider: str | None = None,
    data: Entries = None,
    patches: Entries = None,
    scope: Mapping[str, LoadBind] | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    fresh: bool = False,
    deadline_s: float | None = None,
    cache: Cache | None = None,
    on_shadow: Callable[[ShadowReport], None] | None = None,
    **needs: LoadBind,
) -> pd.DataFrame:
    """Load one standalone `Dataset` as a validated pandas `DataFrame`.

    Opens and closes its sources per call; for loops across many dates or portfolios, open one `session(...)` instead."""
    with session(
        environment=environment, env_file=env_file, environments=environments, data=data, patches=patches, environ=environ, base_dir=base_dir, deadline_s=deadline_s, cache=cache, on_shadow=on_shadow
    ) as active:
        return active.load(dataset, as_of=as_of, portfolios=portfolios, provider=provider, data=None, patches=None, scope=scope, fresh=fresh, **needs)


def load_arrow(
    dataset: Dataset,
    *,
    environment: str | None = None,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    as_of: date | str | None = None,
    portfolios: Sequence[str] | None = None,
    provider: str | None = None,
    data: Entries = None,
    patches: Entries = None,
    scope: Mapping[str, LoadBind] | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    fresh: bool = False,
    deadline_s: float | None = None,
    cache: Cache | None = None,
    on_shadow: Callable[[ShadowReport], None] | None = None,
    **needs: LoadBind,
) -> pa.Table:
    """Load one standalone `Dataset` as a canonical PyArrow `Table` conforming to `dataset.arrow_schema()`."""
    with session(
        environment=environment, env_file=env_file, environments=environments, data=data, patches=patches, environ=environ, base_dir=base_dir, deadline_s=deadline_s, cache=cache, on_shadow=on_shadow
    ) as active:
        return active.load_arrow(dataset, as_of=as_of, portfolios=portfolios, provider=provider, data=None, patches=None, scope=scope, fresh=fresh, **needs)


def load_many(
    datasets: Mapping[str, Dataset],
    *,
    environment: str | None = None,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    as_of: date | str | None = None,
    portfolios: Sequence[str] | None = None,
    data: Entries = None,
    patches: Entries = None,
    scope: Mapping[str, Bind] | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    fresh: bool = False,
    deadline_s: float | None = None,
    cache: Cache | None = None,
    on_shadow: Callable[[ShadowReport], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load a mapping of named `Dataset`s (with `.given(...)` dependencies) in parallel under one session."""
    with session(
        environment=environment, env_file=env_file, environments=environments, data=data, patches=patches, environ=environ, base_dir=base_dir, deadline_s=deadline_s, cache=cache, on_shadow=on_shadow
    ) as active:
        return active.load_many(datasets, as_of=as_of, portfolios=portfolios, data=None, patches=None, scope=scope, fresh=fresh)


def compare(
    dataset: Dataset,
    primary: str,
    shadow: str,
    *,
    atol: Tolerance = 0.0,
    rtol: Tolerance = 0.0,
    environment: str | None = None,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    as_of: date | str | None = None,
    portfolios: Sequence[str] | None = None,
    scope: Mapping[str, LoadBind] | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    deadline_s: float | None = None,
    **needs: LoadBind,
) -> ShadowReport:
    """Compare two providers of `dataset` with identical binds and return their `ShadowReport`."""
    with session(environment=environment, env_file=env_file, environments=environments, environ=environ, base_dir=base_dir, deadline_s=deadline_s) as active:
        return active.compare(dataset, primary, shadow, atol=atol, rtol=rtol, as_of=as_of, portfolios=portfolios, scope=scope, **needs)


def explain(
    dataset: Dataset,
    *,
    environment: str | None = None,
    env_file: str | Path | None = None,
    environments: str | Path | None = None,
    as_of: date | str | None = None,
    portfolios: Sequence[str] | None = None,
    provider: str | None = None,
    data: Entries = None,
    scope: Mapping[str, LoadBind] | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    **needs: LoadBind,
) -> LoadExplanation:
    """Inspect how `load(dataset, ...)` would resolve without opening any database or HTTP connection."""
    with session(environment=environment, env_file=env_file, environments=environments, data=data, environ=environ, base_dir=base_dir) as active:
        return active.explain(dataset, as_of=as_of, portfolios=portfolios, provider=provider, data=None, scope=scope, **needs)


def _resolve_env(*, environment: str | None, environments: str | Path | None, environ: Mapping[str, str], relative_to: Path) -> Environment | None:
    explicit_loc = str(environments) if environments is not None else None
    location, env_name = resolve_environment_selector(explicit_loc, environment, environ=environ)
    if location is None and env_name is not None:
        location = discover_default_location()
    if location is None and env_name is None:
        return None
    if location is None:
        msg = f"environment={env_name!r} was requested, but neither environments=, FI_ENVIRONMENTS, nor a bundled fi_core.environments entry point names an environments.toml file"
        raise ValueError(msg)
    if env_name is None:
        msg = f"environments file {location!r} is set, but no environment was named: pass environment= or set FI_ENVIRONMENT"
        raise ValueError(msg)
    return read(location, env_name, relative_to=relative_to, environ=environ)


def _entries(value: Entries) -> list[str | Path]:
    if value is None:
        return []
    if isinstance(value, str | Path):
        return [value]
    return list(value)


def _build_layers(entries: Entries, base_dir: Path) -> list[Layer]:
    layers: list[Layer] = []
    for entry in _entries(entries):
        text = str(entry)
        root = Root.at(text if "://" in text else (Path(text) if Path(text).is_absolute() else base_dir / text))
        if not root.is_dir():
            msg = f"data={text!r} is neither a folder nor a saved run at {root.location}"
            raise FileNotFoundError(msg)
        layers.append(SnapshotLayer(root) if (root / "run.json").exists() else FolderLayer(root))
    return layers


def _build_patches(entries: Entries, base_dir: Path) -> Patches | None:
    folders = [Root.at(text if "://" in (text := str(entry)) else (Path(text) if Path(text).is_absolute() else base_dir / text)) for entry in _entries(entries)]
    return Patches(folders) if folders else None


def _validate_needs(dataset: Dataset, needs: Mapping[str, LoadBind]) -> None:
    allowed = set(dataset.needs)
    if unknown := sorted(set(needs) - allowed):
        valid = sorted(allowed | {"as_of", "portfolios", "scope"})
        msg = f"load({dataset.name!r}) got unexpected keyword argument(s) {unknown}; valid bind arguments are {valid}"
        raise TypeError(msg)


def _parse_as_of(as_of: date | str | None, scope: Mapping[str, LoadBind] | None, layers: Sequence[Layer]) -> date | None:
    if as_of is not None and scope is not None and "as_of_date" in scope:
        msg = "pass either as_of= or scope={'as_of_date': ...}, not both"
        raise TypeError(msg)
    if isinstance(as_of, str):
        return date.fromisoformat(as_of)
    if as_of is not None:
        return as_of
    if scope is not None:
        found = scope.get("as_of_date")
        if isinstance(found, date):
            return found
        if isinstance(found, str):
            return date.fromisoformat(found)
    return first_date(layers)


def _build_scope[V: LoadBind](*, as_of: date | str | None, scope: Mapping[str, V] | None, layers: Sequence[Layer]) -> dict[str, V]:
    merged: dict[str, V] = dict(scope or {})
    if isinstance(raw_date := merged.get("as_of_date"), str):
        merged["as_of_date"] = cast("V", date.fromisoformat(raw_date))
    if (resolved := _parse_as_of(as_of, scope, layers)) is not None and "as_of_date" not in merged:
        merged["as_of_date"] = cast("V", resolved)
    return merged


def _assemble_binds(*, as_of: date | str | None, portfolios: Sequence[str] | None, scope: Mapping[str, LoadBind] | None, needs: Mapping[str, LoadBind], layers: Sequence[Layer]) -> dict[str, LoadBind]:
    binds = _build_scope(as_of=as_of, scope=scope, layers=layers)
    binds.update(needs)
    if portfolios is not None:
        binds["portfolios"] = list(portfolios)
    return binds


def _source_kind(environment: Environment | None, source_name: str) -> str | None:
    if environment is not None and (source_def := environment.sources.get(source_name)) is not None:
        kind = source_def.get("kind")
        return str(kind) if kind is not None else None
    return "file" if source_name == "file" else None


def _read_sql_text(spec: Provider, *, source_kind: str | None, base_dir: Path) -> str | None:
    query = spec.query
    if isinstance(query, Path):
        if query.suffix.lower() != ".sql":
            return None
        path = query if query.is_absolute() else base_dir / query
        return path.read_text(encoding="utf-8") if path.is_file() else None
    if isinstance(query, str) and not isinstance(query, Http):
        if query.lower().endswith(".sql"):
            raw = Path(query)
            path = raw if raw.is_absolute() else base_dir / raw
            return path.read_text(encoding="utf-8") if path.is_file() else None
        if source_kind in {"mssql", "oracle"}:
            return query
    return None


def _check_sql_binds(dataset: Dataset, loader: Loader, binds: Mapping[str, LoadBind], *, layers: Sequence[Layer], environment: Environment | None, base_dir: Path) -> None:
    if any(layer.answers(dataset) for layer in layers):
        return
    _, spec = loader.resolve(dataset)
    source_kind = _source_kind(environment, spec.source)
    sql_text = _read_sql_text(spec, source_kind=source_kind, base_dir=base_dir)
    if sql_text is None:
        return
    bound = sql_binds(sql_text)
    if "as_of_date" in bound and "as_of_date" not in binds:
        msg = f"dataset {dataset.name!r}'s query binds as_of_date: pass as_of="
        raise ValueError(msg)
    if missing := sorted((bound & set(dataset.needs)) - set(binds)):
        msg = f"dataset {dataset.name!r}'s query binds {missing}: pass {', '.join(f'{name}=' for name in missing)}"
        raise ValueError(msg)


def _sanitize_url(raw: str) -> str:
    """Strip credentials (userinfo), query string, and fragment from a URL before showing it in `explain()`."""
    without_query = raw.split("?", 1)[0].split("#", 1)[0]
    if "://" not in without_query:
        return without_query
    parsed = urlsplit(without_query)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return f"{parsed.scheme}://{netloc}{parsed.path}"


def _describe_source_target(source_def: Mapping[str, object] | None) -> str | None:
    if source_def is None:
        return None
    target: str | None = None
    if "url" in source_def:
        target = _sanitize_url(str(source_def["url"]))
    elif "connection_string" in source_def:
        target = _login.target(str(source_def["connection_string"]))
    elif "server" in source_def:
        db = source_def.get("database")
        target = f"{source_def['server']}/{db}" if db else str(source_def["server"])
    elif "dsn" in source_def:
        target = str(source_def["dsn"])
    elif "root" in source_def:
        target = _sanitize_url(str(source_def["root"]))
    return target


def _estimate_batches(dataset: Dataset, loader: Loader, binds: Mapping[str, LoadBind]) -> int | None:
    if dataset.batch_on is None or dataset.batch_on not in binds:
        return 1
    values = binds[dataset.batch_on]
    if not isinstance(values, list | tuple):
        return 1
    batch_size = loader.batch_size(dataset)
    if batch_size is None or not values:
        return 1
    return math.ceil(len(values) / batch_size)
