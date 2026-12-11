"""Authentication and secret resolution for `fi-core`.

Two separate responsibilities:
- **Entra bearer tokens (`fi-core[entra]`):** non-interactive token provider for SSO-authenticated HTTP APIs
  (`WorkloadIdentityCredential` / `ManagedIdentityCredential` in AKS, or the desktop WAM broker when opted in).
- **Desktop Key Vault lookup (`fi-core[desktop]`):** dev-only lazy in-memory `Mapping` over Azure Key Vault, never
  installed in production images and never activated by sniffing `CI` or `KUBERNETES_SERVICE_HOST`. Interactive desktop
  lookup activates only when both `fi-core[desktop]` is installed AND the user has explicitly run `ficore auth login`
  on this machine. Secrets are held in memory for the session only (no disk cache, no `keyring`)."""

import importlib.util
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Protocol, cast, override

_MISSING = object()


class SecretFetcher(Protocol):
    """Fetches one secret value by Key Vault secret name; returns `None` when absent."""

    def get_secret(self, name: str) -> str | None: ...


class _Token(Protocol):
    @property
    def token(self) -> str: ...


class _TokenCredential(Protocol):
    def get_token(self, *scopes: str) -> _Token: ...


def var_to_secret_name(var_name: str, mapping: Mapping[str, str] = {}) -> str:
    """Map an environment variable name to a Key Vault secret name (explicit override, else lower-case hyphenated)."""
    if var_name in mapping:
        return mapping[var_name]
    return var_name.lower().replace("_", "-")


class KeyVaultEnviron(Mapping[str, str]):
    """Lazy in-memory environment mapping: checks `base` first, then fetches missing variables once from Key Vault."""

    def __init__(self, base: Mapping[str, str], fetcher: SecretFetcher, *, secret_map: Mapping[str, str] = {}) -> None:
        self._base = base
        self._fetcher = fetcher
        self._secret_map = dict(secret_map)
        self._cache: dict[str, str | object] = {}

    def _lookup(self, key: str) -> str | None:
        if key in self._base:
            return self._base[key]
        if key in self._cache:
            cached = self._cache[key]
            return None if cached is _MISSING else cast("str", cached)
        secret_name = var_to_secret_name(key, self._secret_map)
        found = self._fetcher.get_secret(secret_name)
        self._cache[key] = _MISSING if found is None else found
        return found

    def refresh(self, key: str) -> str | None:
        """Clear any cached in-memory value for `key` and re-fetch once from Key Vault (for credential rotation)."""
        self._cache.pop(key, None)
        if key in self._base:
            return self._base[key]
        secret_name = var_to_secret_name(key, self._secret_map)
        found = self._fetcher.get_secret(secret_name)
        self._cache[key] = _MISSING if found is None else found
        return found

    @override
    def __getitem__(self, key: str) -> str:
        found = self._lookup(key)
        if found is None:
            raise KeyError(key)
        return found

    @override
    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._lookup(key) is not None

    @override
    def __iter__(self) -> Iterator[str]:
        seen = set(self._base)
        yield from self._base
        for key, value in self._cache.items():
            if key not in seen and value is not _MISSING:
                yield key

    @override
    def __len__(self) -> int:
        extra = sum(1 for key, value in self._cache.items() if key not in self._base and value is not _MISSING)
        return len(self._base) + extra


def desktop_marker_path() -> Path:
    """User-profile path for the desktop auth opt-in marker (never inside a repository)."""
    if sys.platform == "win32" and (appdata := os.environ.get("LOCALAPPDATA")):
        return Path(appdata) / "ficore" / "desktop-auth.json"
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return config_home / "ficore" / "desktop-auth.json"


def assert_outside_git_repo(path: Path) -> None:
    """Refuse to write auth markers inside any git working tree."""
    resolved = path.resolve()
    for candidate in (resolved.parent, *resolved.parent.parents):
        if (candidate / ".git").exists():
            msg = f"refusing to write auth state at {resolved}: path is inside a git repository ({candidate})"
            raise ValueError(msg)


def desktop_package_installed() -> bool:
    """Whether the dev-only `fi-core[desktop]` extra is installed in this Python environment."""
    return importlib.util.find_spec("azure.identity.broker") is not None and importlib.util.find_spec("azure.keyvault.secrets") is not None


def desktop_opt_in_active(*, marker_path: Path | None = None) -> bool:
    """True only when `fi-core[desktop]` is installed AND the user has opted in via `ficore auth login`."""
    marker = desktop_marker_path() if marker_path is None else marker_path
    return desktop_package_installed() and marker.is_file()


def read_opt_in_marker(marker_path: Path | None = None) -> dict[str, str] | None:
    """Read the local desktop opt-in marker, or None when absent."""
    marker = desktop_marker_path() if marker_path is None else marker_path
    if not marker.is_file():
        return None
    parsed: object = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        return None
    return {str(k): str(v) for k, v in cast("dict[object, object]", parsed).items() if isinstance(v, str)}


def write_opt_in_marker(*, client_id: str | None = None, tenant_id: str | None = None, marker_path: Path | None = None) -> Path:
    """Record desktop opt-in outside any git repo (stores non-secret client/tenant ids only, never tokens or secrets)."""
    marker = desktop_marker_path() if marker_path is None else marker_path
    assert_outside_git_repo(marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, str] = {"mode": "desktop"}
    if client_id is not None:
        payload["client_id"] = client_id
    if tenant_id is not None:
        payload["tenant_id"] = tenant_id
    marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return marker


def remove_opt_in_marker(*, marker_path: Path | None = None) -> bool:
    """Disable desktop opt-in on this machine. Returns True if a marker was removed."""
    marker = desktop_marker_path() if marker_path is None else marker_path
    if not marker.is_file():
        return False
    marker.unlink()
    return True


def entra_token_provider(scope: str, *, marker_path: Path | None = None, credential: _TokenCredential | None = None) -> Callable[[], str]:
    """Return a callable producing Entra bearer tokens for `scope` (production Workload/Managed Identity or desktop broker)."""
    if credential is not None:
        return lambda: credential.get_token(scope).token
    if desktop_opt_in_active(marker_path=marker_path):
        from fi_core.auth import _desktop  # noqa: PLC0415 -- optional [desktop] extra

        settings = read_opt_in_marker(marker_path) or {}
        cred = _desktop.broker_credential(client_id=settings.get("client_id"), tenant_id=settings.get("tenant_id"))
        return lambda: cred.get_token(scope).token
    try:
        from azure.identity import ManagedIdentityCredential, WorkloadIdentityCredential  # noqa: PLC0415 -- optional [entra] extra
    except ImportError as error:
        msg = f"HTTP source scope {scope!r} requires the [entra] extra: install fi-core[entra]"
        raise ImportError(msg) from error
    raw_cred = WorkloadIdentityCredential() if os.environ.get("AZURE_FEDERATED_TOKEN_FILE") is not None else ManagedIdentityCredential()

    def _get_token() -> str:
        token: object = raw_cred.get_token(scope).token
        if not isinstance(token, str):
            msg = f"Entra credential returned non-string token for scope {scope!r}"
            raise TypeError(msg)
        return token

    return _get_token


def resolve_environ(
    vault_url: str | None, *, secret_map: Mapping[str, str] = {}, base: Mapping[str, str] | None = None, marker_path: Path | None = None, fetcher: SecretFetcher | None = None
) -> Mapping[str, str]:
    """Return `base` (default `os.environ`), wrapped in a lazy in-memory `KeyVaultEnviron` only when `vault_url` is set
    and either an explicit `fetcher` is provided or desktop opt-in is active on this machine."""
    effective_base: Mapping[str, str] = os.environ if base is None else base
    if vault_url is None:
        return effective_base
    if fetcher is not None:
        return KeyVaultEnviron(effective_base, fetcher, secret_map=secret_map)
    if not desktop_opt_in_active(marker_path=marker_path):
        return effective_base
    from fi_core.auth import _desktop  # noqa: PLC0415 -- optional [desktop] extra

    settings = read_opt_in_marker(marker_path) or {}
    kv_fetcher = _desktop.KeyVaultSecretFetcher(vault_url, client_id=settings.get("client_id"), tenant_id=settings.get("tenant_id"))
    return KeyVaultEnviron(effective_base, kv_fetcher, secret_map=secret_map)
