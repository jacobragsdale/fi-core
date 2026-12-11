"""Dev-only interactive desktop sign-in and Key Vault secret client (`fi-core[desktop]`).

This module imports `azure.identity.broker` and `azure.keyvault.secrets` at module top level on purpose so that
production container builds can mechanically assert `ficore auth check-no-desktop` (or `assert_no_desktop()`)."""

import contextlib
import threading
from pathlib import Path
from typing import cast

import truststore
from azure.identity import DeviceCodeCredential
from azure.identity.broker import InteractiveBrowserBrokerCredential  # ty: ignore[import-not-found] -- optional [desktop] extra
from azure.keyvault.secrets import SecretClient  # ty: ignore[import-not-found] -- optional [desktop] extra

from fi_core.auth import _TokenCredential, remove_opt_in_marker, write_opt_in_marker

KEYVAULT_SCOPE = "https://vault.azure.net/.default"


def broker_credential(*, client_id: str | None = None, tenant_id: str | None = None, device_code: bool = False) -> _TokenCredential:
    """Interactive desktop credential: WAM broker (Windows VDI and WSL >= 2.4.13) by default, or explicit device code."""
    if device_code:
        if client_id is not None and tenant_id is not None:
            return cast("_TokenCredential", DeviceCodeCredential(client_id=client_id, tenant_id=tenant_id))
        if client_id is not None:
            return cast("_TokenCredential", DeviceCodeCredential(client_id=client_id))
        if tenant_id is not None:
            return cast("_TokenCredential", DeviceCodeCredential(tenant_id=tenant_id))
        return cast("_TokenCredential", DeviceCodeCredential())
    broker_kwargs: dict[str, object] = {"use_default_broker_account": True}
    if client_id is not None:
        broker_kwargs["client_id"] = client_id
    if tenant_id is not None:
        broker_kwargs["tenant_id"] = tenant_id
    return cast("_TokenCredential", InteractiveBrowserBrokerCredential(**broker_kwargs))


class KeyVaultSecretFetcher:
    """Lazy thread-safe Azure Key Vault secret reader backed by the desktop WAM broker or device-code credential."""

    def __init__(self, vault_url: str, *, client_id: str | None = None, tenant_id: str | None = None, device_code: bool = False) -> None:
        self._vault_url = vault_url
        self._client_id = client_id
        self._tenant_id = tenant_id
        self._device_code = device_code
        self._client: object | None = None
        self._lock = threading.Lock()

    def _secret_client(self) -> object:
        with self._lock:
            if self._client is None:
                truststore.inject_into_ssl()
                cred = broker_credential(client_id=self._client_id, tenant_id=self._tenant_id, device_code=self._device_code)
                self._client = SecretClient(vault_url=self._vault_url, credential=cred)
            return self._client

    def get_secret(self, name: str) -> str | None:
        client = self._secret_client()
        try:
            secret = client.get_secret(name)  # ty: ignore[missing-attribute] -- SecretClient from optional extra
        except Exception as error:
            if type(error).__name__ == "ResourceNotFoundError" or getattr(error, "status_code", None) == 404:  # noqa: PLR2004 -- HTTP 404 secret not found
                return None
            msg = f"failed to fetch secret {name!r} from Key Vault {self._vault_url}: {type(error).__name__}: {error}"
            raise RuntimeError(msg) from error
        value: object = getattr(secret, "value", None)
        return value if isinstance(value, str) else None


def login(*, client_id: str | None = None, tenant_id: str | None = None, device_code: bool = False, marker_path: Path | None = None) -> Path:
    """Sign in interactively from a real terminal and write the desktop opt-in marker outside any git repository."""
    truststore.inject_into_ssl()
    cred = broker_credential(client_id=client_id, tenant_id=tenant_id, device_code=device_code)
    cred.get_token(KEYVAULT_SCOPE)
    return write_opt_in_marker(client_id=client_id, tenant_id=tenant_id, device_code=device_code, marker_path=marker_path)


def logout(*, marker_path: Path | None = None) -> bool:
    """Remove the local desktop opt-in marker."""
    with contextlib.suppress(OSError):
        return remove_opt_in_marker(marker_path=marker_path)
    return False
