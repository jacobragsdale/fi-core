"""`${VAR}` references in configuration: finding them, classifying each as plain or secret, and replacing them.
Pure: standard library only.

A variable is a secret unless it is explicitly allowlisted or it matches a known-safe name, suffix, or config key and
neither its name nor its key path carries a sensitive indicator. Sensitive indicators always win, so a mistake
over-protects a value instead of leaking it into a ConfigMap. Never widen the safe lists without a reason."""

import os
import re
from collections.abc import Collection, Mapping

VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

__all__ = ["SAFE_NON_SECRET_KEYS", "SAFE_NON_SECRET_SUFFIXES", "SAFE_NON_SECRET_VARS", "SENSITIVE_INDICATORS", "VAR_PATTERN", "find_vars", "is_secret", "substitute"]

SENSITIVE_INDICATORS: tuple[str, ...] = (
    "SECRET",
    "PASSWORD",
    "PWD",
    "PASS",
    "TOKEN",
    "KEY",
    "WEBHOOK",
    "CONN",
    "DSN",
    "AUTH",
    "CREDENTIAL",
    "CERT",
    "PRIVATE",
    "SIGNING",
    "COOKIE",
    "SESSION",
    "BEARER",
    "SAS",
    "SIG",
    "PAT",
    "JWT",
)
"""Upper-case substrings that mark a variable name or key path as sensitive."""
_TOKEN_INDICATORS: frozenset[str] = frozenset({"PAT"})
"""Short indicators matched on whole identifier tokens so e.g. `PAT` does not shadow `_PATH`."""
_TOKEN_SPLIT = re.compile(r"[^A-Z0-9]+")

SAFE_NON_SECRET_VARS: frozenset[str] = frozenset(
    {
        "FI_ENVIRONMENT",
        "FI_ENVIRONMENTS",
        "JOB_FRAMEWORK_SNAPSHOT_ROOT",
        "JOB_FRAMEWORK_LOG_LEVEL",
        "JOB_FRAMEWORK_LOG_FORMAT",
        "JOB_FRAMEWORK_GIT_SHA",
        "JOB_FRAMEWORK_IMAGE",
        "TRELLIS_ENVIRONMENT",
        "ENVIRONMENT",
        "ENV",
        "LOG_LEVEL",
        "TZ",
        "TIMEZONE",
    }
)
"""Exact variable names that are never secret, unless a sensitive indicator appears in the name or key path."""

SAFE_NON_SECRET_SUFFIXES: tuple[str, ...] = (
    "_ENV",
    "_ENVIRONMENT",
    "_HOST",
    "_HOSTNAME",
    "_PORT",
    "_SCHEMA",
    "_DATABASE",
    "_DB_NAME",
    "_ROOT",
    "_DIR",
    "_PATH",
    "_PREFIX",
    "_BUCKET",
    "_CONTAINER",
    "_REGION",
    "_TIMEOUT",
    "_TIMEOUT_S",
    "_MAX_ROWS",
    "_WORKERS",
    "_CHANNEL",
    "_SENDER",
    "_RECIPIENTS",
    "_LOG_LEVEL",
)

SAFE_NON_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "host",
        "port",
        "schema",
        "root",
        "windows_root",
        "snapshot_root",
        "windows_snapshot_root",
        "timeout_s",
        "max_rows",
        "default_channel",
        "channel",
        "override_channel",
        "sender",
        "from_address",
        "subject_prefix",
        "tls",
        "use_tls",
        "environment",
        "log_level",
    }
)
"""Lower-case leaf config keys (the last segment of a dotted key path) whose values are not secret."""


def _has_sensitive_indicator(text: str) -> bool:
    upper = text.upper()
    tokens = set(_TOKEN_SPLIT.split(upper))
    return any((indicator in tokens) if indicator in _TOKEN_INDICATORS else (indicator in upper) for indicator in SENSITIVE_INDICATORS)


def is_secret(var_name: str, *, key_path: str = "", extra_plain: Collection[str] = ()) -> bool:
    """Return True unless `var_name` is allowlisted, or is provably safe by name, suffix, or `key_path` leaf.

    `key_path` is the dotted path of the config key whose value references the variable, e.g.
    `sources.warehouse.host`.
    """
    if var_name in extra_plain:
        return False
    if _has_sensitive_indicator(var_name) or _has_sensitive_indicator(key_path):
        return True
    upper = var_name.upper()
    if upper in SAFE_NON_SECRET_VARS or upper.endswith(SAFE_NON_SECRET_SUFFIXES):
        return False
    leaf = key_path.rsplit(".", 1)[-1].lower()
    return leaf not in SAFE_NON_SECRET_KEYS


def find_vars(value: object, *, extra_plain: Collection[str] = ()) -> tuple[set[str], set[str]]:
    """Walk strings, mappings, lists, and tuples for `${VAR}` references without resolving them.

    Returns `(env_vars, secret_vars)`; a variable referenced anywhere in a secret context is only a secret.
    """
    env_vars: set[str] = set()
    secret_vars: set[str] = set()

    def walk(node: object, key_path: str) -> None:
        if isinstance(node, str):
            for match in VAR_PATTERN.finditer(node):
                var_name = match.group(1)
                in_url_query = "?" in node[: match.start()]
                target = secret_vars if in_url_query or is_secret(var_name, key_path=key_path, extra_plain=extra_plain) else env_vars
                target.add(var_name)
        elif isinstance(node, Mapping):
            for key, item in node.items():
                walk(item, f"{key_path}.{key}" if key_path else str(key))
        elif isinstance(node, list | tuple):
            for item in node:
                walk(item, key_path)

    walk(value, "")
    env_vars -= secret_vars
    return env_vars, secret_vars


def substitute(value: object, *, where: str, environ: Mapping[str, str] | None = None, skip_keys: Collection[str] = ()) -> object:
    """`value` with every `${VAR}` in its strings replaced from `environ` (default `os.environ`).

    Mappings, lists, and tuples are walked recursively. A mapping entry whose key is in `skip_keys` is kept as written,
    so `skip_keys=("write",)` opens a source read-only without demanding its write credentials. Every variable that is
    not set is named in one `LookupError`.
    """
    env = os.environ if environ is None else environ
    missing: dict[str, None] = {}

    def replace(found: re.Match[str]) -> str:
        var_name = found.group(1)
        if var_name in env:
            return env[var_name]
        missing[var_name] = None
        return found.group(0)

    def walk(node: object) -> object:
        if isinstance(node, str):
            return VAR_PATTERN.sub(replace, node)
        if isinstance(node, Mapping):
            return {str(key): item if key in skip_keys else walk(item) for key, item in node.items()}
        if isinstance(node, list):
            return [walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(walk(item) for item in node)
        return node

    result = walk(value)
    if missing:
        names = ", ".join(f"${{{name}}}" for name in missing)
        verb = "is" if len(missing) == 1 else "are"
        msg = f"{where} needs {names}, which {verb} not set in the environment"
        raise LookupError(msg)
    return result
