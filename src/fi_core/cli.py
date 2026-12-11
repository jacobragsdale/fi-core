"""The `ficore` command-line tool: desktop auth opt-in (`ficore auth login|logout|status|check-no-desktop`) and
environment diagnostics (`ficore doctor`). Never named `fi` because `fi` is a bash reserved word."""

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from fi_core import __version__
from fi_core.auth import assert_no_desktop, desktop_marker_path, desktop_opt_in_active, desktop_package_installed, read_opt_in_marker, remove_opt_in_marker, resolve_environ
from fi_core.environments import FI_ENVIRONMENTS_ENV, discover_default_location, load_env_file, preflight, read, resolve_environment_selector, variables
from fi_core.errors import ExitCode
from fi_core.http import tls_context

__all__ = ["main"]


@dataclass(frozen=True)
class _AuthLoginArgs:
    client_id: str | None
    tenant_id: str | None
    device_code: bool


@dataclass(frozen=True)
class _DoctorArgs:
    environment: str | None
    environments: str | None
    env_file: str | None
    as_json: bool


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ficore", description="fi-core desktop auth and environment diagnostics")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    auth_cmd = sub.add_parser("auth", help="Manage opt-in interactive desktop Key Vault authentication")
    auth_sub = auth_cmd.add_subparsers(dest="auth_command", required=True)
    login_cmd = auth_sub.add_parser("login", help="Sign in interactively and enable desktop Key Vault lookup on this machine")
    login_cmd.add_argument("--client-id", default=None, help="Entra public client application ID")
    login_cmd.add_argument("--tenant-id", default=None, help="Entra tenant ID")
    login_cmd.add_argument("--device-code", action="store_true", help="Use explicit device-code flow (only when allowed by tenant policy)")
    auth_sub.add_parser("logout", help="Disable desktop Key Vault lookup on this machine")
    auth_sub.add_parser("status", help="Show whether desktop Key Vault opt-in is installed and active")
    auth_sub.add_parser("check-no-desktop", help="Verify fi-core[desktop] is NOT installed (for production image builds)")

    doctor_cmd = sub.add_parser("doctor", help="Check an environment's config, variables, and TLS trust store without a model")
    doctor_cmd.add_argument("--environment", default=None, help="Environment section name (else FI_ENVIRONMENT)")
    doctor_cmd.add_argument("--environments", default=None, help="Path or package:file.toml (else FI_ENVIRONMENTS or bundled default)")
    doctor_cmd.add_argument("--env-file", default=None, help="Optional .env file for non-secret selectors (defaults to ./.env if present)")
    doctor_cmd.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    return parser


def _run_auth_login(args: _AuthLoginArgs) -> int:
    try:
        from fi_core.auth import _desktop  # noqa: PLC0415 -- optional [desktop] extra
    except ImportError:
        sys.stderr.write("ficore auth login requires the [desktop] extra: install fi-core[desktop] in your dev environment.\n")
        return int(ExitCode.ERROR)
    try:
        marker = _desktop.login(client_id=args.client_id, tenant_id=args.tenant_id, device_code=args.device_code)
    except (ValueError, RuntimeError, OSError) as error:
        sys.stderr.write(f"Desktop auth login failed: {error}\n")
        return int(ExitCode.ERROR)
    sys.stdout.write(f"Desktop auth enabled ({marker}). Secrets are fetched lazily in memory per session.\n")
    return int(ExitCode.OK)


def _run_auth_logout() -> int:
    removed = remove_opt_in_marker()
    sys.stdout.write("Desktop auth disabled.\n" if removed else "Desktop auth was not enabled on this machine.\n")
    return int(ExitCode.OK)


def _run_auth_status() -> int:
    installed = desktop_package_installed()
    marker = desktop_marker_path()
    active = desktop_opt_in_active()
    saved = read_opt_in_marker()
    sys.stdout.write(f"fi-core[desktop] installed: {installed}\n")
    sys.stdout.write(f"opt-in marker ({marker}): {'present' if saved is not None else 'absent'}\n")
    sys.stdout.write(f"desktop Key Vault lookup active: {active}\n")
    return int(ExitCode.OK)


def _run_auth_check_no_desktop() -> int:
    try:
        assert_no_desktop()
    except RuntimeError as error:
        sys.stderr.write(f"{error}\n")
        return int(ExitCode.ERROR)
    sys.stdout.write("OK: fi-core[desktop] is not installed.\n")
    return int(ExitCode.OK)


def _doctor_error(message: str, *, code: ExitCode, as_json: bool) -> int:
    if as_json:
        sys.stdout.write(json.dumps({"ok": False, "error": message}, indent=2) + "\n")
    else:
        sys.stderr.write(f"{message}\n")
    return int(code)


def _var_origin(var: str, *, process_env: Mapping[str, str], env_map: Mapping[str, str], effective: Mapping[str, str]) -> str:
    if var in process_env:
        return "env"
    if var in env_map:
        return ".env"
    if var in effective:
        return "keyvault"
    return "MISSING"


def _run_doctor(args: _DoctorArgs) -> int:
    process_env = dict(os.environ)
    cwd = Path.cwd()
    try:
        env_map, env_base = load_env_file(args.env_file, base_dir=cwd, environ=process_env, required=args.env_file is not None)
    except (FileNotFoundError, OSError) as error:
        return _doctor_error(str(error), code=ExitCode.ERROR, as_json=args.as_json)

    from_env_file = args.environments is None and FI_ENVIRONMENTS_ENV not in process_env and FI_ENVIRONMENTS_ENV in env_map
    relative_to = env_base if from_env_file else cwd
    location, env_name = resolve_environment_selector(args.environments, args.environment, environ=env_map)
    if location is None:
        location = discover_default_location()
    if location is None or env_name is None:
        return _doctor_error("No environment selected: pass --environments and --environment, or set FI_ENVIRONMENTS and FI_ENVIRONMENT.", code=ExitCode.USAGE, as_json=args.as_json)

    try:
        env = read(location, env_name, relative_to=relative_to, environ=env_map)
        found = variables(env, source_writes=True, alerting=True)
        wo_vars = list(found.write_only)
        ro_vars = sorted({*found.plain, *found.secrets} - set(wo_vars))
        effective = resolve_environ(env.keyvault.url, secret_map=env.keyvault.secrets, base=env_map) if env.keyvault is not None else env_map
        ro_origins = {var: _var_origin(var, process_env=process_env, env_map=env_map, effective=effective) for var in ro_vars}
        wo_origins = {var: _var_origin(var, process_env=process_env, env_map=env_map, effective=effective) for var in wo_vars}
        tls_context()
        problems = preflight(env, sources=sorted(env.sources), destinations=sorted(env.destinations), environ=effective)
    except (FileNotFoundError, LookupError, TypeError, ValueError, RuntimeError, OSError, ImportError) as error:
        return _doctor_error(str(error), code=ExitCode.ERROR, as_json=args.as_json)

    if args.as_json:
        payload: dict[str, object] = {
            "ok": not problems,
            "environment": env.name,
            "file": env.file,
            "base_dir": str(env.base),
            "keyvault": {"url": env.keyvault.url, "desktop_opt_in_active": desktop_opt_in_active()} if env.keyvault is not None else None,
            "sources": sorted(env.sources),
            "destinations": sorted(env.destinations),
            "variables": ro_origins,
            "write_only_variables": wo_origins,
            "tls_trust_store": "ok",
            "preflight_issues": problems,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return int(ExitCode.OK if not problems else ExitCode.ERROR)

    sys.stdout.write(f"Environment: {env.name}\nFile: {env.file}\nBase dir: {env.base}\n")
    if env.keyvault is not None:
        sys.stdout.write(f"Key Vault: {env.keyvault.url} (desktop opt-in active: {desktop_opt_in_active()})\n")
    if ro_origins:
        sys.stdout.write("Read-only source variables:\n")
        for var, origin in ro_origins.items():
            sys.stdout.write(f"  {var}: {origin}\n")
    if wo_origins:
        sys.stdout.write("Write/destination-only variables:\n")
        for var, origin in wo_origins.items():
            sys.stdout.write(f"  {var}: {origin}\n")
    sys.stdout.write("TLS trust store: OK (OS store via truststore)\n")
    if problems:
        sys.stderr.write("Preflight issues:\n" + "\n".join(f"  - {item}" for item in problems) + "\n")
        return int(ExitCode.ERROR)
    sys.stdout.write("Preflight: OK\n")
    return int(ExitCode.OK)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    command = str(ns.command)
    if command == "auth":
        sub = str(ns.auth_command)
        if sub == "login":
            return _run_auth_login(_AuthLoginArgs(client_id=ns.client_id, tenant_id=ns.tenant_id, device_code=bool(ns.device_code)))
        if sub == "logout":
            return _run_auth_logout()
        if sub == "check-no-desktop":
            return _run_auth_check_no_desktop()
        return _run_auth_status()
    return _run_doctor(_DoctorArgs(environment=ns.environment, environments=ns.environments, env_file=ns.env_file, as_json=bool(ns.as_json)))
