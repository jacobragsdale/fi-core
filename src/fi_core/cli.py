"""The `ficore` command-line tool: desktop auth opt-in (`ficore auth login|logout|status`) and environment diagnostics
(`ficore doctor`). Never named `fi` because `fi` is a bash reserved word."""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from fi_core.auth import desktop_marker_path, desktop_opt_in_active, desktop_package_installed, read_opt_in_marker, remove_opt_in_marker, resolve_environ
from fi_core.environments import discover_default_location, preflight, read, resolve_environment_selector, variables
from fi_core.http import tls_context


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ficore", description="fi-core desktop auth and environment diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)

    auth_cmd = sub.add_parser("auth", help="Manage opt-in interactive desktop Key Vault authentication")
    auth_sub = auth_cmd.add_subparsers(dest="auth_command", required=True)
    login_cmd = auth_sub.add_parser("login", help="Sign in interactively and enable desktop Key Vault lookup on this machine")
    login_cmd.add_argument("--client-id", default=None, help="Entra public client application ID")
    login_cmd.add_argument("--tenant-id", default=None, help="Entra tenant ID")
    login_cmd.add_argument("--device-code", action="store_true", help="Use explicit device-code flow (only when allowed by tenant policy)")
    auth_sub.add_parser("logout", help="Disable desktop Key Vault lookup on this machine")
    auth_sub.add_parser("status", help="Show whether desktop Key Vault opt-in is installed and active")

    doctor_cmd = sub.add_parser("doctor", help="Check an environment's config, variables, and TLS trust store without a model")
    doctor_cmd.add_argument("--environment", default=None, help="Environment section name (else FI_ENVIRONMENT)")
    doctor_cmd.add_argument("--environments", default=None, help="Path or package:file.toml (else FI_ENVIRONMENTS or bundled default)")
    doctor_cmd.add_argument("--env-file", default=None, help="Optional .env file for non-secret selectors")
    return parser


def _run_auth_login(args: _AuthLoginArgs) -> int:
    try:
        from fi_core.auth import _desktop  # noqa: PLC0415 -- optional [desktop] extra
    except ImportError:
        sys.stderr.write("ficore auth login requires the [desktop] extra: install fi-core[desktop] in your dev environment.\n")
        return 1
    marker = _desktop.login(client_id=args.client_id, tenant_id=args.tenant_id, device_code=args.device_code)
    sys.stdout.write(f"Desktop auth enabled ({marker}). Secrets are fetched lazily in memory per session.\n")
    return 0


def _run_auth_logout() -> int:
    removed = remove_opt_in_marker()
    sys.stdout.write("Desktop auth disabled.\n" if removed else "Desktop auth was not enabled on this machine.\n")
    return 0


def _run_auth_status() -> int:
    installed = desktop_package_installed()
    marker = desktop_marker_path()
    active = desktop_opt_in_active()
    saved = read_opt_in_marker()
    sys.stdout.write(f"fi-core[desktop] installed: {installed}\n")
    sys.stdout.write(f"opt-in marker ({marker}): {'present' if saved is not None else 'absent'}\n")
    sys.stdout.write(f"desktop Key Vault lookup active: {active}\n")
    return 0


def _run_doctor(args: _DoctorArgs) -> int:
    env_map = dict(os.environ)
    base_dir = Path.cwd()
    if args.env_file is not None:
        env_path = Path(args.env_file)
        if not env_path.is_absolute():
            env_path = base_dir / env_path
        if not env_path.is_file():
            sys.stderr.write(f"env-file not found: {env_path}\n")
            return 1
        loaded = {k: v for k, v in dotenv_values(env_path).items() if v is not None}
        env_map = {**loaded, **env_map}
        base_dir = env_path.parent

    location, env_name = resolve_environment_selector(args.environments, args.environment, environ=env_map)
    if location is None:
        location = discover_default_location()
    if location is None or env_name is None:
        sys.stderr.write("No environment selected: pass --environments and --environment, or set FI_ENVIRONMENTS and FI_ENVIRONMENT.\n")
        return 2

    env = read(location, env_name, relative_to=base_dir)
    sys.stdout.write(f"Environment: {env.name}\nFile: {env.file}\nBase dir: {env.base}\n")
    if env.keyvault is not None:
        sys.stdout.write(f"Key Vault: {env.keyvault.url} (desktop opt-in active: {desktop_opt_in_active()})\n")
    found = variables(env, source_writes=True)
    wo_vars = list(found.write_only)
    ro_vars = sorted({*found.plain, *found.secrets} - set(wo_vars))
    effective = resolve_environ(env.keyvault.url, secret_map=env.keyvault.secrets, base=env_map) if env.keyvault is not None else env_map
    if ro_vars:
        sys.stdout.write("Read-only source variables:\n")
        for var in ro_vars:
            where = "env" if var in env_map else ("keyvault" if var in effective else "MISSING")
            sys.stdout.write(f"  {var}: {where}\n")
    if wo_vars:
        sys.stdout.write("Write/destination-only variables:\n")
        for var in wo_vars:
            where = "env" if var in env_map else "not set (not needed for read-only)"
            sys.stdout.write(f"  {var}: {where}\n")
    tls_context()
    sys.stdout.write("TLS trust store: OK (OS store via truststore)\n")
    problems = preflight(env, sources=sorted(env.sources), environ=effective)
    if problems:
        sys.stderr.write("Preflight issues:\n" + "\n".join(f"  - {item}" for item in problems) + "\n")
        return 1
    sys.stdout.write("Preflight: OK\n")
    return 0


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
        return _run_auth_status()
    return _run_doctor(_DoctorArgs(environment=ns.environment, environments=ns.environments, env_file=ns.env_file))
