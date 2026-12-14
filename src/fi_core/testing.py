"""Checks a framework's contract tests share. Needs the `[testing]` extra (grimp).

grimp folds external packages to their top-level name unless added to `build_graph`; `check_imports` automatically
includes the top-level package of installed dotted targets in `forbidden`, and raises `ValueError` when a dotted target
cannot be graphed (such as a non-package stdlib module or a C extension like `pyarrow._fs`) rather than silently
passing."""

import importlib.machinery
import importlib.util
import os
import sys
import threading
import zoneinfo
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import PurePath
from typing import cast

from fi_core.errors import ContractError

__all__ = ["audit_no_io", "check_imports"]

_BLOCKED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind", "socket.sendmsg", "subprocess.Popen", "os.system", "os.posix_spawn", "os.fork", "os.exec"}
)
_AUDIT_ACTIVE: ContextVar[bool] = ContextVar("fi_core_audit_no_io", default=False)
_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITE_MODES = frozenset("wax+")
_CODE_SUFFIXES = (*importlib.machinery.SOURCE_SUFFIXES, *importlib.machinery.BYTECODE_SUFFIXES)
"""What an import reads: a lazy import inside the block loads code, which is not data I/O."""


@cache
def _runtime_dirs() -> tuple[str, ...]:
    """Where the interpreter, its packages and the zone database live, and the CPU quota a container gives (as pandas
    reads it to size a parser's workers): reading them is the runtime working, as a lazy import or a `ZoneInfo`, not
    data I/O."""
    found = [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *zoneinfo.TZPATH, "/usr/share/zoneinfo", "/sys/fs/cgroup"]
    if (spec := importlib.util.find_spec("tzdata")) is not None and spec.submodule_search_locations is not None:
        found.extend(spec.submodule_search_locations)
    return tuple(dict.fromkeys(os.path.realpath(folder) for folder in found if folder))


@cache
def _runtime_files() -> frozenset[str]:
    return frozenset({os.path.realpath(os.devnull), os.path.realpath("/etc/localtime"), "/etc/localtime", os.devnull})


def _writes(mode: object, flags: object) -> bool:
    return (isinstance(mode, str) and not _WRITE_MODES.isdisjoint(mode)) or (isinstance(flags, int) and bool(flags & _WRITE_FLAGS))


def _readable(path: str) -> bool:
    """Whether a read of `path` is the runtime's own: under a runtime folder, a runtime file, or code an import loads."""
    resolved = os.path.realpath(path)
    if path in _runtime_files() or resolved in _runtime_files() or resolved.endswith(_CODE_SUFFIXES):
        return True
    return any(resolved == folder or resolved.startswith(folder.rstrip(os.sep) + os.sep) for folder in _runtime_dirs())


def _check_open(args: tuple[object, ...]) -> None:
    target, mode, flags = (*args, None, None, None)[:3]
    if not isinstance(target, str | bytes | os.PathLike):
        if _writes(mode, flags):  # a file descriptor opened to write
            msg = f"pure code attempted blocked I/O event open ({target!r}, mode {mode!r}): model and transform code must not write files"
            raise ContractError(msg)
        return  # a file descriptor already open: reading it opens nothing
    path = os.fsdecode(os.fspath(cast("str | bytes | os.PathLike[str]", target)))
    if _writes(mode, flags):
        written = PurePath(path)
        if written.parent.name == "__pycache__" and ".pyc" in written.name:
            # a lazy import caching its bytecode: refused as `OSError`, which the import machinery skips, so the import goes on
            msg = f"{path}: no bytecode is cached inside audit_no_io"
            raise PermissionError(msg)
        msg = f"pure code attempted blocked I/O event open ({path!r}, mode {mode!r}): model and transform code must not write files"
        raise ContractError(msg)
    if not _readable(path):
        msg = f"pure code attempted blocked I/O event open ({path!r}): model and transform code must not read files; the loader reads its inputs"
        raise ContractError(msg)


def _no_io_hook(event: str, args: tuple[object, ...]) -> None:
    if event == "open":
        if _AUDIT_ACTIVE.get():
            _check_open(args)
        return
    if event in _BLOCKED_AUDIT_EVENTS and _AUDIT_ACTIVE.get():
        detail = f" ({args[0]!r})" if args else ""
        msg = f"pure code attempted blocked I/O event {event}{detail}: model and transform code must not open sockets or spawn processes"
        raise ContractError(msg)


@contextmanager
def audit_no_io() -> Generator[None]:
    """Block network sockets, subprocess creation and file access via `sys.addaudithook` for the duration of the block.

    Guards pure model/transform execution in workers and fixture contract tests against stdlib I/O bypasses
    (`urllib.request`, `http.client`, `socket`, `subprocess`, `os.system`, `os.posix_spawn`, `os.fork`, `os.exec`, and
    `open`, `pathlib`, `pandas.read_*`). Every open to write, append or create is refused, and a read is refused unless
    it is the runtime's own: under `sys.prefix` (and its base and exec prefixes), the zone database (`tzdata`,
    `zoneinfo.TZPATH`, `/usr/share/zoneinfo`, `/etc/localtime`), a container's CPU quota (`/sys/fs/cgroup`), `os.devnull`, Python code a lazy import loads, or a file
    descriptor already open. A blocked call raises `ContractError`. Native readers that bypass Python's `open`, such as
    `pyarrow.fs`, are not seen by an audit hook."""
    global _HOOK_INSTALLED  # noqa: PLW0603 -- CPython audit hooks cannot be uninstalled; register once per process
    with _HOOK_LOCK:
        if not _HOOK_INSTALLED:
            _runtime_dirs()  # resolved before the hook runs, so the first open inside the block does not resolve them
            _runtime_files()
            sys.addaudithook(_no_io_hook)
            _HOOK_INSTALLED = True
    token = _AUDIT_ACTIVE.set(True)
    try:
        yield
    finally:
        _AUDIT_ACTIVE.reset(token)


def _resolve_dotted_targets(forbidden: Sequence[str], packages: dict[str, None]) -> list[str]:
    dotted_installed: list[str] = []
    for target in forbidden:
        if "." not in target:
            continue
        top = target.partition(".")[0]
        try:
            top_spec = importlib.util.find_spec(top)
        except (ModuleNotFoundError, ValueError) as error:
            msg = f"invalid forbidden target {target!r}: {error}"
            raise ValueError(msg) from error
        if top_spec is None:
            continue
        if top_spec.submodule_search_locations is None:
            msg = f"cannot check dotted forbidden target {target!r}: {top!r} is not a Python package and cannot be graphed by grimp; forbid {top!r} instead"
            raise ValueError(msg)
        packages[top] = None
        try:
            target_spec = importlib.util.find_spec(target)
        except ModuleNotFoundError, ValueError:
            target_spec = None
        if target_spec is not None:
            dotted_installed.append(target)
    return dotted_installed


def check_imports(module: str, forbidden: Sequence[str]) -> None:
    """Raise `ContractError` if `module` can reach any of `forbidden` through its imports, directly or not, naming
    each chain. A forbidden module or package that nothing imports, or that is not installed, is not reached. Raises
    `ValueError` if an installed dotted target in `forbidden` cannot be graphed by grimp."""
    __tracebackhide__ = True
    try:
        import grimp  # noqa: PLC0415 -- the [testing] extra, needed only by a contract test
    except ImportError as error:
        msg = "check_imports needs the testing extra: install fi-core[testing]"
        raise ImportError(msg) from error
    packages: dict[str, None] = {name.partition(".")[0]: None for name in (module, "fi_core")}
    dotted_installed = _resolve_dotted_targets(forbidden, packages)
    try:
        graph = grimp.build_graph(*packages, include_external_packages=True, exclude_type_checking_imports=True)
    except Exception as error:
        msg = f"could not build import graph for {sorted(packages)}: {error}"
        raise ValueError(msg) from error
    for target in dotted_installed:
        if target not in graph.modules:
            msg = (
                f"cannot check dotted forbidden target {target!r}: grimp did not index it (e.g. a C extension or non-Python module); "
                f"forbid {target.partition('.')[0]!r} or enforce with ruff banned-api instead"
            )
            raise ValueError(msg)
    chains = sorted(chain for target in forbidden if target in graph.modules and target != module for chain in graph.find_shortest_chains(importer=module, imported=target, as_packages=True))
    if chains:
        msg = f"{module} can reach modules it must not import:\n" + "\n".join(" -> ".join(chain) for chain in chains)
        raise ContractError(msg)
