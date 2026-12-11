"""Checks a framework's contract tests share. Needs the `[testing]` extra (grimp).

grimp folds external packages to their top-level name unless added to `build_graph`; `check_imports` automatically
includes the top-level package of installed dotted targets in `forbidden`, and raises `ValueError` when a dotted target
cannot be graphed (such as a non-package stdlib module or a C extension like `pyarrow._fs`) rather than silently
passing."""

import importlib.util
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from fi_core.errors import ContractError

__all__ = ["audit_no_io", "check_imports"]

_BLOCKED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind", "socket.sendmsg", "subprocess.Popen", "os.system", "os.posix_spawn", "os.fork", "os.exec"}
)
_AUDIT_ACTIVE: ContextVar[bool] = ContextVar("fi_core_audit_no_io", default=False)
_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False


def _no_io_hook(event: str, args: tuple[object, ...]) -> None:
    if event in _BLOCKED_AUDIT_EVENTS and _AUDIT_ACTIVE.get():
        detail = f" ({args[0]!r})" if args else ""
        msg = f"pure code attempted blocked I/O event {event}{detail}: model and transform code must not open sockets or spawn processes"
        raise ContractError(msg)


@contextmanager
def audit_no_io() -> Generator[None]:
    """Block network sockets and subprocess creation via `sys.addaudithook` for the duration of the block.

    Guards pure model/transform execution in workers and fixture contract tests against stdlib I/O bypasses
    (`urllib.request`, `http.client`, `socket`, `subprocess`, `os.system`, `os.posix_spawn`, `os.fork`, `os.exec`)."""
    global _HOOK_INSTALLED  # noqa: PLW0603 -- CPython audit hooks cannot be uninstalled; register once per process
    with _HOOK_LOCK:
        if not _HOOK_INSTALLED:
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
