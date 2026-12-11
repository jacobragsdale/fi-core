"""Checks a framework's contract tests share. Needs the `[testing]` extra (grimp).

grimp folds an external package to its top-level name, so `check_imports` can forbid `httpx` or `oracledb`, and
`pyarrow` as a whole, never `pyarrow.fs` alone: that boundary is ruff's (`banned-api`)."""

import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from fi_core.errors import ContractError

_BLOCKED_AUDIT_EVENTS: frozenset[str] = frozenset({"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"})
_AUDIT_ACTIVE: ContextVar[bool] = ContextVar("fi_core_audit_no_io", default=False)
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
    (`urllib.request`, `http.client`, `socket`, `subprocess`, `os.system`, `importlib`)."""
    global _HOOK_INSTALLED  # noqa: PLW0603 -- CPython audit hooks cannot be uninstalled; register once per process
    if not _HOOK_INSTALLED:
        sys.addaudithook(_no_io_hook)
        _HOOK_INSTALLED = True
    token = _AUDIT_ACTIVE.set(True)
    try:
        yield
    finally:
        _AUDIT_ACTIVE.reset(token)


def check_imports(module: str, forbidden: Sequence[str]) -> None:
    """Raise `ContractError` if `module` can reach any of `forbidden` through its imports, directly or not, naming
    each chain. A forbidden module or package that nothing imports, or that is not installed, is not reached."""
    __tracebackhide__ = True
    try:
        import grimp  # noqa: PLC0415 -- the [testing] extra, needed only by a contract test
    except ImportError as error:
        msg = "check_imports needs the testing extra: install fi-core[testing]"
        raise ImportError(msg) from error
    packages = dict.fromkeys(name.partition(".")[0] for name in (module, "fi_core"))
    graph = grimp.build_graph(*packages, include_external_packages=True, exclude_type_checking_imports=True)
    chains = sorted(chain for target in forbidden if target in graph.modules and target != module for chain in graph.find_shortest_chains(importer=module, imported=target, as_packages=True))
    if chains:
        msg = f"{module} can reach modules it must not import:\n" + "\n".join(" -> ".join(chain) for chain in chains)
        raise ContractError(msg)
