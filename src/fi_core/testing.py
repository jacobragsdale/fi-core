"""Checks a framework's contract tests share. Needs the `[testing]` extra (grimp).

grimp folds an external package to its top-level name, so `check_imports` can forbid `httpx` or `oracledb`, and
`pyarrow` as a whole, never `pyarrow.fs` alone: that boundary is ruff's (`banned-api`)."""

from collections.abc import Sequence

from fi_core.errors import ContractError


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
