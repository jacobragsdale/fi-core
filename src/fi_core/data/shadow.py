"""Shadow reconciliation: once a dataset's `primary` provider has loaded, the loader fetches its `shadow` provider on
the same loader, returns the primary's rows, and compares the shadow's with them by key (`fi_core.diff`). Pure: the
loader runs it, and a shadow's failure never fails the primary load; it is recorded in `ShadowReport.error` and a run's
`DatasetRead.shadow_error`. In a notebook, `Loader.compare` returns the `ShadowReport` itself."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

import pandas as pd

from fi_core.diff import Tolerance, diff_frames


@dataclass(frozen=True)
class ShadowRoute:
    primary: str
    """The provider whose rows the load returns."""
    shadow: str
    """The candidate fetched beside it and compared."""
    tolerance: float | tuple[tuple[str, float], ...] = 0.0
    """For floats and decimals: one number for every column, or per column (a mapping is accepted and kept as pairs,
    so a route pickles); an unlisted column must be equal."""

    def __init__(self, primary: str, shadow: str, tolerance: Tolerance | tuple[tuple[str, float], ...] = 0.0) -> None:
        if not primary or not shadow or primary == shadow:
            msg = f"ShadowRoute needs two different provider names, not {primary!r} and {shadow!r}"
            raise ValueError(msg)
        pairs = tuple(sorted(tolerance.items() if isinstance(tolerance, Mapping) else tolerance)) if not isinstance(tolerance, int | float) else None
        values = [value for _, value in pairs] if pairs is not None else [tolerance]
        if not all(isinstance(value, int | float) and math.isfinite(value) and value >= 0 for value in values):
            msg = f"ShadowRoute tolerance is finite and >= 0, got {tolerance}"
            raise ValueError(msg)
        object.__setattr__(self, "primary", primary)
        object.__setattr__(self, "shadow", shadow)
        object.__setattr__(self, "tolerance", pairs if pairs is not None else float(tolerance))  # ty: ignore[invalid-argument-type] -- a number, as checked above

    @property
    def tolerances(self) -> Tolerance:
        return dict(self.tolerance) if isinstance(self.tolerance, tuple) else self.tolerance


@dataclass(frozen=True)
class ShadowReport:
    dataset: str
    primary: str
    shadow: str
    as_of_date: date | None
    primary_rows: int
    shadow_rows: int
    """0 where `error` is set."""
    matched_rows: int
    only_in_primary: int
    only_in_shadow: int
    value_diffs: int
    """Differing values, across rows on both sides."""
    diffs: pd.DataFrame = field(repr=False)
    """`fi_core.diff.DIFF_COLUMNS`: `before` is the primary's, `after` the shadow's."""
    error: str | None = None
    """Why the shadow failed to load; None when both did."""

    @property
    def ok(self) -> bool:
        return self.error is None and len(self.diffs) == 0

    def summary(self, *, sample: int = 5) -> str:
        """Human-readable summary of the shadow comparison, with up to `sample` differing entries."""
        if self.error is not None:
            return f"{self.dataset} ({self.primary} vs {self.shadow}): shadow failed: {self.error}"
        head = (
            f"{self.dataset} ({self.primary} vs {self.shadow}): "
            f"{self.primary_rows} primary, {self.shadow_rows} shadow: "
            f"{self.matched_rows} matched, {self.only_in_primary} only in {self.primary}, "
            f"{self.only_in_shadow} only in {self.shadow}, {self.value_diffs} value diffs"
        )
        lines: list[str] = []
        for row in self.diffs.head(sample).to_dict("records"):
            kind, key = row["kind"], row["key"]
            if kind == "changed":
                lines.append(f"  changed {key} {row['column']}: {row['before']} -> {row['after']}")
            else:
                lines.append(f"  {kind} {key}")
        more = [f"  and {len(self.diffs) - sample} more differences"] if len(self.diffs) > sample else []
        return "\n".join([head, *lines, *more])


def reconcile(primary: pd.DataFrame, shadow: pd.DataFrame, *, dataset: str, route: ShadowRoute, key: tuple[str, ...], as_of_date: date | None = None) -> ShadowReport:
    found = diff_frames(primary, shadow, key=key, tolerance=route.tolerances)
    return ShadowReport(
        dataset=dataset,
        primary=route.primary,
        shadow=route.shadow,
        as_of_date=as_of_date,
        primary_rows=len(primary),
        shadow_rows=len(shadow),
        matched_rows=found.matched,
        only_in_primary=found.removed,
        only_in_shadow=found.added,
        value_diffs=sum(found.columns.values()),
        diffs=found.diffs,
    )


def failed(primary: pd.DataFrame, *, dataset: str, route: ShadowRoute, error: BaseException, as_of_date: date | None = None) -> ShadowReport:
    """The report of a shadow that did not load: the primary's rows, and why."""
    report = reconcile(primary.iloc[0:0], primary.iloc[0:0], dataset=dataset, route=route, key=(), as_of_date=as_of_date)
    return replace(report, primary_rows=len(primary), only_in_primary=len(primary), error=f"{type(error).__name__}: {error}")
