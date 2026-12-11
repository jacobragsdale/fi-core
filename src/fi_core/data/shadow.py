"""Shadow reconciliation: once a dataset's `primary` provider has loaded, the loader fetches its `shadow` provider on
the same loader, returns the primary's rows, and compares the shadow's with them by key (`fi_core.diff`). Pure: the
loader runs it, and a shadow's failure never fails the primary load; it is recorded in `ShadowReport.error` and a run's
`DatasetRead.shadow_error`. In a notebook, `Loader.compare` returns the `ShadowReport` itself."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from fi_core.diff import Tolerance, diff_frames, empty_diffs, format_line

__all__ = ["ShadowReport", "ShadowRoute", "failed", "reconcile"]


def _normalize_tolerance(raw: Tolerance | tuple[tuple[str, float], ...], *, label: str) -> float | tuple[tuple[str, float], ...]:
    if isinstance(raw, int | float):
        if isinstance(raw, bool) or not math.isfinite(raw) or raw < 0:
            msg = f"ShadowRoute {label} is finite and >= 0, got {raw!r}"
            raise ValueError(msg)
        return float(raw)
    items = list(raw.items()) if isinstance(raw, Mapping) else list(raw)
    seen: set[str] = set()
    normalized: list[tuple[str, float]] = []
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:  # noqa: PLR2004 -- (column, value) pair
            msg = f"ShadowRoute {label} pairs must be (column, number), got {entry!r}"
            raise ValueError(msg)
        column, value = entry
        if not isinstance(column, str) or not column:
            msg = f"ShadowRoute {label} column name must be a non-empty string, got {column!r}"
            raise ValueError(msg)
        if column in seen:
            msg = f"ShadowRoute {label} repeats column {column!r}"
            raise ValueError(msg)
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
            msg = f"ShadowRoute {label} is finite and >= 0, got {raw!r}"
            raise ValueError(msg)
        seen.add(column)
        normalized.append((column, float(value)))
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class ShadowRoute:
    primary: str
    """The provider whose rows the load returns."""
    shadow: str
    """The candidate fetched beside it and compared."""
    atol: float | tuple[tuple[str, float], ...] = 0.0
    """Absolute tolerance for floats and decimals: one number for every column, or per column (a mapping is accepted
    and kept as sorted pairs, so a route pickles); an unlisted column uses 0.0."""
    rtol: float | tuple[tuple[str, float], ...] = 0.0
    """Relative tolerance for floats and decimals: one number for every column, or per column."""

    def __init__(self, primary: str, shadow: str, atol: Tolerance | tuple[tuple[str, float], ...] = 0.0, rtol: Tolerance | tuple[tuple[str, float], ...] = 0.0) -> None:
        if not primary or not shadow or primary == shadow:
            msg = f"ShadowRoute needs two different provider names, not {primary!r} and {shadow!r}"
            raise ValueError(msg)
        norm_atol = _normalize_tolerance(atol, label="atol")
        norm_rtol = _normalize_tolerance(rtol, label="rtol")
        object.__setattr__(self, "primary", primary)
        object.__setattr__(self, "shadow", shadow)
        object.__setattr__(self, "atol", norm_atol)
        object.__setattr__(self, "rtol", norm_rtol)

    @property
    def atols(self) -> Tolerance:
        return dict(self.atol) if isinstance(self.atol, tuple) else self.atol

    @property
    def rtols(self) -> Tolerance:
        return dict(self.rtol) if isinstance(self.rtol, tuple) else self.rtol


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
        lines = [f"  {format_line(row)}" for row in self.diffs.head(sample).to_dict("records")]
        more = [f"  and {len(self.diffs) - sample} more differences"] if len(self.diffs) > sample else []
        return "\n".join([head, *lines, *more])


def reconcile(primary: pd.DataFrame, shadow: pd.DataFrame, *, dataset: str, route: ShadowRoute, key: tuple[str, ...], as_of_date: date | None = None) -> ShadowReport:
    found = diff_frames(primary, shadow, key=key, atol=route.atols, rtol=route.rtols)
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
    return ShadowReport(
        dataset=dataset,
        primary=route.primary,
        shadow=route.shadow,
        as_of_date=as_of_date,
        primary_rows=len(primary),
        shadow_rows=0,
        matched_rows=0,
        only_in_primary=len(primary),
        only_in_shadow=0,
        value_diffs=0,
        diffs=empty_diffs(),
        error=f"{type(error).__name__}: {error}",
    )
