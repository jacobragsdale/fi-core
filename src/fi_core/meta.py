"""The operational contract a model or job exports: who owns it, how urgent it is, when it runs, how to recover it, and
the assets it consumes and produces. Pure: no I/O.

Shorthands keep a declaration from a file or a mapping short:

    Meta.model_validate({"owner": {"team": "Contoso Quant", "primary": "dana", "email": "quant@contoso.com"}, "runbook": "Rebalances stop", "sla": "07:30"})

In code, give the objects: `Meta(owner=..., runbook=Runbook(impact="Rebalances stop"), sla=Sla(deadline=time(7, 30)))`.

An asset is a logical name and a `fi://` URI. A framework derives the assets a job produces from its outputs and passes
them to `produced_assets`: this module knows no outputs."""

import re
from collections.abc import Iterable, Sequence
from datetime import time
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

type Tier = Literal["critical", "standard", "best_effort"]
type ComputeProfile = str
"""A compute profile's name, such as `small` or `optimizer`."""
type Partitioning = str
"""How runs are partitioned, such as `daily` or `none`."""
type RunKind = Literal["scheduled", "on_demand", "what_if", "scenario", "sandbox"]
"""What started a run: the value of its `run_kind` label."""

RUN_KIND_LABEL = "run_kind"
"""A `RunKind`; scheduled runs set `scheduled`."""
SCHEDULE_LABEL = "schedule"
"""The job that ran it: `<name>`, or `<name>_<schedule>` for one with `Meta.schedules`."""
TRIGGERED_BY_LABEL = "triggered_by"
"""Who or what asked for the run, such as a user or a pipeline."""
ORCHESTRATOR_RUN_ID_LABEL = "orchestrator_run_id"
"""The orchestrator's id of the run, such as Airflow's DAG run id."""
REQUEST_ID_LABEL = "request_id"
"""The id of the request that asked for an on-demand run."""
STANDARD_LABELS: frozenset[str] = frozenset({RUN_KIND_LABEL, SCHEDULE_LABEL, TRIGGERED_BY_LABEL, ORCHESTRATOR_RUN_ID_LABEL, REQUEST_ID_LABEL})
"""Every standard run label key; a run may set others too."""

__all__ = [
    "ASSET_NAME",
    "ORCHESTRATOR_RUN_ID_LABEL",
    "REQUEST_ID_LABEL",
    "RUN_KIND_LABEL",
    "SCHEDULE_LABEL",
    "SCHEDULE_NAME",
    "STANDARD_LABELS",
    "TRIGGERED_BY_LABEL",
    "Asset",
    "ComputeProfile",
    "Meta",
    "Owner",
    "Partitioning",
    "RunKind",
    "Runbook",
    "Schedule",
    "Sla",
    "Tier",
    "asset_name",
    "check_cron",
    "produced_assets",
]

_CRON_FIELDS: tuple[tuple[str, int, int, frozenset[str]], ...] = (
    ("minute", 0, 59, frozenset()),
    ("hour", 0, 23, frozenset()),
    ("day of month", 1, 31, frozenset()),
    ("month", 1, 12, frozenset({"JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"})),
    ("day of week", 0, 7, frozenset({"SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"})),
)
ASSET_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_NOT_IN_NAME = re.compile(r"[^a-z0-9_.-]+")
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")
_REPEATED_SEP = re.compile(r"[_-]{2,}")


def _valid_cron_atom(atom: str, low: int, high: int, names: frozenset[str]) -> bool:
    return atom.upper() in names or (atom.isascii() and atom.isdigit() and low <= int(atom) <= high)


def _valid_cron_item(item: str, low: int, high: int, names: frozenset[str]) -> bool:
    if not item:
        return False
    halves = item.split("/")
    if len(halves) > 2:  # noqa: PLR2004 -- at most one step separator
        return False
    base = halves[0]
    if len(halves) == 2:  # noqa: PLR2004 -- base/step
        step = halves[1]
        if not (step.isascii() and step.isdigit() and 1 <= int(step) <= high):
            return False
    if base == "*":
        return True
    if "-" in base:
        bounds = base.split("-")
        return len(bounds) == 2 and all(_valid_cron_atom(bound, low, high, names) for bound in bounds)  # noqa: PLR2004 -- start-end
    return _valid_cron_atom(base, low, high, names)


def check_cron(expression: str) -> str:
    """`expression`, if it is a standard 5-field cron (minute hour day-of-month month day-of-week), else `ValueError`.

    Each field is `*`, numbers in range, or `JAN`-`DEC` / `SUN`-`SAT` names, combined with `,` lists, `-` ranges, and
    `/` steps. Six fields, control characters, and `@daily`-style shorthands are refused, so every scheduler reads it
    the same way."""
    if any(ord(char) < 32 or ord(char) == 127 for char in expression):  # noqa: PLR2004 -- ASCII control characters
        msg = f"cron {expression!r} must not contain control characters"
        raise ValueError(msg)
    if expression != expression.strip():
        msg = f"cron {expression!r} must not have leading or trailing whitespace"
        raise ValueError(msg)
    fields = expression.split()
    if len(fields) != len(_CRON_FIELDS):
        msg = f"cron {expression!r} must have 5 fields (minute hour day-of-month month day-of-week), got {len(fields)}"
        raise ValueError(msg)
    for text, (label, low, high, names) in zip(fields, _CRON_FIELDS, strict=True):
        for item in text.split(","):
            if not _valid_cron_item(item, low, high, names):
                msg = f"cron {expression!r}: {label} field {text!r} has invalid part {item!r}; use *, {low}-{high}{', names' if names else ''}, and , - /"
                raise ValueError(msg)
    return expression


def _check_zone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as error:
        msg = f"{value!r} is not an IANA time zone"
        raise ValueError(msg) from error
    return value


def asset_name(raw: str) -> str:
    """`raw` as an asset name: lower case, each run of other characters as `_`, from its first letter on."""
    collapsed = _NOT_IN_NAME.sub("_", raw.strip().lower())
    start = next((index for index, char in enumerate(collapsed) if "a" <= char <= "z"), None)
    if start is None:
        msg = f"cannot derive an asset name from {raw!r}"
        raise ValueError(msg)
    return collapsed[start:][:128]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True, revalidate_instances="always", allow_inf_nan=False, use_attribute_docstrings=True)


def _one_or_many(value: object) -> object:
    return (value,) if isinstance(value, str) else value


class Owner(_Model):
    team: str
    primary: str
    """The primary on-call owner: a handle, a name or an address."""
    backup: str | None = None
    slack: str | None = None
    email: Annotated[tuple[str, ...], BeforeValidator(_one_or_many)] = ()
    """One address or several; a single string is one."""

    if TYPE_CHECKING:

        def __init__(self, *, team: str, primary: str, backup: str | None = None, slack: str | None = None, email: str | Sequence[str] = ()) -> None: ...

    @model_validator(mode="after")
    def _valid(self) -> Owner:
        if not self.team.strip() or not self.primary.strip():
            msg = "an Owner needs a team and a primary"
            raise ValueError(msg)
        if any(not item.strip() for item in self.email):
            msg = "an Owner's email addresses must not be blank"
            raise ValueError(msg)
        if not (self.slack or "").strip() and not self.email:
            msg = "an Owner needs an alert target: slack or email"
            raise ValueError(msg)
        return self


class Sla(_Model):
    deadline: time
    """Wall-clock deadline in `timezone`."""
    timezone: str = "America/New_York"
    warn_before_minutes: Annotated[int, Field(ge=0)] = 15

    @field_validator("deadline")
    @classmethod
    def _naive_deadline(cls, value: time) -> time:
        if value.tzinfo is not None:
            msg = "an Sla deadline must be a wall-clock time without a tzinfo; set timezone instead"
            raise ValueError(msg)
        return value

    @field_validator("timezone")
    @classmethod
    def _zone(cls, value: str) -> str:
        return _check_zone(value)


class Runbook(_Model):
    impact: str
    """What the business loses when the run is late or fails."""
    upstream: str = ""
    steps: tuple[str, ...] = ()
    """Ordered recovery steps; a `critical` tier needs at least one."""
    url: str | None = None

    @field_validator("impact")
    @classmethod
    def _impact(cls, value: str) -> str:
        if not value.strip():
            msg = "a Runbook needs an impact"
            raise ValueError(msg)
        return value

    @field_validator("steps")
    @classmethod
    def _steps(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not step.strip() for step in value):
            msg = "a Runbook's steps must not be blank"
            raise ValueError(msg)
        return value


def _require_non_empty(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        msg = f"{label} must not be empty"
        raise ValueError(msg)
    return cleaned


def _clean_segment(segment: str) -> str:
    if "{" not in segment and "}" not in segment:
        return segment
    stem, dot, ext = segment.rpartition(".")
    if dot and "{" not in ext and "}" not in ext:
        cleaned = _REPEATED_SEP.sub("_", _PLACEHOLDER.sub("", stem).replace("{", "").replace("}", "")).strip("._- ")
        return f"{cleaned}.{ext}" if cleaned else ""
    return _REPEATED_SEP.sub("_", _PLACEHOLDER.sub("", segment).replace("{", "").replace("}", "")).strip("._- ")


def _clean_asset_path(path: str, *, fallback_name: str | None) -> str:
    base = _require_non_empty(path, "path").split("?", 1)[0].split("#", 1)[0]
    segments = [cleaned for raw in base.replace("\\", "/").split("/") if raw and (cleaned := _clean_segment(raw))]
    if segments:
        return "/".join(segments)
    if fallback_name is not None:
        return _require_non_empty(fallback_name, "fallback_name")
    msg = f"cannot derive a static asset path from {path!r} without fallback_name"
    raise ValueError(msg)


class Asset(_Model):
    """A logical data asset: consumers name `name`; `uri` says where it is now."""

    name: str
    uri: str

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not ASSET_NAME.match(value):
            msg = f"asset name {value!r} must match {ASSET_NAME.pattern}"
            raise ValueError(msg)
        return value

    @field_validator("uri")
    @classmethod
    def _uri(cls, value: str) -> str:
        parsed = urlparse(value)
        has_location = bool(parsed.netloc) or bool(parsed.path.strip("/"))
        if "{" in value or "}" in value or any(char.isspace() for char in value) or not parsed.scheme or not has_location:
            msg = f"asset URI {value!r} must be a URI with a scheme and a location, without spaces or placeholders"
            raise ValueError(msg)
        return value

    @classmethod
    def declared(cls, item: str) -> Asset:
        """A declared asset: a URI, named by its last path segment, or a bare name, at `fi://datasets/<name>`."""
        if "://" in item:
            parsed = urlparse(item)
            segments = [segment for segment in parsed.path.split("/") if segment]
            return cls(name=asset_name(segments[-1] if segments else parsed.netloc), uri=item)
        return cls(name=item, uri=f"fi://datasets/{item}")

    @classmethod
    def table(cls, database: str, table: str) -> Asset:
        db, tbl = _require_non_empty(database, "database"), _require_non_empty(table, "table")
        return cls(name=asset_name(f"{db}.{tbl}"), uri=f"fi://table/{db}/{tbl}")

    @classmethod
    def output(cls, model: str, output: str) -> Asset:
        """A trellis model's output, `<model>_<output>`."""
        mod, out = _require_non_empty(model, "model"), _require_non_empty(output, "output")
        return cls(name=asset_name(f"{mod}_{out}"), uri=f"fi://trellis/{mod}/{out}")

    @classmethod
    def file(cls, destination: str, path: str, *, fallback_name: str | None = None) -> Asset:
        """A file output under `destination`, stripping `{...}` placeholder segments/extensions from `path`."""
        dest = _require_non_empty(destination, "destination")
        clean = _clean_asset_path(path, fallback_name=fallback_name)
        return cls(name=asset_name(f"{dest}.{clean}"), uri=f"fi://file/{dest}/{clean}")

    @classmethod
    def http(cls, destination: str, path: str, *, fallback_name: str | None = None) -> Asset:
        """An HTTP output under `destination`, stripping `{...}` placeholder segments from `path`."""
        dest = _require_non_empty(destination, "destination")
        clean = _clean_asset_path(path, fallback_name=fallback_name)
        return cls(name=asset_name(f"{dest}.{clean}"), uri=f"fi://http/{dest}/{clean}")


def _sla(value: object) -> object:
    return Sla(deadline=time.fromisoformat(value)) if isinstance(value, str) else value


def _runbook(value: object) -> object:
    return Runbook(impact=value) if isinstance(value, str) else value


def _cron(value: str | None) -> str | None:
    return None if value is None else check_cron(value)


SCHEDULE_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
"""A `Schedule`'s name: a slug, which names its job, `<name>_<schedule>`."""


class Schedule(_Model):
    """One scheduled or asset-triggered run among several: it sets `cron` or `consumes`, never both. The overrides, left
    unset, take `Meta`'s."""

    name: str
    cron: str | None = None
    """A 5-field cron expression."""
    timezone: str | None = None
    """IANA time zone for `cron`; None takes `Meta.schedule_timezone`."""
    consumes: tuple[str, ...] = ()
    """Logical asset names or asset URIs whose update triggers the run."""
    params: str = "params/default.json"
    portfolios: tuple[str, ...] = ()
    description: str = ""
    sla: Annotated[Sla | None, BeforeValidator(_sla)] = None
    timeout_minutes: Annotated[int, Field(gt=0)] | None = None
    compute_profile: ComputeProfile | None = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            name: str,
            cron: str | None = None,
            timezone: str | None = None,
            consumes: Sequence[str] = (),
            params: str = "params/default.json",
            portfolios: Sequence[str] = (),
            description: str = "",
            sla: Sla | str | None = None,
            timeout_minutes: int | None = None,
            compute_profile: ComputeProfile | None = None,
        ) -> None: ...

    @field_validator("cron")
    @classmethod
    def _five_fields(cls, value: str | None) -> str | None:
        return _cron(value)

    @field_validator("timezone")
    @classmethod
    def _zone(cls, value: str | None) -> str | None:
        return None if value is None else _check_zone(value)

    @model_validator(mode="after")
    def _valid(self) -> Schedule:
        if not SCHEDULE_NAME.match(self.name):
            msg = f"schedule name {self.name!r} must match {SCHEDULE_NAME.pattern}"
            raise ValueError(msg)
        if (self.cron is None) == (not self.consumes):
            msg = f"schedule {self.name!r} sets {'both' if self.cron is not None else 'neither'} cron and consumes; set one"
            raise ValueError(msg)
        if not self.params.strip():
            msg = f"schedule {self.name!r} has an empty params path"
            raise ValueError(msg)
        for item in self.consumes:
            Asset.declared(item)
        return self


class Meta(_Model):
    owner: Owner
    tier: Tier = "standard"
    runbook: Annotated[Runbook, BeforeValidator(_runbook)]
    """A `Runbook`, or its impact alone as a string."""
    sla: Annotated[Sla | None, BeforeValidator(_sla)] = None
    """An `Sla`, or its deadline alone, as `"07:30"`, in New York."""
    consumes: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    """Assets beyond those a framework derives from the outputs."""
    schedule: str | None = None
    """A 5-field cron expression, for a run on one schedule; several go in `schedules`."""
    schedule_timezone: str = "America/New_York"
    """IANA time zone for `schedule` and any `schedules` entry without its own `timezone`."""
    schedules: tuple[Schedule, ...] = ()
    retry_safe: bool | None = None
    """None: the framework derives it from the outputs; set, it wins."""
    compute_profile: ComputeProfile | None = None
    """None: the framework's default."""
    timeout_minutes: Annotated[int, Field(gt=0)] | None = None
    partitioning: Partitioning | None = None
    """None: the framework infers it."""
    blast_radius: tuple[str, ...] = ()

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            owner: Owner,
            runbook: Runbook | str,
            tier: Tier = "standard",
            sla: Sla | str | None = None,
            consumes: Sequence[str] = (),
            produces: Sequence[str] = (),
            schedule: str | None = None,
            schedule_timezone: str = "America/New_York",
            schedules: Sequence[Schedule] = (),
            retry_safe: bool | None = None,
            compute_profile: ComputeProfile | None = None,
            timeout_minutes: int | None = None,
            partitioning: Partitioning | None = None,
            blast_radius: Sequence[str] = (),
        ) -> None: ...

    @field_validator("schedule")
    @classmethod
    def _five_fields(cls, value: str | None) -> str | None:
        return _cron(value)

    @field_validator("schedule_timezone")
    @classmethod
    def _schedule_zone(cls, value: str) -> str:
        return _check_zone(value)

    @model_validator(mode="after")
    def _valid(self) -> Meta:
        if self.tier == "critical" and (self.sla is None or not self.runbook.steps):
            msg = "a critical Meta needs an sla and a runbook with steps: whoever is paged needs a deadline and what to do"
            raise ValueError(msg)
        triggers = [name for name, used in (("schedule", self.schedule is not None), ("consumes", bool(self.consumes)), ("schedules", bool(self.schedules))) if used]
        if len(triggers) > 1:
            msg = f"Meta sets {' and '.join(triggers)}: set one (a cron, the assets it waits on, or named schedules); deadlines go in sla"
            raise ValueError(msg)
        names = [item.name for item in self.schedules]
        if repeated := sorted({name for name in names if names.count(name) > 1}):
            msg = f"Meta.schedules repeats the names {repeated}"
            raise ValueError(msg)
        for item in (*self.consumes, *self.produces):
            Asset.declared(item)
        return self


def produced_assets(derived: Iterable[Asset], meta: Meta | None = None) -> tuple[Asset, ...]:
    """The assets a run produces: those its framework derived from its outputs, then `meta.produces`, first of each
    name kept."""
    found: dict[str, Asset] = {}
    for asset in (*derived, *(Asset.declared(item) for item in (meta.produces if meta is not None else ()))):
        found.setdefault(asset.name, asset)
    return tuple(found.values())
