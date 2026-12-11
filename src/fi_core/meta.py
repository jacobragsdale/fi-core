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

_CRON_FIELDS: tuple[tuple[str, int, int, frozenset[str]], ...] = (
    ("minute", 0, 59, frozenset()),
    ("hour", 0, 23, frozenset()),
    ("day of month", 1, 31, frozenset()),
    ("month", 1, 12, frozenset({"JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"})),
    ("day of week", 0, 7, frozenset({"SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"})),
)
_CRON_SEPARATORS = re.compile(r"[,/-]")
ASSET_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_NOT_IN_NAME = re.compile(r"[^a-z0-9_.-]+")


def check_cron(expression: str) -> str:
    """`expression`, if it is a standard 5-field cron (minute hour day-of-month month day-of-week), else `ValueError`.

    Each field is `*`, numbers in range, or `JAN`-`DEC` / `SUN`-`SAT` names, combined with `,` lists, `-` ranges, and
    `/` steps. Six fields and `@daily`-style shorthands are refused, so every scheduler reads it the same way."""
    fields = expression.split()
    if len(fields) != len(_CRON_FIELDS):
        msg = f"cron {expression!r} must have 5 fields (minute hour day-of-month month day-of-week), got {len(fields)}"
        raise ValueError(msg)
    for text, (label, low, high, names) in zip(fields, _CRON_FIELDS, strict=True):
        for part in _CRON_SEPARATORS.split(text):
            if not (part == "*" or part.upper() in names or (part.isascii() and part.isdigit() and low <= int(part) <= high)):
                msg = f"cron {expression!r}: {label} field {text!r} has invalid part {part!r}; use *, {low}-{high}{', names' if names else ''}, and , - /"
                raise ValueError(msg)
    return expression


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
        if not (self.slack or "").strip() and not self.email:
            msg = "an Owner needs an alert target: slack or email"
            raise ValueError(msg)
        return self


class Sla(_Model):
    deadline: time
    """Wall-clock deadline in `timezone`."""
    timezone: str = "America/New_York"
    warn_before_minutes: Annotated[int, Field(ge=0)] = 15

    @field_validator("timezone")
    @classmethod
    def _zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            msg = f"{value!r} is not an IANA time zone"
            raise ValueError(msg) from error
        return value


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
        if "{" in value or "}" in value or any(char.isspace() for char in value) or not parsed.scheme or not (parsed.netloc or parsed.path):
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
        return cls(name=asset_name(f"{database}.{table}"), uri=f"fi://table/{database}/{table}")

    @classmethod
    def output(cls, model: str, output: str) -> Asset:
        """A trellis model's output, `<model>_<output>`."""
        return cls(name=asset_name(f"{model}_{output}"), uri=f"fi://trellis/{model}/{output}")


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
