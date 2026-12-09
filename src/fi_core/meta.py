"""The operational contract a model or job exports: who owns it, how urgent it is, when it runs and how to recover it.
Pure: no I/O.

`Owner`, `Sla` and `Runbook` are the pydantic faces of `fi_job_contract.meta`'s specs: each validates by building its
spec, so those rules live in one place. Shorthands keep a declaration from a file or a mapping short:

    Meta.model_validate({"owner": {"team": "Contoso Quant", "primary": "dana", "email": "quant@contoso.com"}, "runbook": "Rebalances stop", "sla": "07:30"})

In code, give the objects: `Meta(owner=..., runbook=Runbook(impact="Rebalances stop"), sla=Sla(deadline=time(7, 30)))`.

A framework derives the assets a job produces from its outputs and passes them to `derived_asset_refs` and
`to_meta_spec`: this module knows no outputs."""

import re
from collections.abc import Iterable, Sequence
from datetime import time
from typing import TYPE_CHECKING, Annotated

from fi_job_contract.assets import AssetRef, parse_declared_asset
from fi_job_contract.manifest import ComputeProfile, Partitioning
from fi_job_contract.meta import MetaSpec, OwnerSpec, RunbookSpec, SlaSpec, Tier, validate_cron
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator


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
        self.to_spec()  # `OwnerSpec` holds the rules: a team, a primary and at least one alert target
        return self

    def to_spec(self) -> OwnerSpec:
        return OwnerSpec(team=self.team, primary=self.primary, backup=self.backup, slack=self.slack, email=self.email)


class Sla(_Model):
    deadline: time
    """Wall-clock deadline in `timezone`."""
    timezone: str = "America/New_York"
    warn_before_minutes: int = 15

    @model_validator(mode="after")
    def _valid(self) -> Sla:
        self.to_spec()  # `SlaSpec` holds the rules: an IANA zone and a warning that is not negative
        return self

    def to_spec(self) -> SlaSpec:
        return SlaSpec(deadline=self.deadline, timezone=self.timezone, warn_before_minutes=self.warn_before_minutes)


class Runbook(_Model):
    impact: str
    """What the business loses when the run is late or fails."""
    upstream: str = ""
    steps: tuple[str, ...] = ()
    """Ordered recovery steps; a `critical` tier needs at least one."""
    url: str | None = None

    @model_validator(mode="after")
    def _valid(self) -> Runbook:
        self.to_spec()  # `RunbookSpec` holds the rule: an impact that is not empty
        return self

    def to_spec(self) -> RunbookSpec:
        return RunbookSpec(impact=self.impact, upstream=self.upstream, steps=self.steps, url=self.url)


def _sla(value: object) -> object:
    return Sla(deadline=time.fromisoformat(value)) if isinstance(value, str) else value


def _runbook(value: object) -> object:
    return Runbook(impact=value) if isinstance(value, str) else value


def _cron(value: str | None) -> str | None:
    if value is not None:
        validate_cron(value)
    return value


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
            parse_declared_asset(item)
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
    """None: the framework derives it from the outputs. False always wins."""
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
            parse_declared_asset(item)
        return self


def derived_asset_refs(derived: Iterable[AssetRef], meta: Meta | None = None) -> tuple[AssetRef, ...]:
    """The assets a run produces: those its framework derived from its outputs, then `meta.produces`, first of each
    name kept."""
    refs: dict[str, AssetRef] = {}
    for ref in (*derived, *(parse_declared_asset(item) for item in (meta.produces if meta is not None else ()))):
        refs.setdefault(ref.name, ref)
    return tuple(refs.values())


def to_meta_spec(meta: Meta, derived: Iterable[AssetRef] = (), *, sla: Sla | None = None) -> MetaSpec:
    """`meta` as `fi_job_contract`'s spec. Its blast radius, unless declared, is the assets it produces; `sla`, a
    `Schedule`'s own, replaces `meta.sla`."""
    blast = meta.blast_radius or tuple(ref.name for ref in derived_asset_refs(derived, meta))
    chosen = sla if sla is not None else meta.sla
    return MetaSpec(owner=meta.owner.to_spec(), tier=meta.tier, sla=chosen.to_spec() if chosen is not None else None, runbook=meta.runbook.to_spec(), blast_radius=blast)
