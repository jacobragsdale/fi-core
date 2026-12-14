"""What a model or job says about itself, and the standard labels a run carries. Pure: no I/O.

    Meta(owner=Owner(team="Contoso Quant", primary="dana", email="quant@contoso.com"), description="Daily rebalance")

A bare string is a valid owner too: `Meta(owner="Contoso Quant")`."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, model_validator

type RunKind = Literal["scheduled", "on_demand", "what_if", "scenario", "sandbox"]
"""What started a run: the value of its `run_kind` label."""
type SnapshotMode = Literal["full", "on_failure", "off", "metadata_only"]
"""How a run keeps snapshot Parquet frames: always (`full`), only when a run fails (`on_failure`), or never (`off` / `metadata_only`)."""

RUN_KIND_LABEL = "run_kind"
"""A `RunKind`; scheduled runs set `scheduled`."""
SCHEDULE_LABEL = "schedule"
"""The job that ran it: `<name>`, or `<name>_<schedule>` for one of several schedules."""
TRIGGERED_BY_LABEL = "triggered_by"
"""Who or what asked for the run, such as a user or a pipeline."""
ORCHESTRATOR_RUN_ID_LABEL = "orchestrator_run_id"
"""The orchestrator's id of the run, such as Airflow's DAG run id."""
REQUEST_ID_LABEL = "request_id"
"""The id of the request that asked for an on-demand run."""
STANDARD_LABELS: frozenset[str] = frozenset({RUN_KIND_LABEL, SCHEDULE_LABEL, TRIGGERED_BY_LABEL, ORCHESTRATOR_RUN_ID_LABEL, REQUEST_ID_LABEL})
"""Every standard run label key; a run may set others too."""

__all__ = ["ORCHESTRATOR_RUN_ID_LABEL", "REQUEST_ID_LABEL", "RUN_KIND_LABEL", "SCHEDULE_LABEL", "STANDARD_LABELS", "TRIGGERED_BY_LABEL", "Meta", "Owner", "RunKind", "SnapshotMode"]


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


class Meta(_Model):
    owner: Owner | str | None = None
    """An `Owner`, a team's name alone, or None."""
    description: str = ""

    @model_validator(mode="after")
    def _valid(self) -> Meta:
        if isinstance(self.owner, str) and not self.owner.strip():
            msg = "a Meta owner must not be blank; leave it None"
            raise ValueError(msg)
        return self
