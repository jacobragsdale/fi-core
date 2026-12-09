"""`Meta` validates as `fi_job_contract`'s specs do, with shorthands, and becomes a `MetaSpec`."""

from datetime import time

import pytest
from fi_job_contract.assets import AssetRef, parse_declared_asset
from pydantic import ValidationError

from fi_core.meta import Meta, Owner, Runbook, Schedule, Sla, derived_asset_refs, to_meta_spec

OWNER = Owner.model_validate({"team": "Contoso Quant", "primary": "dana", "email": "quant@contoso.com"})
RUNBOOK = Runbook(impact="Rebalances stop")


def test_shorthands_expand() -> None:
    meta = Meta.model_validate({"owner": OWNER, "runbook": "Rebalances stop", "sla": "07:30"})

    assert OWNER.email == ("quant@contoso.com",)
    assert meta.runbook == Runbook(impact="Rebalances stop")
    assert meta.sla == Sla(deadline=time(7, 30), timezone="America/New_York")


def test_shorthands_work_directly_in_python_and_typecheck() -> None:
    direct = Meta(owner=Owner(team="Contoso Quant", primary="alice", email="quant@contoso.com"), runbook="Risk sees yesterday's valuations.", sla="07:30", schedule="0 6 * * 1-5")
    assert direct.owner.email == ("quant@contoso.com",)
    assert direct.tier == "standard"
    assert direct.runbook == Runbook(impact="Risk sees yesterday's valuations.")
    assert direct.sla == Sla(deadline=time(7, 30))
    assert Schedule(name="morning", cron="30 6 * * 1-5", sla="07:00").sla == Sla(deadline=time(7, 0))


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"tier": "critical", "sla": "07:30"}, "a critical Meta needs an sla and a runbook with steps"),
        ({"schedule": "0 7 * * 1-5", "consumes": ("contoso.prices",)}, "Meta sets schedule and consumes: set one"),
        ({"schedule": "0 7 * *"}, "cron"),
        ({"schedules": (Schedule(name="am", cron="0 7 * * *"), Schedule(name="am", cron="0 9 * * *"))}, r"repeats the names \['am'\]"),
        ({"timeout_minutes": 0}, "greater than 0"),
        ({"colour": "red"}, "Extra inputs are not permitted"),
    ],
    ids=["critical", "two-triggers", "bad-cron", "repeated-schedule", "timeout", "extra"],
)
def test_a_meta_that_breaks_a_rule_is_refused(fields: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Meta.model_validate({"owner": OWNER, "runbook": "Rebalances stop"} | fields)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"name": "Morning Run", "cron": "0 7 * * *"}, "must match"),
        ({"name": "am"}, "sets neither cron and consumes"),
        ({"name": "am", "cron": "0 7 * * *", "consumes": ("contoso.prices",)}, "sets both cron and consumes"),
        ({"name": "am", "cron": "0 7 * * *", "params": " "}, "empty params path"),
    ],
)
def test_a_schedule_that_breaks_a_rule_is_refused(fields: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Schedule.model_validate(fields)


def test_owner_sla_and_runbook_take_the_specs_rules() -> None:
    with pytest.raises(ValidationError):
        Owner(team="Contoso Quant", primary="dana")  # no alert target
    with pytest.raises(ValidationError):
        Sla(deadline=time(7), timezone="Mars/Olympus")
    with pytest.raises(ValidationError):
        Runbook(impact="")


def test_produced_assets_put_the_derived_first_and_keep_the_first_of_each_name() -> None:
    derived = (AssetRef(name="contoso.weights", uri="mssql://contoso/weights"),)
    meta = Meta(owner=OWNER, runbook=RUNBOOK, produces=("contoso.weights", "contoso.trades"))

    assert derived_asset_refs(derived, meta) == (derived[0], parse_declared_asset("contoso.trades"))


def test_the_spec_takes_a_schedules_sla_and_defaults_its_blast_radius_to_what_it_produces() -> None:
    meta = Meta(owner=OWNER, runbook=RUNBOOK, sla=Sla(deadline=time(7, 30)), produces=("contoso.trades",))

    spec = to_meta_spec(meta, (AssetRef(name="contoso.weights", uri="mssql://contoso/weights"),), sla=Sla(deadline=time(9)))

    assert spec.blast_radius == ("contoso.weights", "contoso.trades")
    assert spec.sla is not None
    assert spec.sla.deadline == "09:00:00"
    assert spec.owner.team == "Contoso Quant"
