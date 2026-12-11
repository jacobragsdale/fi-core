"""`Meta`, its parts and assets validate as declared, with shorthands."""

from datetime import time

import pytest
from pydantic import ValidationError

from fi_core.meta import Asset, Meta, Owner, Runbook, Schedule, Sla, asset_name, check_cron, produced_assets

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


def test_owner_sla_and_runbook_keep_their_rules() -> None:
    with pytest.raises(ValidationError, match="alert target"):
        Owner(team="Contoso Quant", primary="dana")
    with pytest.raises(ValidationError, match="IANA"):
        Sla(deadline=time(7), timezone="Mars/Olympus")
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        Sla(deadline=time(7), warn_before_minutes=-1)
    with pytest.raises(ValidationError, match="needs an impact"):
        Runbook(impact=" ")


def test_produced_assets_put_the_derived_first_and_keep_the_first_of_each_name() -> None:
    derived = (Asset(name="contoso.weights", uri="mssql://contoso/weights"),)
    meta = Meta(owner=OWNER, runbook=RUNBOOK, produces=("contoso.weights", "contoso.trades"))

    assert produced_assets(derived, meta) == (derived[0], Asset(name="contoso.trades", uri="fi://datasets/contoso.trades"))


@pytest.mark.parametrize(
    ("item", "expected"),
    [("contoso.prices", Asset(name="contoso.prices", uri="fi://datasets/contoso.prices")), ("fi://table/warehouse/Prices", Asset(name="prices", uri="fi://table/warehouse/Prices"))],
)
def test_a_declared_asset_is_a_name_or_a_uri(item: str, expected: Asset) -> None:
    assert Asset.declared(item) == expected


def test_assets_of_tables_and_outputs_and_bad_names() -> None:
    assert Asset.table("warehouse", "prices") == Asset(name="warehouse.prices", uri="fi://table/warehouse/prices")
    assert Asset.output("income", "orders") == Asset(name="income_orders", uri="fi://trellis/income/orders")
    assert asset_name("  9 Contoso Prices!! ") == "contoso_prices_"
    with pytest.raises(ValidationError, match="must match"):
        Asset(name="Prices", uri="fi://datasets/prices")
    with pytest.raises(ValidationError, match="without spaces or placeholders"):
        Asset(name="prices", uri="fi://table/{db}/prices")


@pytest.mark.parametrize("cron", ["0 6 * * 1-5", "*/15 9-17 * JAN,FEB MON-FRI"])
def test_a_five_field_cron_passes(cron: str) -> None:
    assert check_cron(cron) == cron


@pytest.mark.parametrize(("cron", "error"), [("@daily", "must have 5 fields"), ("0 0 6 * * 1", "got 6"), ("60 * * * *", "minute field")])
def test_any_other_cron_is_refused(cron: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_cron(cron)
