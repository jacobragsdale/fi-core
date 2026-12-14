"""`Meta` and `Owner` validate as declared; the standard run labels are fixed."""

import pytest
from pydantic import ValidationError

from fi_core.meta import ORCHESTRATOR_RUN_ID_LABEL, REQUEST_ID_LABEL, RUN_KIND_LABEL, SCHEDULE_LABEL, STANDARD_LABELS, TRIGGERED_BY_LABEL, Meta, Owner

OWNER = Owner.model_validate({"team": "Contoso Quant", "primary": "dana", "email": "quant@contoso.com"})


def test_a_meta_takes_an_owner_a_team_name_or_nothing() -> None:
    assert OWNER.email == ("quant@contoso.com",)
    assert Meta(owner=OWNER, description="Daily rebalance").owner == OWNER
    assert Meta(owner="Contoso Quant").owner == "Contoso Quant"
    assert Meta() == Meta(owner=None, description="")


@pytest.mark.parametrize(("fields", "error"), [({"owner": " "}, "must not be blank"), ({"colour": "red"}, "Extra inputs are not permitted")], ids=["blank-owner", "extra"])
def test_a_meta_that_breaks_a_rule_is_refused(fields: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Meta.model_validate(fields)


def test_owner_keeps_its_rules() -> None:
    with pytest.raises(ValidationError, match="alert target"):
        Owner(team="Contoso Quant", primary="dana")
    with pytest.raises(ValidationError, match="needs a team and a primary"):
        Owner(team=" ", primary="dana", email="quant@contoso.com")
    with pytest.raises(ValidationError, match="email addresses must not be blank"):
        Owner(team="Contoso Quant", primary="dana", email=("quant@contoso.com", " "))


def test_standard_run_labels() -> None:
    expected = frozenset({RUN_KIND_LABEL, SCHEDULE_LABEL, TRIGGERED_BY_LABEL, ORCHESTRATOR_RUN_ID_LABEL, REQUEST_ID_LABEL})
    assert expected == STANDARD_LABELS
