"""`fi_core.params`: dotted overrides on nested Pydantic models, exact Decimal precision, and string preservation."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fi_core.params import apply_overrides, parse_override_value

type OptionalLabel = str | None


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    cap: Decimal = Decimal("0.05")
    floor: float = 0.0
    tags: list[str] = Field(default_factory=list)


class RunParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    top: int = 10
    account_id: str = "00001"
    note: OptionalLabel = None
    mode: Literal["01", "02"] = "01"
    enabled: bool = True
    as_of: date = date(2026, 12, 1)
    weights: list[Decimal] = Field(default_factory=list)
    rates: list[float] = Field(default_factory=list)
    limits: Limits = Field(default_factory=Limits)


class StrictParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    cap: Decimal = Decimal("0.05")
    ratio: float = 0.25
    account_id: str = "00001"
    note: str | None = None
    top: int = 5
    limits: Limits = Field(default_factory=Limits)


def test_apply_overrides_updates_flat_and_dotted_paths_without_mutating_base() -> None:
    base = RunParams().model_dump(mode="json")
    snapshot = json.dumps(base, sort_keys=True)

    merged = apply_overrides(
        RunParams,
        base,
        {"top": "25", "enabled": "false", "as_of": "2026-12-15", "limits.cap": "0.1234567890123456789012345", "limits.floor": "0.01", "limits.tags": '["a", "b"]'},
        name="contoso_model",
    )

    assert json.dumps(base, sort_keys=True) == snapshot
    validated = RunParams.model_validate(merged)
    assert validated.top == 25
    assert validated.enabled is False
    assert validated.as_of == date(2026, 12, 15)
    assert validated.limits.cap == Decimal("0.1234567890123456789012345")
    assert validated.limits.floor == 0.01
    assert validated.limits.tags == ["a", "b"]


def test_decimal_precision_survives_both_lax_and_strict_json_validation() -> None:
    precise = "0.1234567890123456789012345678"
    merged = apply_overrides(StrictParams, StrictParams().model_dump(mode="json"), {"cap": precise, "ratio": "0.1", "top": "7", "account_id": "12345", "note": "null"})

    assert merged["cap"] == precise
    assert merged["ratio"] == 0.1
    assert merged["account_id"] == "12345"
    assert merged["note"] is None

    loaded = StrictParams.model_validate_json(json.dumps(merged))
    assert loaded.cap == Decimal(precise)
    assert loaded.ratio == 0.1
    assert loaded.account_id == "12345"
    assert loaded.note is None
    assert loaded.top == 7


def test_string_fields_keep_numeric_and_boolean_text_verbatim() -> None:
    assert parse_override_value("12345", str) == "12345"
    assert parse_override_value("00042", str | None) == "00042"
    assert parse_override_value("true", str) == "true"
    assert parse_override_value("0.10", Annotated[str, Field(min_length=1)]) == "0.10"
    assert parse_override_value("01", Literal["01", "02"]) == "01"
    assert parse_override_value("null", str) == "null"
    assert parse_override_value("null", str | None) is None


def test_collections_and_non_string_values_preserve_decimal_or_float_types() -> None:
    assert parse_override_value("[0.12345678901234567890, 2]", list[Decimal]) == ["0.12345678901234567890", 2]
    assert parse_override_value("[0.1, 0.2]", list[float]) == [0.1, 0.2]
    assert parse_override_value(Decimal("0.12345678901234567890"), Decimal) == "0.12345678901234567890"
    assert parse_override_value("NaN", float) == "NaN"
    assert parse_override_value("Infinity", Decimal) == "Infinity"


@pytest.mark.parametrize(
    ("path", "match"),
    [
        ("unknown", "no field 'unknown'"),
        ("missing.cap", "no group 'missing'"),
        ("top.sub", "not a nested parameter group"),
        ("limits.unknown", "no field 'unknown'"),
        ("", "invalid override path"),
        ("limits.", "invalid override path"),
        (".cap", "invalid override path"),
    ],
    ids=["unknown-field", "unknown-group", "non-group", "unknown-nested", "empty", "trailing-dot", "leading-dot"],
)
def test_unknown_groups_and_fields_raise_lookup_error(path: str, match: str) -> None:
    with pytest.raises(LookupError, match=match):
        apply_overrides(RunParams, RunParams().model_dump(mode="json"), {path: "1"}, name="contoso_model")


def test_date_and_datetime_overrides_produce_json_serializable_dict() -> None:
    class Dated(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        day: date = date(2026, 1, 1)
        when: datetime = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    merged = apply_overrides(Dated, {"day": date(2026, 1, 1), "when": datetime(2026, 1, 1, 12, 0, tzinfo=UTC)}, {"day": date(2026, 12, 15)})
    raw = json.dumps(merged)
    validated = Dated.model_validate_json(raw)
    assert validated.day == date(2026, 12, 15)
    assert validated.when == datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
