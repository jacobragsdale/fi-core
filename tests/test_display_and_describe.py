import json
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

import pandas as pd
import pytest
from pydantic import Field

from fi_core.data import Agg, Dataset, Format, MaxLength, Precision, Provider, Row, RowError, ShadowRoute, Zone, arrow_schema, columns, describe, schema_with_key, sql_binds
from fi_core.data.shadow import reconcile


class Holding(Row):
    cusip: Annotated[str, MaxLength(9)]
    market_value: Annotated[float, Format("money", 0, currency="USD"), Agg("sum")] = Field(title="Mkt value")
    """Market value in USD."""
    duration: Annotated[float, Format("number", 2), Agg("weighted_mean", "market_value")]
    oas: Annotated[float, Format("bps", 0), Agg("weighted_mean", "market_value")] = Field(ge=-0.5, le=0.5)
    """Option-adjusted spread, as a fraction."""
    price32: Annotated[float, Format("price32", step="quarter")] | None = None
    par: Annotated[Decimal, Precision(18, 2), Format("money", 2, currency="USD")] = Decimal("0.00")


def test_display_metadata_stays_on_arrow_fast_path_and_stamps_schema() -> None:
    cols = {col.name: col for col in columns(Holding)}
    assert not cols["market_value"].rules
    assert not cols["duration"].rules
    assert not cols["oas"].rules
    assert not cols["price32"].rules
    assert not cols["par"].rules

    schema = arrow_schema(Holding)
    mv_meta = schema.field("market_value").metadata
    assert mv_meta is not None
    assert mv_meta[b"description"] == b"Market value in USD."
    assert mv_meta[b"basis.title"] == b"Mkt value"
    assert json.loads(mv_meta[b"basis.format"]) == {"currency": "USD", "decimals": 0, "kind": "money"}
    assert json.loads(mv_meta[b"basis.agg"]) == {"how": "sum"}

    oas_meta = schema.field("oas").metadata
    assert oas_meta is not None
    assert json.loads(oas_meta[b"basis.format"]) == {"decimals": 0, "kind": "bps"}
    assert json.loads(oas_meta[b"basis.agg"]) == {"how": "weighted_mean", "weight": "market_value"}

    json_schema = Holding.model_json_schema()
    assert json_schema["properties"]["market_value"]["x-basis-format"] == {"currency": "USD", "decimals": 0, "kind": "money"}
    assert json_schema["properties"]["market_value"]["x-basis-agg"] == {"how": "sum"}
    assert json_schema["properties"]["oas"]["x-basis-agg"] == {"how": "weighted_mean", "weight": "market_value"}

    keyed = schema_with_key(schema, ("cusip",))
    assert keyed.metadata is not None
    assert json.loads(keyed.metadata[b"fi.key"]) == ["cusip"]


def test_format_and_agg_validation_rejects_bad_declarations() -> None:
    with pytest.raises(ValueError, match="ISO 4217"):
        Format("money")
    with pytest.raises(ValueError, match="ISO 4217"):
        Format("money", currency="USD\n")
    with pytest.raises(ValueError, match="money"):
        Format("number", currency="USD")
    with pytest.raises(ValueError, match="price32"):
        Format("number", step="quarter")
    with pytest.raises(ValueError, match="0 to 15"):
        Format("number", 16)
    with pytest.raises(ValueError, match="weight column"):
        Agg("weighted_mean")
    with pytest.raises(ValueError, match="weighted_mean"):
        Agg("sum", "mv")

    with pytest.raises(RowError, match="numeric"):

        class _BadStr(Row):
            name: Annotated[str, Format("number", 2)]

    with pytest.raises(RowError, match="Literal"):

        class _BadLiteral(Row):
            side: Annotated[Literal["buy", "sell"], Agg("sum")]

    with pytest.raises(RowError, match="int column"):

        class _BadIntBps(Row):
            spread: Annotated[int, Format("bps", 0)] = Field(ge=-1, le=1)

    with pytest.raises(RowError, match="lower and an upper bound"):

        class _MissingUpper(Row):
            spread: Annotated[float, Format("bps", 0)] = Field(ge=-0.5)

    with pytest.raises(RowError, match="exceeds Decimal scale"):

        class _BadDecimalScale(Row):
            amount: Annotated[Decimal, Precision(10, 2), Format("money", 3, currency="USD")]

    with pytest.raises(RowError, match="not a field"):

        class _MissingWeight(Row):
            dur: Annotated[float, Agg("weighted_mean", "missing")]

    with pytest.raises(RowError, match="not be nullable"):

        class _NullableWeight(Row):
            mv: float | None = None
            dur: Annotated[float, Agg("weighted_mean", "mv")]

    with pytest.raises(RowError, match="numeric"):

        class _NonNumericWeight(Row):
            label: str
            dur: Annotated[float, Agg("weighted_mean", "label")]


def test_cache_key_ignores_prose_and_display_markers_and_tracks_structural_settings() -> None:
    class RowV1(Row):
        id: str
        val: float = Field(ge=0.0, le=1.0)

    class RowV2(Row):
        id: str
        val: Annotated[float, Format("pct", 2), Agg("mean")] = Field(ge=0.0, le=1.0, title="Value")
        """Updated prose docstring."""

    ds1 = Dataset("x", RowV1, source="db", query="SELECT 1")
    ds2 = Dataset("x", RowV2, source="db", query="SELECT 1")
    binds = {"as_of_date": date(2026, 12, 10)}
    assert ds1.cache_key(None, binds) == ds2.cache_key(None, binds)
    assert ds1.cache_key(None, binds, environment="qa") != ds1.cache_key(None, binds, environment="prod")
    assert ds1.cache_key(None, binds, query_hash="a") != ds1.cache_key(None, binds, query_hash="b")

    # Structural dataset fields affect cache_key
    assert Dataset("x", RowV1, key=("id",), source="db", query="SELECT 1").cache_key(None, binds) != ds1.cache_key(None, binds)
    assert Dataset("x", RowV1, on_invalid="drop", source="db", query="SELECT 1").cache_key(None, binds) != ds1.cache_key(None, binds)
    assert Dataset("x", RowV1, extra_columns="forbid", source="db", query="SELECT 1").cache_key(None, binds) != ds1.cache_key(None, binds)

    # Zone and MaxLength affect cache_key
    class ZonedA(Row):
        at: Annotated[datetime, Zone("UTC")]
        code: Annotated[str, MaxLength(8)]

    class ZonedB(Row):
        at: Annotated[datetime, Zone("America/New_York")]
        code: Annotated[str, MaxLength(8)]

    class LongerCode(Row):
        at: Annotated[datetime, Zone("UTC")]
        code: Annotated[str, MaxLength(16)]

    assert Dataset("z", ZonedA, source="db", query="q").cache_key(None, binds) != Dataset("z", ZonedB, source="db", query="q").cache_key(None, binds)
    assert Dataset("z", ZonedA, source="db", query="q").cache_key(None, binds) != Dataset("z", LongerCode, source="db", query="q").cache_key(None, binds)

    # Columns literally named `title` or `description` are preserved inside `properties` when stripping prose
    class ProseNamedA(Row):
        title: str = Field(min_length=1)
        description: str = Field(min_length=1)

    class ProseNamedB(Row):
        title: str = Field(min_length=5)
        description: str = Field(min_length=1)

    assert Dataset("p", ProseNamedA, source="db", query="q").cache_key(None, binds) != Dataset("p", ProseNamedB, source="db", query="q").cache_key(None, binds)


def test_describe_repr_markdown_sql_binds_and_shadow_summary() -> None:
    class MarkdownRow(Row):
        cusip: Annotated[str, MaxLength(9)]
        """Pipe | and\nnewline in description."""
        market_value: Annotated[float, Format("money", 0, currency="USD"), Agg("sum")]

    ds = Dataset("holdings", Holding, key=("cusip",), per="cusip", providers={"legacy": Provider("wh", "SELECT * FROM h WHERE dt = %(as_of_date)s"), "v2": Provider("api", "/v2/holdings")})
    info = describe(ds)
    assert info["name"] == "holdings"
    assert info["key"] == ["cusip"]
    assert "Dataset('holdings'" in repr(ds)
    md = ds._repr_markdown_()
    assert "### Dataset `holdings`" in md
    assert "``" not in md

    md_escaped = Dataset("m", MarkdownRow, source="db", query="q")._repr_markdown_()
    assert r"Pipe \| and newline in description." in md_escaped
    assert "``" not in md_escaped

    sql = "-- %(ignored)s\nSELECT ':also_ignored' FROM t WHERE d = %(as_of_date)s AND id IN (:ids) /* :nope */"
    assert sql_binds(sql) == {"as_of_date", "ids"}

    left = pd.DataFrame({"cusip": ["A", "B"], "mv": [10.0, 20.0]})
    right = pd.DataFrame({"cusip": ["A", "C"], "mv": [11.0, 30.0]})
    report = reconcile(left, right, dataset="holdings", route=ShadowRoute("legacy", "v2"), key=("cusip",), as_of_date=date(2026, 12, 10))
    summary = report.summary()
    assert "holdings (legacy vs v2)" in summary
    assert "1 value diffs" in summary
