"""Markers a row's field annotations carry, and the field types rows share. Pure: no pandas, no pyarrow.

class Position(Row):
    account_id: Annotated[str, MaxLength(20)]
    quantity: Annotated[Decimal, Precision(18, 4)]
    updated_at: Annotated[datetime, Zone("America/New_York")] | None
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from pydantic import StringConstraints


@dataclass(frozen=True)
class Precision:
    """A `Decimal` column's digits in all, and after the point, as SQL's `DECIMAL(precision, scale)`."""

    precision: int
    scale: int


@dataclass(frozen=True)
class MaxLength:
    """The most characters a `str` column holds."""

    chars: int


@dataclass(frozen=True)
class Zone:
    """The IANA zone a `datetime` column's naive values are in, in its sources and destinations. In a frame a datetime
    is always UTC. Without one, a naive value is refused: the moment it names would be a guess."""

    name: str


UtcDatetime = Annotated[datetime, Zone("UTC")]
"""A datetime whose naive source values are UTC."""
Id = Annotated[str, StringConstraints(min_length=1, max_length=64)]
"""A key from a source system, such as a portfolio's id."""
RunId = Annotated[str, StringConstraints(pattern=r"^[0-9A-Za-z][0-9A-Za-z._-]{0,127}$")]
"""Names a run, and the snapshot folder it saves."""
