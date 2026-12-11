"""Records, as JSON and fetch functions give them, as one Arrow table: the one builder `fi_core.http`, `fi_core.files`
and the loader share. `pa.Table.from_pylist` reads only the first record's keys, so a key the first record omits would
be dropped; here every key any record has is a column, null where a record omits it."""

from collections.abc import Sequence
from decimal import Decimal
from typing import cast

import pyarrow as pa

from fi_core.errors import InvalidData


def records_table(records: Sequence[dict[str, object]], *, what: str) -> pa.Table:
    """Records as Arrow, with a column for every key any record has: null where a record omits it. A whole number beside
    decimals at the same path is a decimal; any other clash of types raises `InvalidData` naming the field."""
    names = dict.fromkeys(name for record in records for name in record)
    if records and not names:
        msg = f"{what}: {len(records)} records have no fields"
        raise InvalidData(msg)
    return pa.table({name: _column([record.get(name) for record in records], name, what=what) for name in names})


def _column(values: list[object], name: str, *, what: str) -> pa.Array:
    try:
        return pa.array(values)
    except pa.ArrowInvalid, pa.ArrowTypeError:
        pass
    try:  # JSON writes a whole price as 99 among prices as 1.2345: one decimal column, not a clash
        return pa.array(_unified(values))
    except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
        msg = f"{what}: field {name!r} holds values of more than one type: {error}"
        raise InvalidData(msg) from error


def _unified(values: Sequence[object]) -> list[object]:
    """`values` with each whole number a `Decimal` where others beside it, at the same path, are decimals."""
    present = [value for value in values if value is not None]
    if present and all(isinstance(value, dict) for value in present):
        mappings = cast("Sequence[dict[str, object] | None]", values)
        keys = dict.fromkeys(key for mapping in mappings if mapping is not None for key in mapping)
        columns = {key: _unified([mapping.get(key) if mapping is not None else None for mapping in mappings]) for key in keys}
        return [None if mapping is None else {key: columns[key][index] for key in keys} for index, mapping in enumerate(mappings)]
    if present and all(isinstance(value, list) for value in present):
        lists = cast("Sequence[list[object] | None]", values)
        flat = iter(_unified([item for items in lists if items is not None for item in items]))
        return [None if items is None else [next(flat) for _ in items] for items in lists]
    if any(isinstance(value, Decimal) for value in present):
        return [Decimal(value) if isinstance(value, int) and not isinstance(value, bool) else value for value in values]
    return list(values)
