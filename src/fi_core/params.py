"""Parameter overrides over Pydantic models: dotted paths (`limits.cap=0.1`), exact Decimal parsing, and annotation-aware
string preservation so numeric-looking strings (like `'12345'` for a `str` field) never turn into ints. Pure: stdlib and
Pydantic only, no I/O."""

import json
import typing
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from types import NoneType, UnionType
from typing import Annotated, Literal, TypeAliasType, cast, get_args, get_origin

from pydantic import BaseModel

__all__ = ["apply_overrides", "parse_override_value"]


def apply_overrides(model_cls: type[BaseModel], base: Mapping[str, object], overrides: Mapping[str, object], *, name: str = "params") -> dict[str, object]:
    """Return a JSON-ready copy of `base` with each of `overrides` applied along dotted field paths on `model_cls`.
    Unknown groups or fields raise `LookupError`. Parsed `Decimal` values are serialized as strings so subsequent
    `model_validate` / `model_validate_json` calls keep full precision."""
    merged = _deep_copy_mapping(base)
    for path, raw_value in overrides.items():
        segments = path.split(".")
        if not path or any(not part for part in segments):
            msg = f"--param {path}: invalid override path on {name}"
            raise LookupError(msg)
        *groups, last = segments
        current_model = model_cls
        current_dict = merged
        for group_name in groups:
            field_info = current_model.model_fields.get(group_name)
            if field_info is None:
                msg = f"--param {path}: {name} has no group {group_name!r}; available fields: {sorted(current_model.model_fields)}"
                raise LookupError(msg)
            nested_model = _nested_model(field_info.annotation)
            if nested_model is None:
                msg = f"--param {path}: {name}'s field {group_name!r} is not a nested parameter group"
                raise LookupError(msg)
            existing = current_dict.get(group_name)
            if isinstance(existing, Mapping):
                sub_dict = _deep_copy_mapping(existing)
            elif existing is None:
                sub_dict = _default_group(field_info)
            else:
                msg = f"--param {path}: {name}'s group {group_name!r} is not a mapping"
                raise LookupError(msg)
            current_dict[group_name] = sub_dict
            current_dict = sub_dict
            current_model = nested_model
        leaf_info = current_model.model_fields.get(last)
        if leaf_info is None:
            msg = f"--param {path}: {name} has no field {last!r}; available fields: {sorted(current_model.model_fields)}"
            raise LookupError(msg)
        current_dict[last] = parse_override_value(raw_value, leaf_info.annotation)
    return merged


def parse_override_value(raw: object, annotation: object) -> object:
    """Parse one override value according to the target field's `annotation`.

    - String-only targets (`str`, `str | None`, `Literal[str, ...]`) keep string input verbatim (except `'null'` when
      nullable -> `None`), so `'12345'` stays `'12345'`.
    - Other string inputs are parsed as JSON with `parse_float=Decimal` (rejecting non-finite JSON constants `NaN` /
      `Infinity` so they fall back to string and fail validation cleanly).
    - `Decimal` values are converted to `str` for JSON-ready dicts (unless the target annotation expects `float` only,
      in which case `float` is returned so strict Pydantic JSON validation accepts it).
    """
    allows_none, leaves = _unwrap_leaves(annotation)
    if isinstance(raw, str):
        if _is_string_only(leaves):
            return None if allows_none and raw == "null" else raw
        try:
            parsed: object = json.loads(raw, parse_float=Decimal, parse_constant=_reject_non_finite)
        except ValueError:
            return raw
        return _json_ready(parsed, float_only=_is_float_only(leaves))
    return _json_ready(raw, float_only=_is_float_only(leaves))


def _reject_non_finite(token: str) -> object:
    msg = f"non-finite JSON constant {token!r}"
    raise ValueError(msg)


def _deep_copy_mapping[K](mapping: Mapping[K, object]) -> dict[str, object]:
    return {str(key): _deep_copy_value(value) for key, value in mapping.items()}


def _deep_copy_value(value: object) -> object:
    if isinstance(value, Mapping):
        return _deep_copy_mapping(value)
    if isinstance(value, list):
        return [_deep_copy_value(item) for item in value]
    if isinstance(value, tuple):
        return [_deep_copy_value(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _default_group(field_info: object) -> dict[str, object]:
    get_default = getattr(field_info, "get_default", None)
    if callable(get_default):
        default = get_default(call_default_factory=True)
        if isinstance(default, BaseModel):
            return cast("dict[str, object]", default.model_dump(mode="json"))
    return {}


def _unwrap_leaves(annotation: object) -> tuple[bool, tuple[object, ...]]:
    """Unwrap `TypeAliasType`, `Annotated`, and `Union`/`|` into `(allows_none, non_none_leaves)`."""
    allows_none = False
    leaves: list[object] = []
    stack: list[object] = [annotation]
    while stack:
        item = stack.pop()
        if isinstance(item, TypeAliasType):
            stack.append(item.__value__)
        elif get_origin(item) is Annotated:
            stack.append(get_args(item)[0])
        elif get_origin(item) in {typing.Union, UnionType} or isinstance(item, UnionType):
            for member in reversed(get_args(item)):
                if member is NoneType:
                    allows_none = True
                else:
                    stack.append(member)
        elif item is NoneType:
            allows_none = True
        else:
            leaves.append(item)
    return allows_none, tuple(leaves)


def _nested_model(annotation: object) -> type[BaseModel] | None:
    _, leaves = _unwrap_leaves(annotation)
    models = [leaf for leaf in leaves if isinstance(leaf, type) and issubclass(leaf, BaseModel)]
    return models[0] if len(models) == 1 and len(leaves) == 1 else None


def _is_string_only(leaves: tuple[object, ...]) -> bool:
    if not leaves:
        return False
    for leaf in leaves:
        if leaf is str:
            continue
        if get_origin(leaf) is Literal and (args := get_args(leaf)) and all(isinstance(arg, str) for arg in args):
            continue
        return False
    return True


def _contains_type(annotation: object, target: type) -> bool:
    _, leaves = _unwrap_leaves(annotation)
    for leaf in leaves:
        if leaf is target:
            return True
        if any(_contains_type(arg, target) for arg in get_args(leaf)):
            return True
    return False


def _is_float_only(leaves: tuple[object, ...]) -> bool:
    has_float = any(_contains_type(leaf, float) for leaf in leaves)
    has_decimal = any(_contains_type(leaf, Decimal) for leaf in leaves)
    return has_float and not has_decimal


def _json_ready(value: object, *, float_only: bool) -> object:
    if isinstance(value, Decimal):
        return float(value) if float_only else str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return [_json_ready(item, float_only=float_only) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item, float_only=float_only) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item, float_only=float_only) for key, item in cast("Mapping[object, object]", value).items()}
    return value
