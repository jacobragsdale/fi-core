"""Structured logging. Each record is one JSON object per line on stderr, for agents and Azure Monitor, or a line for a
person at a terminal: `setup` picks text when stderr is a terminal and JSON otherwise, unless told. `<PREFIX>LEVEL` and
`<PREFIX>FORMAT` in the environment override both, as `FI_LOG_FORMAT=text`.

To log, use stdlib logging and put data in `extra`. Each key becomes a JSON field, and frames, series, numpy values,
dates and pydantic models serialize as they are:

    log = logging.getLogger(__name__)
    log.info("loaded", extra={"dataset": "positions", "rows": 12})

Keys that clash with `LogRecord` attributes (`name`, `module`, `filename`, ...) raise. Keep records small: AKS splits
lines over 16KB. To time a block, use `timed`.

A run binds its id first, with `bind(run_id=...)`, process-wide, so every thread's records carry it; a block adds its
own fields with `fields(...)`, in its own thread or task alone (a context variable), as while one portfolio is
decided. Exceptions need nothing: a framework logs what ended a run once, with `failure`, as one line for an outcome
and with its traceback for a bug; a JSON record carries the notes, root cause and where it surfaced."""

import logging
import sys
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, override

import numpy as np
import pandas as pd
from pydantic import BeforeValidator, ConfigDict, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from fi_core.errors import ExitCode

_PACKAGE = Path(__file__).resolve().parent
_STANDARD = {*vars(logging.makeLogRecord({})), "message", "asctime"}  # LogRecord's own attributes, not `extra` fields
_bound: dict[str, object] = {}  # fields on every record this process logs, in every thread; see `bind`
_fields: ContextVar[dict[str, object]] = ContextVar("fi_core_log_fields")  # fields of the current block, in this thread or task; see `fields`
_included: list[str] = []  # packages whose loggers log at the configured level; see `include`
_MAX_LOG_ROWS = 20
_MAX_LOG_COLS = 10
_MAX_LOG_ITEMS = 50
_MAX_FALLBACK_CHARS = 1000


type Format = Literal["json", "text"]

__all__ = [
    "BRIEF_IDS",
    "Format",
    "JsonFormatter",
    "LogSettings",
    "TextFormatter",
    "bind",
    "bound",
    "brief",
    "clear_bound",
    "describe",
    "failure",
    "fields",
    "include",
    "included",
    "ms_since",
    "setup",
    "timed",
    "to_json",
    "unbind",
    "utc_now",
]


def _normalize_level(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned.upper() if cleaned else None
    return value


def _normalize_format(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned.lower() if cleaned else None
    return value


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FI_LOG_", extra="forbid", frozen=True)

    level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None, BeforeValidator(_normalize_level)] = None
    """None: falls back to `FI_LOG_LEVEL`, then `"INFO"`."""
    format: Annotated[Format | None, BeforeValidator(_normalize_format)] = None
    """None: falls back to `FI_LOG_FORMAT`, then `setup`'s default."""


def _read_settings(env_prefix: str, environ: Mapping[str, str] | None) -> LogSettings:
    if environ is None:
        return LogSettings(_env_prefix=env_prefix)
    lowered = {k.lower(): v for k, v in environ.items()}
    prefix = env_prefix.lower()
    values: dict[str, object] = {}
    if f"{prefix}level" in lowered:
        values["level"] = lowered[f"{prefix}level"]
    if f"{prefix}format" in lowered:
        values["format"] = lowered[f"{prefix}format"]
    return LogSettings.model_validate(values)


def setup(*, env_prefix: str = "FI_LOG_", packages: Sequence[str] = (), default_format: Format | None = None, environ: Mapping[str, str] | None = None) -> None:
    """Configure this process: a framework's CLI calls it first, and each worker process as it starts. `fi_core`'s and
    `packages`' loggers log at the configured level; libraries log only warnings and up. Without `<PREFIX>FORMAT`, falls
    back to `FI_LOG_FORMAT`, else `default_format`, else text when stderr is a terminal and JSON otherwise. When
    `environ` is given, settings are read from it instead of `os.environ`. Bad settings raise after configuring the
    defaults, so that the error is logged like any other."""
    for package in ("fi_core", *packages):
        if package not in _included:
            _included.append(package)
    fallback: Format = default_format if default_format is not None else "text" if sys.stderr.isatty() else "json"
    try:
        settings = _read_settings(env_prefix, environ)
        base = _read_settings("FI_LOG_", environ) if env_prefix != "FI_LOG_" and (settings.level is None or settings.format is None) else None
    except ValidationError:
        _configure("INFO", fallback)
        raise
    level = settings.level if settings.level is not None else (base.level if base is not None and base.level is not None else "INFO")
    form = settings.format if settings.format is not None else (base.format if base is not None and base.format is not None else fallback)
    _configure(level, form)


def _configure(level: str, form: Format) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if form == "json" else TextFormatter())
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    logging.captureWarnings(True)  # noqa: FBT003 -- the stdlib's positional flag; library warnings become records
    for package in _included:
        logging.getLogger(package).setLevel(level)


def include(package: str) -> None:
    """Log `package`'s records at the configured level rather than warnings only, as a library's are: a model's or a
    job's package. A framework includes the same packages in each worker it starts."""
    if package not in _included:
        _included.append(package)
    logging.getLogger(package).setLevel(logging.getLogger(_included[0]).level)


def included() -> list[str]:
    """The packages `include` added, for a worker to include in its own process."""
    return list(_included)


def bind(**fields: object) -> None:
    """Add `fields` to every record this process logs from now on, in every thread: a run's id lives here, not in a
    context variable, which a new thread does not inherit. A framework binds the same fields in each worker it starts."""
    # process-wide, as the CLI runs one job per process
    _bound.update(fields)


def unbind(*keys: str) -> None:
    """Remove `keys` from process-wide bound fields (ignoring keys that are not bound)."""
    for key in keys:
        _bound.pop(key, None)


def clear_bound() -> None:
    """Remove every process-wide bound field."""
    _bound.clear()


def bound() -> dict[str, object]:
    """The fields `bind` added, and those of the current `fields` block, for a worker to bind in its own process."""
    return _bound | _fields.get({})


@contextmanager
def fields(**added: object) -> Generator[None]:
    """Add `added` to every record logged in the block, in this thread or task alone, as while one portfolio is
    decided."""
    token = _fields.set(_fields.get({}) | added)
    try:
        yield
    finally:
        _fields.reset(token)


@contextmanager
def timed(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: object) -> Generator[dict[str, object]]:
    """Log `event` when the block ends, with `fields`, any the block adds to the dict it gets, and `ms`. A block that
    raises logs nothing here: its exception tells that story."""
    start = time.perf_counter()
    yield fields
    logger.log(level, event, extra=fields | {"ms": ms_since(start)})


BRIEF_IDS = 3
"""How many of a long list `brief` shows."""


def brief(fields: Mapping[str, object]) -> dict[str, object]:
    """Fields for a record or a message: a long list of ids as its size and first few, since AKS splits long lines."""
    return {k: f"{len(v)} ids: {', '.join(map(str, v[:BRIEF_IDS]))}, ..." if isinstance(v, list | tuple) and len(v) > BRIEF_IDS else v for k, v in fields.items()}


def ms_since(start: float) -> float:
    """Milliseconds since a `time.perf_counter()` reading."""
    return round((time.perf_counter() - start) * 1000, 1)


def utc_now() -> datetime:
    """The clock that stamps a run's start, loads and finish, unless a test passes its own."""
    return datetime.now(UTC)


class JsonFormatter(logging.Formatter):
    @override
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            **_extras(record),
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if isinstance(record.exc_info, tuple) and (error := record.exc_info[1]) is not None:
            entry |= describe(error)
        return to_json(entry)


class TextFormatter(logging.Formatter):
    """For a person at a terminal: `HH:MM:SS LEVEL message key=value ...`, then the traceback as Python prints it. The
    fields are the record's own and its block's (`fields`); those `bind` adds, as the run id, are the same on every
    line, so they are left out, as is the logger's name."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    @override
    def formatMessage(self, record: logging.LogRecord) -> str:
        pairs = (_fields.get({}) | _own(record)).items()
        return super().formatMessage(record) + "".join(f" {key}={_text(value)}" for key, value in pairs)


def failure(logger: logging.Logger, message: str, error: BaseException) -> None:
    """Log what ended a run, once. An error with its own exit code (not ready, unavailable, invalid data, a partial
    publish) is an outcome a scheduler acts on: one WARNING line, `message: error`, with its notes. Anything else is a
    bug: ERROR, with its traceback."""
    if ExitCode.of(error) is not ExitCode.ERROR:
        logger.warning("; ".join([f"{message}: {error}", *getattr(error, "__notes__", [])]), stacklevel=2)
    else:
        logger.error(message, exc_info=error, stacklevel=2)


def describe(error: BaseException) -> dict[str, object]:
    """An exception as an agent needs it: what went wrong, the notes added on the way up, the exception at the bottom of
    the chain, the line in this package where it surfaced (even when a library raised it), and the full traceback."""
    chain = [error]
    while (cause := _cause(chain[-1])) is not None and cause not in chain:
        chain.append(cause)
    return {
        "error": _headline(error),
        "notes": [note for e in chain for note in getattr(e, "__notes__", [])],
        "root_cause": _headline(chain[-1]),
        "where": next((where for e in reversed(chain) if (where := _where(e)) is not None), None),
        "traceback": "".join(traceback.format_exception(error)),
    }


_JSON = TypeAdapter(object, config=ConfigDict(ser_json_inf_nan="null"))


def to_json(value: object) -> str:
    return _JSON.dump_json(value, fallback=_fallback).decode()


def _extras(record: logging.LogRecord) -> dict[str, object]:
    return _bound | _fields.get({}) | _own(record)


def _own(record: logging.LogRecord) -> dict[str, object]:
    """The fields a record was logged with, in `extra`."""
    return {key: value for key, value in vars(record).items() if key not in _STANDARD}


def _text(value: object) -> str:
    """A field's value on a text line: a word as itself, anything else as JSON, so a space never splits it."""
    return value if isinstance(value, str) and value and not any(c.isspace() or c in '="' for c in value) else to_json(value)


def _fallback(value: object) -> object:
    match value:
        case pd.DataFrame():
            out: object = f"<DataFrame {len(value)}x{len(value.columns)}>" if len(value) > _MAX_LOG_ROWS or len(value.columns) > _MAX_LOG_COLS else value.to_dict("records")
        case pd.Series():
            out = f"<Series len={len(value)}>" if len(value) > _MAX_LOG_ITEMS else value.to_dict()
        case pd.Index() | np.ndarray():
            out = f"<{type(value).__name__} shape={value.shape}>" if value.size > _MAX_LOG_ITEMS else value.tolist()
        case np.generic():
            out = value.tolist()
        case _:
            text = str(value)
            out = text if len(text) <= _MAX_FALLBACK_CHARS else f"{text[:_MAX_FALLBACK_CHARS]}..."
    return out


def _cause(error: BaseException) -> BaseException | None:
    return error.__cause__ or (None if error.__suppress_context__ else error.__context__)


def _headline(error: BaseException) -> str:
    kind = type(error)
    name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
    return f"{name}: {error}"


def _package_roots() -> list[Path]:
    roots: list[Path] = [_PACKAGE]
    for name in _included:
        if name == "fi_core":
            continue
        module = sys.modules.get(name)
        if module is None:
            continue
        module_file = getattr(module, "__file__", None)
        if isinstance(module_file, str):
            root = Path(module_file).resolve().parent
            if root not in roots:
                roots.append(root)
        elif (paths := getattr(module, "__path__", None)) is not None:
            for item in paths:
                if isinstance(item, str) and (root := Path(item).resolve()) not in roots:
                    roots.append(root)
    return roots


def _where(error: BaseException) -> str | None:
    """The deepest frame of `error` in `fi_core` or an `included()` package, as `pkg/module.py:line in function`."""
    roots = _package_roots()
    matched: list[tuple[traceback.FrameSummary, Path]] = []
    for frame in traceback.extract_tb(error.__traceback__):
        frame_path = Path(frame.filename).resolve()
        for root in roots:
            if frame_path.is_relative_to(root):
                matched.append((frame, root))
                break
    if not matched:
        return None
    last_frame, last_root = matched[-1]
    return f"{Path(last_frame.filename).resolve().relative_to(last_root.parent)}:{last_frame.lineno} in {last_frame.name}"
