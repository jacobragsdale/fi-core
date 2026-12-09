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
from typing import Literal, override

import numpy as np
import pandas as pd
from fi_job_contract.exit_codes import EXIT_ERROR
from pydantic import ConfigDict, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

_PACKAGE = Path(__file__).parent
_STANDARD = {*vars(logging.makeLogRecord({})), "message", "asctime"}  # LogRecord's own attributes, not `extra` fields
_bound: dict[str, object] = {}  # fields on every record this process logs, in every thread; see `bind`
_fields: ContextVar[dict[str, object]] = ContextVar("fi_core_log_fields")  # fields of the current block, in this thread or task; see `fields`
_included: list[str] = []  # packages whose loggers log at the configured level; see `include`


type Format = Literal["json", "text"]


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FI_LOG_", extra="forbid", frozen=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Format | None = None
    """None: `setup`'s default."""


def setup(*, env_prefix: str = "FI_LOG_", packages: Sequence[str] = (), default_format: Format | None = None) -> None:
    """Configure this process: a framework's CLI calls it first, and each worker process as it starts. `fi_core`'s and
    `packages`' loggers log at the configured level; libraries log only warnings and up. Without `<PREFIX>FORMAT`, the format is
    `default_format`, or with none, text when stderr is a terminal and JSON when it is not (a pipe, a container). Bad
    settings raise after configuring the defaults, so that the error is logged like any other."""
    for package in ("fi_core", *packages):
        if package not in _included:
            _included.append(package)
    fallback: Format = default_format if default_format is not None else "text" if sys.stderr.isatty() else "json"
    try:
        settings = LogSettings(_env_prefix=env_prefix)
    except ValidationError:
        _configure("INFO", fallback)
        raise
    _configure(settings.level, settings.format or fallback)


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
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            **_extras(record),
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
    if getattr(error, "exit_code", EXIT_ERROR) != EXIT_ERROR:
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
            return value.to_dict("records")
        case pd.Series():
            return value.to_dict()
        case pd.Index() | np.ndarray() | np.generic():
            return value.tolist()
        case _:
            return str(value)


def _cause(error: BaseException) -> BaseException | None:
    return error.__cause__ or (None if error.__suppress_context__ else error.__context__)


def _headline(error: BaseException) -> str:
    kind = type(error)
    name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
    return f"{name}: {error}"


def _where(error: BaseException) -> str | None:
    """The deepest frame of `error` in this package, as `fi_core/module.py:line in function`."""
    ours = [frame for frame in traceback.extract_tb(error.__traceback__) if Path(frame.filename).is_relative_to(_PACKAGE)]
    return f"{Path(ours[-1].filename).relative_to(_PACKAGE.parent)}:{ours[-1].lineno} in {ours[-1].name}" if ours else None
