"""Failures, and the exit code a scheduler acts on for each. Pure: model and job code raise `NotReady` or
`InvalidData` from a `check` without importing any I/O.

`ExitCode` is the one list of exit codes every framework shares. A code's outcome is its name in lower case
(`ExitCode.NOT_READY.outcome` is `"not_ready"`); the numbers never change, since schedulers act on them.

Every class survives `pickle.loads(pickle.dumps(error))` with its fields, so an error raised in a worker process
crosses back as itself. A class with keyword fields keeps them through `__reduce__`."""

from enum import IntEnum
from typing import Literal, cast, override

import pandas as pd

type Outcome = Literal["ok", "error", "usage", "not_ready", "unavailable", "invalid_data", "partial_publish", "partial_rejected"]

__all__ = ["ContractError", "ExitCode", "InvalidData", "NotReady", "Outcome", "PartialPublishError", "RunError", "SchemaError", "Unavailable"]


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    """Anything unexpected: a bug, a config error, a crashed worker."""
    USAGE = 2
    """The command line was wrong."""
    NOT_READY = 3
    """The data is not there yet; run again later."""
    UNAVAILABLE = 4
    """A source failed after its retries; retry the run."""
    INVALID_DATA = 5
    """Rows or a check failed; nothing was written."""
    PARTIAL_PUBLISH = 6
    """A write failed after an earlier one landed; resume, don't rerun."""
    PARTIAL_REJECTED = 7
    """Some of the work was rejected and the rest delivered."""

    @property
    def outcome(self) -> Outcome:
        return cast("Outcome", self.name.lower())

    @classmethod
    def of(cls, error: BaseException) -> ExitCode:
        """The code a run that raised `error` exits with: its own `exit_code`, else `ERROR`."""
        code = getattr(error, "exit_code", None)
        if isinstance(code, cls):
            return code
        if isinstance(code, int) and not isinstance(code, bool) and code in cls._value2member_map_:
            return cls(code)
        return cls.ERROR


class RunError(Exception):
    """A run that failed for a reason none of the classes below names."""

    exit_code: ExitCode = ExitCode.ERROR


class NotReady(RunError):  # noqa: N818 -- named for what a scheduler does about it: wait and run again
    """The data is not there yet: a dataset was empty and may not be, a dated file has not landed, or a `check` says
    the feed is stale. Running again later may succeed."""

    exit_code: ExitCode = ExitCode.NOT_READY


class Unavailable(RunError):  # noqa: N818 -- see NotReady
    """A source failed after its retries, or the load passed its deadline. Retrying the run may succeed."""

    exit_code: ExitCode = ExitCode.UNAVAILABLE


class InvalidData(RunError, ValueError):  # noqa: N818 -- see NotReady
    """Rows failed validation, or a `check` raised `ValueError`. `failures` holds every failing row as text with its
    `reason`, where there are rows to blame; `reasons` holds each problem, one per entry."""

    exit_code: ExitCode = ExitCode.INVALID_DATA

    def __init__(self, message: str, *, failures: pd.DataFrame | None = None, reasons: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.failures = failures
        self.reasons = reasons

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return (_rebuild, (type(self), str(self), self.failures, self.reasons), vars(self))  # the state keeps notes


class SchemaError(InvalidData):
    """The shape is wrong, whatever the values: a column missing, one the row does not declare, or a type that cannot
    convert. It fails a load whatever `on_invalid` says."""


class PartialPublishError(RunError):
    """A publish failed after an earlier write had already landed. Recover by resuming, not by re-running blind."""

    exit_code: ExitCode = ExitCode.PARTIAL_PUBLISH


class ContractError(AssertionError):
    """A model or job breaks a framework's contract, as a contract test finds it."""


def _rebuild(kind: type[InvalidData], message: str, failures: pd.DataFrame | None, reasons: tuple[str, ...]) -> InvalidData:
    return kind(message, failures=failures, reasons=reasons)
