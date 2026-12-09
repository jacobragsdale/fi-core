"""Failures with the exit code a scheduler acts on, from `fi_job_contract.exit_codes`. Pure: model and job code raise
`NotReady` or `InvalidData` from a `check` without importing any I/O.

Every class survives `pickle.loads(pickle.dumps(error))` with its fields, so an error raised in a worker process
crosses back as itself. A class with keyword fields keeps them through `__reduce__`."""

from typing import override

import pandas as pd
from fi_job_contract.exit_codes import EXIT_ERROR, EXIT_INVALID_DATA, EXIT_NOT_READY, EXIT_PARTIAL_PUBLISH, EXIT_UNAVAILABLE


class RunError(Exception):
    """A run that failed for a reason none of the classes below names."""

    exit_code: int = EXIT_ERROR


class NotReady(RunError):  # noqa: N818 -- named for what a scheduler does about it: wait and run again
    """The data is not there yet: a dataset was empty and may not be, a dated file has not landed, or a `check` says
    the feed is stale. Running again later may succeed."""

    exit_code: int = EXIT_NOT_READY


class Unavailable(RunError):  # noqa: N818 -- see NotReady
    """A source failed after its retries, or the load passed its deadline. Retrying the run may succeed."""

    exit_code: int = EXIT_UNAVAILABLE


class InvalidData(RunError, ValueError):  # noqa: N818 -- see NotReady
    """Rows failed validation, or a `check` raised `ValueError`. `failures` holds every failing row as text with its
    `reason`, where there are rows to blame; `reasons` holds each problem, one per entry."""

    exit_code: int = EXIT_INVALID_DATA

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

    exit_code: int = EXIT_PARTIAL_PUBLISH


class ContractError(AssertionError):
    """A model or job breaks a framework's contract, as a contract test finds it."""


def _rebuild(kind: type[InvalidData], message: str, failures: pd.DataFrame | None, reasons: tuple[str, ...]) -> InvalidData:
    return kind(message, failures=failures, reasons=reasons)
