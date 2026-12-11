"""Every failure carries the exit code a scheduler acts on, and crosses a process boundary as itself."""

import pickle

import pandas as pd
import pytest

from fi_core.data.source import TooManyRowsError, Transient
from fi_core.errors import ContractError, ExitCode, InvalidData, NotReady, PartialPublishError, RunError, SchemaError, Unavailable


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        (RunError, ExitCode.ERROR),
        (NotReady, ExitCode.NOT_READY),
        (Unavailable, ExitCode.UNAVAILABLE),
        (InvalidData, ExitCode.INVALID_DATA),
        (SchemaError, ExitCode.INVALID_DATA),
        (PartialPublishError, ExitCode.PARTIAL_PUBLISH),
        (Transient, ExitCode.UNAVAILABLE),
    ],
)
def test_each_failure_has_its_exit_code(kind: type[RunError], code: ExitCode) -> None:
    assert kind.exit_code is code
    assert ExitCode.of(kind("stop")) is code


def test_exit_codes_keep_their_numbers_and_name_their_outcomes() -> None:
    assert [(code.value, code.outcome) for code in ExitCode] == [
        (0, "ok"),
        (1, "error"),
        (2, "usage"),
        (3, "not_ready"),
        (4, "unavailable"),
        (5, "invalid_data"),
        (6, "partial_publish"),
        (7, "partial_rejected"),
    ]
    assert ExitCode.of(KeyError("x")) is ExitCode.ERROR


def test_invalid_data_is_a_value_error_and_a_contract_error_an_assertion() -> None:
    assert issubclass(InvalidData, ValueError)
    assert issubclass(ContractError, AssertionError)


def test_invalid_data_pickles_with_its_failures_and_reasons() -> None:
    failures = pd.DataFrame({"id": ["A"], "reason": ["items.id at id 'A': too long"]})
    error = SchemaError("items: 1 of 1 rows fail validation", failures=failures, reasons=("too long",))

    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own bytes

    assert type(copy) is SchemaError
    assert str(copy) == "items: 1 of 1 rows fail validation"
    assert copy.reasons == ("too long",)
    assert copy.failures is not None
    pd.testing.assert_frame_equal(copy.failures, failures)


@pytest.mark.parametrize(
    "error",
    [NotReady("prices have not landed"), Unavailable("db down"), PartialPublishError("2 of 3 published"), Transient("throttled", retry_after_s=7.5), TooManyRowsError("SELECT 1", 10)],
    ids=["not-ready", "unavailable", "partial", "transient", "too-many-rows"],
)
def test_every_failure_pickles_as_itself(error: Exception) -> None:
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own bytes

    assert type(copy) is type(error)
    assert str(copy) == str(error)
    assert vars(copy) == vars(error)


def test_transient_keeps_how_long_to_wait() -> None:
    assert Transient("throttled", retry_after_s=7.5).retry_after_s == 7.5
    assert Transient("dropped").retry_after_s is None


def test_notes_added_on_the_way_up_survive_a_pickle() -> None:
    error = InvalidData("bad prices", reasons=("x",))
    error.add_note("while loading dataset 'prices'")

    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own bytes

    assert copy.__notes__ == ["while loading dataset 'prices'"]
    assert copy.reasons == ("x",)


def test_exit_code_of_rejects_booleans_and_unknown_ints() -> None:
    class BoolFalseError(Exception):
        exit_code = False

    class BoolTrueError(Exception):
        exit_code = True

    class UnknownIntError(Exception):
        exit_code = 99

    class RawValidError(Exception):
        exit_code = 3

    class ExplicitEnumError(Exception):
        exit_code = ExitCode.USAGE

    assert ExitCode.of(BoolFalseError("x")) is ExitCode.ERROR
    assert ExitCode.of(BoolTrueError("x")) is ExitCode.ERROR
    assert ExitCode.of(UnknownIntError("x")) is ExitCode.ERROR
    assert ExitCode.of(RawValidError("x")) is ExitCode.NOT_READY
    assert ExitCode.of(ExplicitEnumError("x")) is ExitCode.USAGE
