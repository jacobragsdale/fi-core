"""The termination log: a run's phase, written as it goes, so whatever ends the container, a scheduler knows whether it
may have written anything.

`Tracker` writes a `Status` at each phase, `started`, `loaded`, `publishing`, then `done` with an `ExitCode`, to
`JOB_STATUS_PATH`, else `/dev/termination-log` where it exists, else nowhere. Each write truncates the file and puts the
whole JSON in one `os.write`, since `/dev/termination-log` is a bind mount that a rename would not reach.

One rule: once `publishing` has been written, `side_effects` is `unknown` until the caller says what landed, so a run
that dies while publishing is never retried as if it had written nothing."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from fi_core.errors import ExitCode, Outcome

SCHEMA_VERSION = 2
STATUS_PATH_ENV = "JOB_STATUS_PATH"
TERMINATION_LOG = Path("/dev/termination-log")
MAX_BYTES = 2048
"""Half of Kubernetes's 4096-byte cap on a container's termination message."""

type Phase = Literal["started", "loaded", "publishing", "done"]
type SideEffects = Literal["none", "partial", "committed", "unknown"]


class Status(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = SCHEMA_VERSION
    framework: str
    job: str
    phase: Phase
    side_effects: SideEffects
    outcome: Outcome | None = None
    exit_code: int | None = None
    run_id: str | None = None
    partition: str | None = None
    summary: str = ""
    recover_cmd: str | None = None

    def to_json(self, *, max_bytes: int = MAX_BYTES) -> str:
        """Compact JSON, its `summary` cut short with `...` so the whole fits in `max_bytes` of UTF-8."""
        text = self.model_dump_json()
        if len(text.encode()) <= max_bytes:
            return text
        low, high, best = 0, len(self.summary), ""
        while low <= high:
            middle = (low + high) // 2
            candidate = f"{self.summary[:middle]}..." if middle else ""
            if len(self.model_copy(update={"summary": candidate}).model_dump_json().encode()) <= max_bytes:
                best, low = candidate, middle + 1
            else:
                high = middle - 1
        return self.model_copy(update={"summary": best}).model_dump_json()


def status_path(path: Path | None = None) -> Path | None:
    """Where a status goes: `path`, else `JOB_STATUS_PATH` (blank: nowhere), else `/dev/termination-log` if it exists."""
    if path is not None:
        return path
    if (configured := os.environ.get(STATUS_PATH_ENV)) is not None:
        return Path(configured.strip()) if configured.strip() else None
    return TERMINATION_LOG if TERMINATION_LOG.exists() else None


def write_status(status: Status, *, path: Path | None = None) -> bool:
    """`status` written whole in one `os.write` after truncating; False if there is nowhere to write it."""
    target = status_path(path)
    if target is None:
        return False
    encoded = (status.to_json() + "\n").encode()
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    except OSError:
        return False
    try:
        return os.write(fd, encoded) == len(encoded)
    except OSError:
        return False
    finally:
        os.close(fd)


def read_status(text: str) -> Status:
    return Status.model_validate_json(text)


@dataclass(eq=False)
class Tracker:
    """One invocation's status, written at each phase. `run_id` and `recover_cmd`, once known, stay in every later one."""

    framework: str
    job: str
    partition: str | None = None
    run_id: str | None = None
    recover_cmd: str | None = None
    path: Path | None = None
    """None: `status_path()` decides."""
    side_effects: SideEffects = "none"
    status: Status | None = field(default=None, init=False)
    """The last one written."""

    def start(self) -> Status:
        return self._write("started")

    def loaded(self, run_id: str | None = None) -> Status:
        if run_id is not None:
            self.run_id = run_id
        return self._write("loaded")

    def publishing(self) -> Status:
        if self.side_effects == "none":
            self.side_effects = "unknown"
        return self._write("publishing")

    def done(self, code: ExitCode, *, side_effects: SideEffects | None = None, summary: str = "", recover_cmd: str | None = None) -> Status:
        """Write `done`. `side_effects`, given, replaces what the tracker knows: say it only when you know what landed,
        such as `committed` after a publish. Left out, a failure while publishing reports `unknown`."""
        if side_effects is not None:
            self.side_effects = side_effects
        if recover_cmd is not None:
            self.recover_cmd = recover_cmd
        return self._write("done", code=code, summary=summary)

    def _write(self, phase: Phase, *, code: ExitCode | None = None, summary: str = "") -> Status:
        self.status = Status(
            framework=self.framework,
            job=self.job,
            phase=phase,
            side_effects=self.side_effects,
            outcome=None if code is None else code.outcome,
            exit_code=None if code is None else int(code),
            run_id=self.run_id,
            partition=self.partition,
            summary=summary,
            recover_cmd=self.recover_cmd,
        )
        write_status(self.status, path=self.path)
        return self.status
