"""Files under a root that is a local path or a URL, read and written through `pyarrow.fs`, so a root moves from local
disk to NFS, Azure Files or Azure Data Lake by changing its setting alone. `Root` moves bytes and Arrow tables; a frame
is `fi_core.data.frame(table)`. A write goes to a temporary name and is renamed into place, so a reader never sees half
a file; the root's filesystem must support renames, as local disk, SMB and NFS mounts, and Data Lake with a
hierarchical namespace do.

Azure Data Lake Storage Gen2 is named by its account's full host, `abfs://container@account.dfs.core.windows.net/runs`
(or `abfss://`): pyarrow reads `abfs://container@account/runs` as the account `container` and the path `account/runs`,
so a host without a dot is refused. Its sign-in is pyarrow's: an account key or SAS token in the URL's query, or
`?credential_kind=cli` on a desktop, which signs in as `az login` did, and `?credential_kind=workload_identity` in an
AKS pod. Name one of those rather than leave pyarrow's default chain, which on an Azure-hosted desktop, as a Citrix
VDI, asks the VM's managed identity first. The query never appears in a location, a log or a message, since it may
hold a secret. A container's root is never created: a role scoped to the container cannot, so it must exist."""

import logging
import math
import os
import random
import re
import socket
import time
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

COMPRESSION = "zstd"
"""How every Parquet file is compressed. A reader needs no setting: each file records its codec."""
COMPRESSION_LEVEL = 1

__all__ = ["COMPRESSION", "COMPRESSION_LEVEL", "Root", "held"]

_WINDOWS_ROOT = re.compile(r"^[A-Za-z]:/+$")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:$")


def _normalize_path(path: str) -> str:
    if path == "/":
        return "/"
    if _WINDOWS_ROOT.fullmatch(path):
        return f"{path[0]}:/"
    return path.rstrip("/")


def _parent_of(raw: str) -> str:
    if raw == "/":
        return "/"
    if _WINDOWS_ROOT.fullmatch(raw) or _WINDOWS_DRIVE.fullmatch(raw):
        return f"{raw[0]}:/"
    head, sep, _ = raw.rstrip("/").rpartition("/")
    if not sep:
        return "."
    if not head:
        return "/"
    if _WINDOWS_DRIVE.fullmatch(head):
        return f"{head}/"
    return head


@dataclass(frozen=True)
class Root:
    fs: pafs.FileSystem
    path: str  # the root inside `fs`, `/`-separated, without a trailing `/` except `/` or `C:/`
    location: str  # as configured, without a URL's query, for messages

    @classmethod
    def at(cls, location: str | Path) -> Root:
        """A path, relative to the working directory or absolute, or a URL such as
        `abfs://container@account.dfs.core.windows.net/runs?credential_kind=cli`."""
        text = str(location)
        if "://" in text:
            _check_azure(text)
            fs, path = pafs.FileSystem.from_uri(text)
            return cls(fs, _normalize_path(path), text.split("?", 1)[0])
        # pyarrow takes absolute paths only, with `/` on Windows too
        return cls(pafs.LocalFileSystem(), _normalize_path(Path(location).resolve().as_posix()), text)

    def __truediv__(self, name: str) -> Root:
        part = name.strip("/")
        if not part:
            return self
        joined_path = f"/{part}" if self.path == "/" else (part if not self.path else f"{self.path.rstrip('/')}/{part}")
        joined_loc = f"/{part}" if self.location == "/" else (part if not self.location else f"{self.location.rstrip('/')}/{part}")
        return Root(self.fs, joined_path, joined_loc)

    @property
    def name(self) -> str:
        if self.path == "/" or _WINDOWS_ROOT.fullmatch(self.path):
            return ""
        return self.path.rsplit("/", 1)[-1]

    @property
    def parent(self) -> Root:
        return Root(self.fs, _parent_of(self.path), _parent_of(self.location))

    def exists(self) -> bool:
        return bool(self.fs.get_file_info(self.path).type != pafs.FileType.NotFound)

    def is_dir(self) -> bool:
        return bool(self.fs.get_file_info(self.path).type == pafs.FileType.Directory)

    def children(self) -> list[Root]:
        """What the root holds, files and directories, by name."""
        if not self.is_dir():
            return []
        return sorted((self / info.base_name for info in self.fs.get_file_info(pafs.FileSelector(self.path))), key=lambda root: root.name)

    def read_bytes(self) -> bytes:
        with self.fs.open_input_stream(self.path) as stream:
            return bytes(stream.read())

    def write_bytes(self, data: bytes) -> None:
        with _replacing(self) as temporary, self.fs.open_output_stream(temporary.path) as stream:
            stream.write(data)

    def read_arrow_table(self, *, filters: Sequence[tuple[str, str, object]] | None = None) -> pa.Table:
        """A Parquet file as Arrow, as written: a frame comes from `fi_core.data.frame(table)`, a row's table from
        `conform`. Optional `filters` (PyArrow Parquet predicate tuples) push down row filtering and row-group pruning."""
        table: pa.Table = pq.read_table(self.path, filesystem=self.fs, filters=list(filters)) if filters is not None else pq.read_table(self.path, filesystem=self.fs)
        return table

    def write_arrow_table(self, table: pa.Table, *, compression: str = COMPRESSION, compression_level: int = COMPRESSION_LEVEL, row_group_size: int | None = None) -> None:
        """`table` as Parquet, atomically, without pandas' metadata: the schema is the contract, so a file reads back to
        the same table whoever wrote it. Zstandard at its lowest level is a few times smaller than snappy for a run's
        tables, at little more CPU."""
        metadata = {key: value for key, value in (table.schema.metadata or {}).items() if key != b"pandas"}
        with _replacing(self) as temporary, self.fs.open_output_stream(temporary.path) as stream:
            pq.write_table(table.replace_schema_metadata(metadata or None), stream, compression=compression, compression_level=compression_level, row_group_size=row_group_size)

    def delete_file(self) -> None:
        self.fs.delete_file(self.path)

    def make_dir(self) -> None:
        if _is_azure(self.fs) and "/" not in self.path.strip("/"):
            # a container's root: creating it asks to create the container, which a role scoped to it may not do
            if not self.exists():
                msg = f"{self.location}: the container is not there, and fi-core never creates one: create it, or correct the URL"
                raise FileNotFoundError(msg)
            return
        self.fs.create_dir(self.path, recursive=True)

    def delete_dir(self) -> None:
        self.fs.delete_dir(self.path)

    def move_to(self, other: Root) -> None:
        if self.fs is not other.fs and self.fs != other.fs:
            msg = f"cannot move {self.location} ({self.fs.type_name}) to {other.location} ({other.fs.type_name}): different filesystems"
            raise ValueError(msg)
        self.fs.move(self.path, other.path)


@contextmanager
def held(lock: Root, *, wait_s: float = 0.0) -> Generator[None]:
    """Hold the file `lock` for the block, so one process at a time does what it guards, as publishing a run; it is
    deleted when the block ends, however it ends. The file names its holder: host, pid, start time and unique token.
    While another holds it, wait up to `wait_s` seconds (default `0.0`, fail immediately) before raising
    `FileExistsError` naming that holder and the file.

    On a local or mounted path the file is created exclusively (`O_EXCL`, which SMB and NFSv3+ honour), so two
    processes can never both hold it. A URL root has no exclusive create through `pyarrow.fs`: there the lock checks
    that the file is absent and then writes it, which narrows a race between two processes and does not close it.

    A lock left by a process that died without unwinding (SIGKILL, out of memory) is not broken here, since no host can
    tell whether a process on another is alive: a person checks and deletes the file."""
    if isinstance(wait_s, bool) or not math.isfinite(wait_s) or wait_s < 0:
        msg = f"wait_s must be finite and >= 0, got {wait_s!r}"
        raise ValueError(msg)
    lock.parent.make_dir()
    token = uuid.uuid4().hex
    holder = f"host {socket.gethostname()}, pid {os.getpid()}, since {datetime.now(UTC).isoformat(timespec='seconds')}, token {token}"
    deadline = time.monotonic() + wait_s if wait_s > 0 else None
    while True:
        try:
            _create(lock, holder)
            break
        except FileExistsError:
            if deadline is None or (remaining := deadline - time.monotonic()) <= 0:
                msg = f"{lock.location} is held by {_holder(lock)}: check that process, and delete the file if it is gone"
                raise FileExistsError(msg) from None
            time.sleep(min(remaining, random.uniform(0.01, 0.05)))  # noqa: S311 -- jitter for lock retry, not cryptographic
    try:
        yield
    finally:
        _release(lock, holder)


def _release(lock: Root, holder: str) -> None:
    try:
        current = lock.read_bytes().decode(errors="replace").strip()
    except FileNotFoundError:
        return
    except OSError:
        log.warning("could not verify ownership of lock %s before releasing", lock.location, exc_info=True)
        return
    if current != holder:
        log.warning("not releasing lock %s: ownership changed to %s", lock.location, current)
        return
    try:
        lock.delete_file()
    except FileNotFoundError:
        return
    except OSError:
        log.warning("could not release lock %s", lock.location, exc_info=True)


def _create(lock: Root, holder: str) -> None:
    """Create `lock` holding `holder`, or raise `FileExistsError`: exclusively on a local or mounted path."""
    if isinstance(lock.fs, pafs.LocalFileSystem):
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        fd = os.open(lock.path, flags, 0o644)
        try:
            data = holder.encode()
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += os.write(fd, view[written:])
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            with suppress(OSError):
                Path(lock.path).unlink()
            raise
        os.close(fd)
        return
    if lock.exists():
        raise FileExistsError(lock.location)
    lock.write_bytes(holder.encode())


def _holder(lock: Root) -> str:
    """Who holds `lock`, as its file says, as far as it can be read. A second process can arrive between `O_EXCL`
    creation and the holder write, so an empty file gets a brief retry."""
    for _ in range(5):
        try:
            if text := lock.read_bytes().decode(errors="replace").strip():
                return text
        except OSError:
            return "an unknown process"
        time.sleep(0.01)
    return "an unknown process"


@contextmanager
def _replacing(target: Root) -> Generator[Root]:
    """A temporary name beside `target`, renamed onto it when the block succeeds and deleted when it fails."""
    temporary = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    target.parent.make_dir()
    try:
        yield temporary
        try:
            temporary.move_to(target)
        except pa.ArrowNotImplementedError as error:  # as on a Data Lake account without the hierarchical namespace
            msg = (
                f"could not rename {temporary.location} onto {target.location}: an atomic write renames into place, which Azure Data Lake"
                " supports only with the hierarchical namespace: use an ADLS Gen2 account with it on"
            )
            raise OSError(msg) from error
    except BaseException:
        try:
            if temporary.exists():
                temporary.fs.delete_file(temporary.path)
        except Exception:  # logged: the error that ended the write is the one to raise
            log.warning("could not delete the temporary file %s", temporary.location, exc_info=True)
        raise


_AZURE_SCHEMES = ("abfs://", "abfss://")


def _check_azure(url: str) -> None:
    """Refuse an Azure Data Lake URL whose host is not the account's full host, which pyarrow would read backwards."""
    if not url.lower().startswith(_AZURE_SCHEMES):
        return
    authority = url.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0]
    host = authority.rpartition("@")[2]
    if "." not in host and ":" not in host:
        scheme = url.split("://", 1)[0]
        msg = (
            f"{scheme}:// URL with the host {host!r}: name the account by its full host, as {scheme}://CONTAINER@ACCOUNT.dfs.core.windows.net/PATH,"
            " since pyarrow reads a host without a dot as a container, and what comes before the @ as the account"
        )
        raise ValueError(msg)


def _is_azure(fs: pafs.FileSystem) -> bool:
    azure = getattr(pafs, "AzureFileSystem", None)
    return azure is not None and isinstance(fs, azure)
