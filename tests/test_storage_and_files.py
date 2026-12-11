"""`fi_core.storage.Root` on local disk, its Azure Data Lake guards without a network, and `fi_core.files`' source and
writers."""

import io
import json
import os
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
from openpyxl import load_workbook

from fi_core.data import Precision, Row, Zone, arrow_schema, conform
from fi_core.data.dataset import Http
from fi_core.data.table import Within
from fi_core.errors import InvalidData, NotReady
from fi_core.files import FileSource, ParquetDestination, ParquetTable, ParquetWriter, read_file, write_file
from fi_core.storage import Root, held

# Root


def test_write_bytes_is_atomic_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = Root.at(tmp_path) / "deep" / "a.bin"
    target.write_bytes(b"one")
    target.write_bytes(b"two")
    assert target.read_bytes() == b"two"
    assert [path.name for path in (tmp_path / "deep").iterdir()] == ["a.bin"]


def test_a_failed_write_keeps_the_old_file_and_no_temporary(tmp_path: Path) -> None:
    target = Root.at(tmp_path) / "a.parquet"
    target.write_bytes(b"old")
    with pytest.raises(pa.ArrowNotImplementedError, match="month_day_nano_interval"):
        target.write_arrow_table(pa.table({"a": pa.array([(1, 2, 3)], pa.month_day_nano_interval())}))
    assert target.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["a.parquet"]


def test_write_arrow_table_strips_pandas_metadata_and_keeps_the_rest(tmp_path: Path) -> None:
    table = pa.Table.from_pandas(pd.DataFrame({"a": [1, 2]}), preserve_index=False).replace_schema_metadata({b"pandas": b"{}", b"origin": b"contoso"})
    target = Root.at(tmp_path) / "a.parquet"
    target.write_arrow_table(table)
    read = target.read_arrow_table()
    assert read.schema.metadata == {b"origin": b"contoso"}
    assert read.equals(table.replace_schema_metadata(None))
    assert pq.ParquetFile(tmp_path / "a.parquet").metadata.row_group(0).column(0).compression == "ZSTD"


def test_children_is_dir_and_paths(tmp_path: Path) -> None:
    root = Root.at(tmp_path)
    (root / "b" / "x.txt").write_bytes(b"x")
    (root / "a.txt").write_bytes(b"a")
    assert [child.name for child in root.children()] == ["a.txt", "b"]
    assert root.is_dir()
    assert not (root / "a.txt").is_dir()
    assert (root / "a.txt").children() == []
    assert (root / "missing").children() == []
    assert (root / "b" / "x.txt").parent.location == (root / "b").location
    assert (root / "b").location.endswith("/b")


def test_delete_and_move(tmp_path: Path) -> None:
    root = Root.at(tmp_path)
    (root / "a.txt").write_bytes(b"a")
    (root / "a.txt").move_to(root / "b.txt")
    assert not (root / "a.txt").exists()
    (root / "b.txt").delete_file()
    assert not (root / "b.txt").exists()
    (root / "d").make_dir()
    (root / "d").delete_dir()
    assert root.children() == []


def test_a_held_lock_names_its_holder_and_is_gone_after_the_block(tmp_path: Path) -> None:
    lock = Root.at(tmp_path / "run" / "publish.lock")

    with held(lock):
        assert f"pid {os.getpid()}" in lock.read_bytes().decode()

    assert not lock.exists()


def test_a_second_holder_is_refused_naming_the_first_and_the_file_and_leaves_the_lock_held(tmp_path: Path) -> None:
    lock = Root.at(tmp_path / "publish.lock")

    with held(lock):
        with pytest.raises(FileExistsError, match=rf"is held by host .+, pid {os.getpid()}, since .+: check that process, and delete the file if it is gone") as refused, held(lock):
            pytest.fail("a held lock was taken twice")
        assert str(refused.value).startswith(lock.location)
        assert lock.exists()

    assert not lock.exists()


def test_a_lock_is_released_when_its_block_raises(tmp_path: Path) -> None:
    lock = Root.at(tmp_path / "publish.lock")

    with pytest.raises(LookupError), held(lock):
        raise LookupError

    assert not lock.exists()


def test_a_lock_on_a_root_without_exclusive_create_checks_then_writes(tmp_path: Path) -> None:
    lock = Root(pafs.SubTreeFileSystem(tmp_path.as_posix(), pafs.LocalFileSystem()), "runs/publish.lock", "abfs://contoso/runs/publish.lock")

    with held(lock):
        assert (tmp_path / "runs" / "publish.lock").read_text(encoding="utf-8").startswith("host ")
        with pytest.raises(FileExistsError, match=r"^abfs://contoso/runs/publish\.lock is held by host "), held(lock):
            pass

    assert not lock.exists()


@pytest.mark.parametrize("url", ["abfs://container@account/runs", "abfss://container@account/runs?credential_kind=cli"])
def test_an_adls_url_without_the_full_host_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match=r"CONTAINER@ACCOUNT\.dfs\.core\.windows\.net"):
        Root.at(url)


def test_an_adls_location_never_shows_its_query() -> None:
    root = Root.at("abfs://container@account.dfs.core.windows.net/runs?sig=SECRET&credential_kind=cli")
    assert root.location == "abfs://container@account.dfs.core.windows.net/runs"
    assert "SECRET" not in (root / "day" / "a.parquet").location
    assert root.path == "container/runs"


# FileSource and read_file


class Holding(Row):
    security_id: str
    quantity: int
    price: Annotated[Decimal, Precision(18, 6)]
    day: date


HOLDINGS = [{"security_id": "001234", "quantity": 5, "price": Decimal("0.100000"), "day": date(2026, 1, 2)}]


def holdings() -> pa.Table:
    table, _ = conform(pa.Table.from_pylist(HOLDINGS), Holding, name="holdings")
    return table


def test_csv_reads_every_value_as_text_and_an_empty_field_as_null(tmp_path: Path) -> None:
    (tmp_path / "h.csv").write_text("security_id,quantity,note\n001234,5,\n")
    table = FileSource(str(tmp_path)).fetch("h.csv", {})
    assert table.schema == pa.schema([("security_id", pa.string()), ("quantity", pa.string()), ("note", pa.string())])
    assert table.to_pylist() == [{"security_id": "001234", "quantity": "5", "note": None}]


def test_json_reads_numbers_with_a_point_as_exact_decimals(tmp_path: Path) -> None:
    (tmp_path / "h.json").write_text('[{"price": 0.1, "quantity": 5}]')
    (tmp_path / "h.jsonl").write_text('{"price": 0.1, "quantity": 5}\n\n{"price": 2.25, "quantity": 6}\n')
    source = FileSource(str(tmp_path))
    assert source.fetch("h.json", {}).to_pylist() == [{"price": Decimal("0.1"), "quantity": 5}]
    assert source.fetch("h.jsonl", {})["price"].to_pylist() == [Decimal("0.10"), Decimal("2.25")]


@pytest.mark.parametrize(("name", "text"), [("h.json", '[{"id": "A"}, {"id": "B", "rating": "AA"}]'), ("h.jsonl", '{"id": "A"}\n{"id": "B", "rating": "AA"}\n')])
def test_json_has_a_column_for_a_key_the_first_record_omits(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).write_text(text)
    assert FileSource(str(tmp_path)).fetch(name, {}).to_pylist() == [{"id": "A", "rating": None}, {"id": "B", "rating": "AA"}]


def test_json_reads_a_whole_number_beside_decimals_as_a_decimal_and_refuses_a_clash(tmp_path: Path) -> None:
    (tmp_path / "h.json").write_text('[{"price": 99}, {"price": 1.5}]')
    (tmp_path / "bad.json").write_text('[{"price": 1}, {"price": "x"}]')
    assert FileSource(str(tmp_path)).fetch("h.json", {})["price"].to_pylist() == [Decimal(99), Decimal("1.5")]
    with pytest.raises(InvalidData, match="field 'price' holds values of more than one type"):
        read_file(Root.at(tmp_path) / "bad.json")


def test_json_that_is_not_a_list_of_records_is_refused(tmp_path: Path) -> None:
    (tmp_path / "h.json").write_text('{"price": 0.1}')
    with pytest.raises(ValueError, match="is not a list of records"):
        read_file(Root.at(tmp_path) / "h.json")


def test_an_unknown_suffix_is_refused(tmp_path: Path) -> None:
    (tmp_path / "h.txt").write_text("x")
    with pytest.raises(ValueError, match=r"reads \.parquet, \.csv, \.json, \.jsonl"):
        read_file(Root.at(tmp_path) / "h.txt")


def test_parquet_reads_as_written_and_a_bind_fills_the_path(tmp_path: Path) -> None:
    write_file(Root.at(tmp_path) / "2026-01-02" / "h.parquet", holdings(), Holding)
    table = FileSource(str(tmp_path)).fetch("{as_of_date}/h.parquet", {"as_of_date": date(2026, 1, 2)})
    assert table.equals(holdings())


def test_an_absolute_path_ignores_the_root(tmp_path: Path) -> None:
    (tmp_path / "h.csv").write_text("a\n1\n")
    assert FileSource("elsewhere").fetch(str(tmp_path / "h.csv"), {}).num_rows == 1


def test_a_dated_file_that_has_not_landed_is_not_ready(tmp_path: Path) -> None:
    with pytest.raises(NotReady, match="has not landed: the file for 2026-01-02"):
        FileSource(str(tmp_path)).fetch("{as_of_date}/h.csv", {"as_of_date": date(2026, 1, 2)})


@pytest.mark.parametrize("query", ["{interval_start}/h.csv", "{start:%Y%m%d}-{end:%Y%m%d}.csv", "{interval_end}.csv"])
def test_a_file_dated_by_any_date_bind_that_has_not_landed_is_not_ready(tmp_path: Path, query: str) -> None:
    binds = {"interval_start": date(2026, 1, 1), "interval_end": date(2026, 1, 2), "start": date(2026, 1, 1), "end": date(2026, 1, 2)}
    with pytest.raises(NotReady, match="has not landed"):
        FileSource(str(tmp_path)).fetch(query, binds)


def test_a_missing_file_named_by_an_undated_bind_is_an_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FileSource(str(tmp_path)).fetch("{desk}/h.csv", {"desk": "rates"})


def test_a_missing_fixed_file_is_an_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FileSource(str(tmp_path)).fetch("h.csv", {"as_of_date": date(2026, 1, 2)})


def test_a_file_source_refuses_an_http_query(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="reads a path"):
        FileSource(str(tmp_path)).fetch(Http("https://api.contoso.com/holdings"), {})


def test_locate_keeps_the_root_query_and_adds_the_sign_in() -> None:
    source = FileSource("abfs://c@acct.dfs.core.windows.net/feeds?sig=SECRET", credential_kind="cli")
    root = source.locate("2026-01-02/h.csv")
    assert root.location == "abfs://c@acct.dfs.core.windows.net/feeds/2026-01-02/h.csv"
    assert root.path == "c/feeds/2026-01-02/h.csv"


def test_read_only_is_the_source_itself(tmp_path: Path) -> None:
    source = FileSource(str(tmp_path))
    with source.read_only() as read_only:
        assert read_only is source


# write_file


@pytest.mark.parametrize("suffix", [".parquet", ".csv", ".json", ".jsonl"])
def test_write_file_round_trips_through_conform(tmp_path: Path, suffix: str) -> None:
    target = Root.at(tmp_path) / f"h{suffix}"
    write_file(target, holdings(), Holding)
    again, dropped = conform(read_file(target), Holding, name="holdings")
    assert again.equals(holdings())
    assert dropped.empty


def test_json_writes_decimals_as_text(tmp_path: Path) -> None:
    write_file(Root.at(tmp_path) / "h.json", holdings(), Holding)
    assert json.loads((tmp_path / "h.json").read_text()) == [{"security_id": "001234", "quantity": 5, "price": "0.100000", "day": "2026-01-02"}]


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_json_refuses_a_number_json_cannot_carry(tmp_path: Path, suffix: str, value: float) -> None:
    class Measured(Row):
        value: float

    with pytest.raises(InvalidData, match="a value JSON cannot carry"):
        write_file(Root.at(tmp_path) / f"m{suffix}", pa.table({"value": [1.0, value]}), Measured)
    assert not (tmp_path / f"m{suffix}").exists()


def test_csv_writes_nulls_empty_and_booleans_lower_case(tmp_path: Path) -> None:
    class Flagged(Row):
        name: str | None
        flag: bool

    table, _ = conform(pa.table({"name": [None, "a"], "flag": [True, False]}), Flagged, name="flagged")
    write_file(Root.at(tmp_path) / "f.csv", table, Flagged)
    assert (tmp_path / "f.csv").read_text() == "name,flag\n,true\na,false\n"


def test_an_unknown_target_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="written as"):
        write_file(Root.at(tmp_path) / "h.txt", holdings(), Holding)


class Trade(Row):
    trade_id: str
    booked_at: Annotated[datetime, Zone("America/New_York")]
    settled_at: datetime


def test_excel_writes_each_instant_as_its_columns_wall_time(tmp_path: Path) -> None:
    instant = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
    table, _ = conform(pa.table({"trade_id": ["T1"], "booked_at": [instant], "settled_at": [instant]}), Trade, name="trades")
    write_file(Root.at(tmp_path) / "t.xlsx", table, Trade)
    sheet = load_workbook(io.BytesIO((tmp_path / "t.xlsx").read_bytes())).active
    assert sheet is not None
    assert [[cell.value for cell in line] for line in sheet.iter_rows()] == [
        ["trade_id", "booked_at", "settled_at"],
        ["T1", datetime(2026, 7, 1, 9, 30), datetime(2026, 7, 1, 13, 30)],  # noqa: DTZ001 -- Excel keeps wall time only
    ]
    assert table.schema == arrow_schema(Trade)


def test_root_edge_cases_and_cross_filesystem_move(tmp_path: Path) -> None:
    local_fs = pafs.LocalFileSystem()
    slash = Root(local_fs, "/", "/")
    assert slash.path == "/"
    assert slash.parent.path == "/"
    assert (slash / "var").path == "/var"

    win_root = Root(local_fs, "C:/", "C:/")
    assert win_root.parent.path == "C:/"
    assert (win_root / "data/").path == "C:/data"
    assert Root(local_fs, "C:/a.txt", "C:/a.txt").parent.path == "C:/"

    rel = Root(local_fs, "a.txt", "a.txt")
    assert rel.parent.path == "."
    assert rel.parent.location == "."

    root = Root.at(tmp_path)
    assert (root / "/sub/").path == (root / "sub").path

    sub_root = Root(pafs.SubTreeFileSystem(tmp_path.as_posix(), local_fs), "a.txt", "sub/a.txt")
    (root / "a.txt").write_bytes(b"x")
    with pytest.raises(ValueError, match="different filesystems"):
        (root / "a.txt").move_to(sub_root)


def test_held_lock_wait_and_ownership_protection(tmp_path: Path) -> None:
    lock = Root.at(tmp_path / "publish.lock")
    entered = threading.Event()
    released = threading.Event()

    def first_holder() -> None:
        with held(lock):
            entered.set()
            time.sleep(0.08)
        released.set()

    thread = threading.Thread(target=first_holder)
    thread.start()
    assert entered.wait(2)
    with held(lock, wait_s=2.0):
        assert released.is_set()
    thread.join(2)
    assert not lock.exists()

    # Ownership check: if someone replaced the lock file externally, finally does not delete the new holder's lock
    with held(lock):
        lock.write_bytes(b"host other, pid 99999, since 2026-01-01, token other")
    assert lock.exists()
    assert b"token other" in lock.read_bytes()


def test_file_source_safe_binds_utf8_bom_and_credential_kind_scope(tmp_path: Path) -> None:
    (tmp_path / "bom.csv").write_bytes(b"\xef\xbb\xbfsecurity_id,quantity\n001,5\n")
    (tmp_path / "bom.json").write_bytes(b'\xef\xbb\xbf[{"security_id": "001"}]')
    (tmp_path / "bom.jsonl").write_bytes(b'\xef\xbb\xbf{"security_id": "001"}\n')
    (tmp_path / "empty.csv").write_bytes(b"")
    (tmp_path / "bad.json").write_text("{not json")
    (tmp_path / "bad.jsonl").write_text("{not json\n")

    source = FileSource(str(tmp_path))
    assert source.fetch("bom.csv", {}).column_names == ["security_id", "quantity"]
    assert source.fetch("bom.json", {}).to_pylist() == [{"security_id": "001"}]
    assert source.fetch("bom.jsonl", {}).to_pylist() == [{"security_id": "001"}]
    for broken in ("empty.csv", "bad.json", "bad.jsonl"):
        with pytest.raises(InvalidData):
            source.fetch(broken, {})

    with pytest.raises(TypeError, match="is a list"):
        source.fetch("{ids}/h.csv", {"ids": ("A", "B")})
    with pytest.raises(LookupError, match=r"names \{missing\}"):
        source.fetch("{missing}/h.csv", {})

    (tmp_path / "2026-01-02T09-30-00+00-00.csv").write_text("a\n1\n")
    assert source.fetch("{ts}.csv", {"ts": datetime(2026, 1, 2, 9, 30, tzinfo=UTC)}).num_rows == 1

    # Non-ADLS file URLs must not get ?credential_kind=... appended
    non_adls = FileSource(credential_kind="cli").locate((tmp_path / "bom.csv").as_uri())
    assert non_adls.exists()


def test_parquet_table_null_lock_naive_tz_alignment_zero_rows_and_traversal(tmp_path: Path) -> None:
    class Event(Row):
        event_id: str
        at: Annotated[datetime, Zone("America/New_York")]
        note: str | None = None

    table = ParquetTable(Root.at(tmp_path) / "events.parquet", arrow_schema(Event), ("event_id",))
    empty_rows = arrow_schema(Event).empty_table()
    assert table.insert(empty_rows) == 0
    assert table.upsert(empty_rows) == 0
    assert table.insert_new(empty_rows) == 0
    assert table.delete() == 0
    assert not (tmp_path / "events.parquet").exists()

    # Reordered columns align cleanly before cast
    t1 = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
    reordered = pa.table({"note": pa.array([None, "hi"], pa.string()), "at": pa.array([t1, t1], pa.timestamp("us", tz="UTC")), "event_id": pa.array(["E1", "E2"], pa.string())})
    assert table.insert(reordered) == 2

    # locked(note=None) matches nulls
    null_rows = table.locked(note=None)
    assert null_rows["event_id"].to_pylist() == ["E1"]

    # Naive datetime refused against tz-aware timestamp
    naive = datetime(2026, 7, 1, 9, 30)  # noqa: DTZ001 -- testing rejection of naive datetime
    with pytest.raises(ValueError, match="naive"):
        table.locked(at=naive)
    with pytest.raises(ValueError, match="naive"):
        table.delete(within=Within("at", naive, t1))

    # Path traversal refused on ParquetWriter
    writer = ParquetWriter(Root.at(tmp_path))
    for bad in ("../evil", "sub/name", "sub\\name", "..", " "):
        with pytest.raises(ValueError, match="path separators"):
            writer.table(bad, Event)

    # ParquetDestination holds table lock across writing() and cleans up .locks
    dest = ParquetDestination(Root.at(tmp_path / "locked_dest"))
    with dest.writing() as w:
        w.table("events", Event, ("event_id",)).insert(reordered)
        w.commit()
    assert sorted(p.name for p in (tmp_path / "locked_dest").iterdir()) == ["events.parquet"]
