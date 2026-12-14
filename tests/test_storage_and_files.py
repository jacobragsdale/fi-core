"""`fi_core.storage.Root` on local disk, its Azure Data Lake guards without a network, and `fi_core.files`' source and
writers."""

import csv
import io
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, override

import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
from openpyxl import Workbook

from fi_core.data import Precision, Row, Zone, arrow_schema, conform
from fi_core.data.dataset import FileQuery
from fi_core.data.table import Within
from fi_core.errors import InvalidData, NotReady
from fi_core.files import FileSource, ParquetDestination, ParquetTable, ParquetWriter, read_file, write_file
from fi_core.storage import Root, _normalize_path, _parent_of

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
    write_file(Root.at(tmp_path) / "2026-01-02" / "h.parquet", holdings())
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
    write_file(target, holdings())
    again, dropped = conform(read_file(target), Holding, name="holdings")
    assert again.equals(holdings())
    assert dropped.empty


def test_json_writes_decimals_as_text(tmp_path: Path) -> None:
    write_file(Root.at(tmp_path) / "h.json", holdings())
    assert json.loads((tmp_path / "h.json").read_text()) == [{"security_id": "001234", "quantity": 5, "price": "0.100000", "day": "2026-01-02"}]


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_json_refuses_a_number_json_cannot_carry(tmp_path: Path, suffix: str, value: float) -> None:
    class Measured(Row):
        value: float

    with pytest.raises(InvalidData, match="a value JSON cannot carry"):
        write_file(Root.at(tmp_path) / f"m{suffix}", pa.table({"value": [1.0, value]}))
    assert not (tmp_path / f"m{suffix}").exists()


def test_csv_writes_nulls_empty_and_booleans_lower_case(tmp_path: Path) -> None:
    class Flagged(Row):
        name: str | None
        flag: bool

    table, _ = conform(pa.table({"name": [None, "a"], "flag": [True, False]}), Flagged, name="flagged")
    write_file(Root.at(tmp_path) / "f.csv", table)
    assert (tmp_path / "f.csv").read_text() == "name,flag\n,true\na,false\n"


def test_an_unknown_target_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="written as"):
        write_file(Root.at(tmp_path) / "h.txt", holdings())


class Trade(Row):
    trade_id: str
    booked_at: Annotated[datetime, Zone("America/New_York")]
    settled_at: datetime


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

    # ParquetDestination writes only the tables it was given
    dest = ParquetDestination(Root.at(tmp_path / "locked_dest"))
    with dest.writing() as w:
        w.table("events", Event, ("event_id",)).insert(reordered)
        w.commit()
    assert sorted(p.name for p in (tmp_path / "locked_dest").iterdir()) == ["events.parquet"]


# 0.4.0: UNC paths, Azure Blob without a hierarchical namespace


@pytest.mark.parametrize(
    ("path", "parent", "normal"),
    [
        ("//server/share/dir/file.csv", "//server/share/dir", "//server/share/dir/file.csv"),
        ("//server/share/dir", "//server/share", "//server/share/dir"),
        ("//server/share", "//server/share", "//server/share"),
        ("//server/share/", "//server/share", "//server/share"),
        ("C:/data/x.csv", "C:/data", "C:/data/x.csv"),
        ("C:/", "C:/", "C:/"),
        ("/srv/x", "/srv", "/srv/x"),
    ],
)
def test_a_unc_share_is_a_root_that_nothing_climbs_above(path: str, parent: str, normal: str) -> None:
    assert (_parent_of(path), _normalize_path(path)) == (parent, normal)


def test_a_root_on_a_unc_share_names_its_files_and_stops_at_the_share() -> None:
    root = Root(pafs.LocalFileSystem(), "//server/share/dir/file.csv", "//server/share/dir/file.csv")
    assert (root.name, root.parent.path, root.parent.parent.path, root.parent.parent.parent.path) == ("file.csv", "//server/share/dir", "//server/share", "//server/share")
    share = root.parent.parent
    assert (share.name, (share / "other.csv").path) == ("", "//server/share/other.csv")


class NoRenames(pafs.FileSystemHandler):
    """Local disk that cannot rename, as Azure Blob Storage without the hierarchical namespace: its type names it."""

    def __init__(self, type_name: str) -> None:
        self.local = pafs.LocalFileSystem()
        self.kind: str = type_name
        self.moves = 0

    def get_type_name(self) -> str:
        return str(self.kind)  # the handler's base is untyped

    @override
    def __eq__(self, other: object) -> bool:
        return self is other

    @override
    def __ne__(self, other: object) -> bool:
        return self is not other

    __hash__ = object.__hash__

    def normalize_path(self, path: str) -> str:
        return path

    def get_file_info(self, paths: list[str]) -> list[pafs.FileInfo]:
        return self.local.get_file_info(paths)

    def get_file_info_selector(self, selector: pafs.FileSelector) -> list[pafs.FileInfo]:
        return self.local.get_file_info(selector)

    def create_dir(self, path: str, recursive: bool) -> None:  # noqa: FBT001 -- pyarrow's signature
        self.local.create_dir(path, recursive=recursive)

    def delete_dir(self, path: str) -> None:
        self.local.delete_dir(path)

    def delete_dir_contents(self, path: str, missing_dir_ok: bool = False) -> None:  # noqa: FBT001, FBT002 -- pyarrow's signature
        self.local.delete_dir_contents(path, missing_dir_ok=missing_dir_ok)

    def delete_root_dir_contents(self) -> None:
        msg = "not in a test"
        raise NotImplementedError(msg)

    def delete_file(self, path: str) -> None:
        self.local.delete_file(path)

    def move(self, src: str, dest: str) -> None:
        self.moves += 1
        msg = f"cannot rename {src} to {dest}: no hierarchical namespace"
        raise pa.ArrowNotImplementedError(msg)

    def copy_file(self, src: str, dest: str) -> None:
        self.local.copy_file(src, dest)

    def open_input_stream(self, path: str) -> pa.NativeFile:
        return self.local.open_input_stream(path)

    def open_input_file(self, path: str) -> pa.NativeFile:
        return self.local.open_input_file(path)

    def open_output_stream(self, path: str, metadata: dict[str, str] | None) -> pa.NativeFile:  # noqa: ARG002 -- pyarrow's signature
        return self.local.open_output_stream(path)

    def open_append_stream(self, path: str, metadata: dict[str, str] | None) -> pa.NativeFile:  # noqa: ARG002 -- pyarrow's signature
        return self.local.open_append_stream(path)


@pytest.mark.parametrize("type_name", ["abfs", "contoso"])
def test_a_filesystem_that_cannot_rename_refuses_to_write_and_removes_temporary_file(tmp_path: Path, type_name: str) -> None:
    root = Root(pafs.PyFileSystem(NoRenames(type_name)), tmp_path.as_posix(), "abfs://contoso@contoso.dfs.core.windows.net/runs")
    with pytest.raises(OSError, match="hierarchical namespace"):
        (root / "a.bin").write_bytes(b"one")
    assert list(tmp_path.iterdir()) == []


# 0.4.0: CSV written in Arrow, and FileQuery


def reference_csv(table: pa.Table) -> bytes:
    """What `write_file` wrote before it wrote in Arrow: `csv.writer` over each row's values as text."""

    def text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return value.isoformat() if isinstance(value, date) else str(value)

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(table.column_names)
    writer.writerows([text(value) for value in record.values()] for record in table.to_pylist())
    return out.getvalue().encode()


class Everything(Row):
    text: str | None
    flag: bool | None
    count: int | None
    ratio: float | None
    day: date | None
    at: datetime | None
    amount: Annotated[Decimal, Precision(18, 2)] | None
    tiny: Annotated[Decimal, Precision(18, 9)] | None
    kind: Literal["buy", "sell, short"] | None


def test_csv_is_written_in_arrow_byte_for_byte_as_csv_writer_wrote_it(tmp_path: Path) -> None:
    rows = {
        "text": ["plain", "a,b", 'say "hi"', "two\nlines", "cr\rhere", "", " pad ", "日本😀", None],
        "flag": [True, False, None, True, False, True, None, False, True],
        "count": [0, -1, 2**62, None, 7, 8, 9, 10, 11],
        "ratio": [0.1 + 0.2, 1e-7, 1e16, 2.0, None, 123456789.125, -0.0, 1.5, 3.25],
        "day": [date(1, 1, 1), date(2026, 12, 13), None, date(999, 5, 6), date(2026, 1, 2), date(2026, 1, 3), date(2026, 1, 4), date(2026, 1, 5), date(2026, 1, 6)],
        "at": [datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC), datetime(2026, 1, 2, 3, 4, 5, 7, tzinfo=UTC), None, datetime(1, 1, 1, tzinfo=UTC)] + [datetime(2026, 6, 1, 12, 0, 0, 123456, tzinfo=UTC)] * 5,
        "amount": [Decimal("1.50"), Decimal("-0.01"), Decimal(0), None] + [Decimal("12345678.90")] * 5,
        "tiny": [Decimal("0.000000001"), Decimal(0), None] + [Decimal("1.5")] * 6,
        "kind": ["buy", "sell, short", None] + ["buy"] * 6,
    }
    table, _ = conform(pa.table(rows), Everything, name="everything")
    write_file(Root.at(tmp_path) / "all.csv", table)
    assert (tmp_path / "all.csv").read_bytes() == reference_csv(table)

    lone = pa.table({"text": ["", None, "x", "a,b"]})
    write_file(Root.at(tmp_path) / "lone.csv", lone)
    assert (tmp_path / "lone.csv").read_bytes() == reference_csv(lone) == b'text\n""\n""\nx\n"a,b"\n'

    write_file(Root.at(tmp_path) / "none.csv", table.slice(0, 0))
    assert (tmp_path / "none.csv").read_bytes() == reference_csv(table.slice(0, 0))


def workbook(path: Path) -> None:
    book = Workbook()
    notes = book.active
    assert notes is not None
    notes.title = "Notes"
    notes.append(["exported by the desk"])
    sheet = book.create_sheet("Holdings")
    sheet.append(["report of 2026-12-01"])
    sheet.append([])
    sheet.append(["security_id", "quantity", "price", "active", "traded", "booked", "note"])
    sheet.append(["001234", 5, 1.25, True, datetime(2026, 12, 1, 9, 30), datetime(2026, 12, 1), None])  # noqa: DTZ001 -- Excel keeps no zone
    sheet.append(["A9", 7, 0.1, False, datetime(2026, 12, 1, 16, 0), datetime(2026, 11, 30), ""])  # noqa: DTZ001 -- Excel keeps no zone
    sheet.append([None] * 7)  # a formatted, empty row
    book.save(path)


class Sheeted(Row):
    security_id: str
    quantity: int
    price: Annotated[Decimal, Precision(18, 4)]
    active: bool
    traded: Annotated[datetime, Zone("America/New_York")]
    booked: date
    note: str | None


def test_a_workbook_reads_as_a_csv_does_every_cell_as_text(tmp_path: Path) -> None:
    workbook(tmp_path / "h.xlsx")
    source = FileSource(str(tmp_path))

    table = source.fetch(FileQuery("h.xlsx", sheet="Holdings", skip_rows=2), {})
    assert table.to_pylist() == [
        {"security_id": "001234", "quantity": "5", "price": "1.25", "active": "true", "traded": "2026-12-01T09:30:00", "booked": "2026-12-01", "note": None},
        {"security_id": "A9", "quantity": "7", "price": "0.1", "active": "false", "traded": "2026-12-01T16:00:00", "booked": "2026-11-30", "note": None},
    ]
    assert source.fetch(FileQuery("h.xlsx", sheet=1, skip_rows=2), {}).equals(table)
    typed, _ = conform(table, Sheeted, name="h", naive="in_zone")
    assert typed.column("price").to_pylist() == [Decimal("1.2500"), Decimal("0.1000")]  # exact, as the cell was written
    assert typed.column("traded").to_pylist()[0] == datetime(2026, 12, 1, 14, 30, tzinfo=UTC)

    first = source.fetch("h.xlsx", {})  # a plain path: the first sheet
    assert (first.column_names, first.num_rows) == (["exported by the desk"], 0)
    with pytest.raises(InvalidData, match=r"has no sheet 'Prices': its sheets are \['Notes', 'Holdings'\]"):
        source.fetch(FileQuery("h.xlsx", sheet="Prices"), {})
    with pytest.raises(InvalidData, match="has 2 sheet"):
        source.fetch(FileQuery("h.xlsx", sheet=2), {})
    with pytest.raises(InvalidData, match="columns without a header"):
        source.fetch(FileQuery("h.xlsx", sheet="Holdings", skip_rows=0), {})
    (tmp_path / "broken.xlsx").write_bytes(b"not a zip")
    with pytest.raises(InvalidData, match="could not read the workbook"):
        source.fetch("broken.xlsx", {})


def test_a_file_query_names_a_format_a_separator_an_encoding_and_rows_to_skip(tmp_path: Path) -> None:
    (tmp_path / "h.dat").write_bytes("generated 2026-12-01\nsecurity_id|name\n001|Société\n002|\n".encode("cp1252"))
    (tmp_path / "h.feed").write_text('[{"security_id": "001", "quantity": 1.50}]', encoding="utf-8")
    source = FileSource(str(tmp_path))

    table = source.fetch(FileQuery("h.dat", format="csv", sep="|", encoding="cp1252", skip_rows=1), {})
    assert table.to_pylist() == [{"security_id": "001", "name": "Société"}, {"security_id": "002", "name": None}]
    assert source.fetch(FileQuery("h.feed", format="json"), {}).to_pylist() == [{"security_id": "001", "quantity": Decimal("1.50")}]
    assert read_file(Root.at(tmp_path / "h.dat"), FileQuery("ignored", format="csv", sep="|", encoding="cp1252", skip_rows=1)).equals(table)
    with pytest.raises(ValueError, match="a FileQuery names the format of any other file"):
        source.fetch("h.dat", {})
    with pytest.raises(InvalidData, match="could not read CSV"):
        source.fetch(FileQuery("h.dat", format="csv", encoding="utf-8"), {})
