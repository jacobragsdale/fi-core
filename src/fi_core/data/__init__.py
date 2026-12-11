"""The pure data vocabulary: rows, datasets and the write protocol, importable by model and job code. Nothing here
opens a file, a connection or a client: the loader is `fi_core.data.loader`, the layers `fi_core.data.layers`."""

from fi_core.data.dataset import Cursor, Dataset, Empty, FetchContext, FetchFn, Http, NextLink, Provider, TablePart, describe, sql_binds
from fi_core.data.graph import AS_OF, ScopeBind, compute, scope
from fi_core.data.row import Column, Row, RowError, arrow_schema, columns, conform, convert_column, decimal, empty, empty_table, frame, schema_with_key, to_models
from fi_core.data.schema import Agg, Aggregate, Format, FormatKind, Id, MaxLength, Precision, RunId, Step, UtcDatetime, Zone
from fi_core.data.shadow import ShadowReport, ShadowRoute
from fi_core.data.source import Bind, Columns, Source, SourceConfig, TooManyRowsError, Transient
from fi_core.data.table import DestColumn, Destination, Table, TableSpec, Within, Writer, check_table, check_values, quoted

__all__ = [
    "AS_OF",
    "Agg",
    "Aggregate",
    "Bind",
    "Column",
    "Columns",
    "Cursor",
    "Dataset",
    "DestColumn",
    "Destination",
    "Empty",
    "FetchContext",
    "FetchFn",
    "Format",
    "FormatKind",
    "Http",
    "Id",
    "MaxLength",
    "NextLink",
    "Precision",
    "Provider",
    "Row",
    "RowError",
    "RunId",
    "ScopeBind",
    "ShadowReport",
    "ShadowRoute",
    "Source",
    "SourceConfig",
    "Step",
    "Table",
    "TablePart",
    "TableSpec",
    "TooManyRowsError",
    "Transient",
    "UtcDatetime",
    "Within",
    "Writer",
    "Zone",
    "arrow_schema",
    "check_table",
    "check_values",
    "columns",
    "compute",
    "conform",
    "convert_column",
    "decimal",
    "describe",
    "empty",
    "empty_table",
    "frame",
    "quoted",
    "schema_with_key",
    "scope",
    "sql_binds",
    "to_models",
]
