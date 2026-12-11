# fi-core

The shared core of the Contoso fixed-income frameworks: typed rows over Arrow, datasets and their loader, sources,
storage, files, a write protocol, logging, and what a scheduler reads: exit codes, the termination log and the
deployment manifest. A framework (jobs, models) builds on it; fi-core
holds no job or model logic of its own.

## Install

```sh
uv add fi-core                 # core
uv add "fi-core[mssql]"        # mssql-python driver
uv add "fi-core[oracle]"       # python-oracledb driver
uv add "fi-core[excel]"        # .xlsx writing
uv add "fi-core[testing]"      # check_imports (grimp)
```

Python 3.14 or later.

## A row and its frame

```python
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from fi_core.data import MaxLength, Precision, Row, Zone, conform, frame


class Price(Row):
    security_id: Annotated[str, MaxLength(12)]
    price: Annotated[Decimal, Precision(18, 4)]
    side: Literal["bid", "ask"]
    booked_at: Annotated[datetime, Zone("America/New_York")]


table, dropped = conform(raw, Price, name="prices", key=("security_id",), on_invalid="drop", naive="in_zone")
prices = frame(table)  # one fixed pandas mapping, the same everywhere
```

`conform` casts each column with Arrow's safe cast, checks nulls, lengths, `Literal` membership and keys as vectorized
masks, runs pydantic only on columns that declare rules, and finds each failing row by bisection. `fail` raises
`InvalidData` naming the rows; `drop` returns them with their reasons.

## Modules

| Module | What it holds | I/O |
| --- | --- | --- |
| `fi_core.data` | `Row`, `conform`, `frame`, `Dataset`, `Provider`, `Source`, the `Table`/`Writer`/`Destination` protocol, `diff`/shadow | no |
| `fi_core.data.loader` | `Loader`, `load_all`, `Policy`, `Cache`: one retry loop, batching, read-only transactions | yes |
| `fi_core.data.layers` | `FolderLayer`, `SnapshotLayer`, `Patches` | yes |
| `fi_core.storage` | `Root`: local or ADLS paths, atomic writes | yes |
| `fi_core.files` | `FileSource`, `write_file`, `ParquetTable` | yes |
| `fi_core.errors`, `fi_core.meta` | failures and `ExitCode`; `Meta` (owner, SLA, runbook, schedules) and assets | no |
| `fi_core.environments` | the environments file, opening its sources and destinations, `variables` | yes |
| `fi_core.manifest` | `manifest.json`: `JobManifest`, `Manifest`, `scheduled` | yes |
| `fi_core.status` | the termination log: `Status`, `Tracker` | yes |
| `fi_core.logs`, `fi_core.testing` | logging, `check_imports` | yes |

Pure modules never import I/O modules or drivers: `uv run lint-imports` enforces it.

## Develop

```sh
uv sync --all-extras
uv run pre-commit run --all-files
uv run ty check
uv run lint-imports
uv run pytest
```
