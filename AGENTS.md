# Agent guide

`fi-core` is the shared core under the Contoso frameworks: rows, datasets, the loader, sources, storage, files and the
write protocol. Frameworks own jobs, models, ledgers, runs and CLIs; none of that belongs here.

## Rules to keep

- **Arrow is the contract.** `arrow_schema(Row)` is canonical; `frame(table)` is the one pandas mapping. Never add a
  second mapping or a flag that picks one.
- **One validation pipeline.** `conform` casts with Arrow (`safe=True`), checks nulls, `MaxLength`, `Literal` and keys
  as masks, runs a pydantic `TypeAdapter` only on columns that declare rules, and finds failing rows by bisection. Never
  validate row by row.
- **No silent conversion.** A value that would change is refused: float to `Decimal` (point at `decimal()`), a fraction
  into an int, a naive datetime without a `Zone`, an ambiguous or nonexistent local time.
- **One retry loop**, in `Loader._fetch`. Sources raise `Transient` (with `retry_after_s` where they know it); they never
  retry themselves. A retry never passes the load's deadline.
- **Scope-agnostic loading.** No hardcoded bind names beyond `portfolios`; frameworks pass their scope as binds.
- **Pure modules stay pure.** `fi_core`, `fi_core.data` and the modules `lint-imports` lists import no I/O module and
  no driver. `pyarrow.fs` and `pyarrow.parquet` are used only in `storage.py`, `files.py` and `data/layers.py` (ruff
  `banned-api`); call `pyarrow.compute` only through `fi_core._arrow`.
- **Errors pickle as themselves**, with their fields, and each carries its `ExitCode`. Exit code numbers never change:
  schedulers act on them.
- **One definition per concept.** Exit codes are `fi_core.errors`'; owner, SLA, runbook, schedules (`schedule_timezone`),
  run labels and assets (`Asset.table`, `Asset.output`, `Asset.file`, `Asset.http`) are `fi_core.meta`'s pydantic models;
  run parameters are `fi_core.params`'s; frame diffs and shadow routes use explicit `atol`/`rtol`; the manifest is
  `fi_core.manifest`'s; the termination log is `fi_core.status`'s; the environments file and `.env` loading
  (`load_env_file`) are `fi_core.environments`'s. Never add a second, plain copy of one for some other reader.
- **Fail closed on secrets:** `fi_core._vars.is_secret` calls a variable a secret unless its name or key shows it is
  safe. Only widen the safe lists with a reason; never weaken a sensitive indicator.
- **Secure MSSQL logins:** `fi_core.drivers._login` defaults to `Encrypt=yes` and `TrustServerCertificate=no`. Never
  change those defaults, and never let `options` override the target, a credential or TLS.
- **The termination log:** once `publishing` is written, `side_effects` stays `unknown` until the caller says what
  landed. `run_id` and `recover_cmd` stay in every later status.
- **Public-repo hygiene:** `contoso` placeholders in tests and docs; no internal names, people, credentials or paths.
- **Tests:** no mocks or patches; fakes and `tmp_path`. Warnings are errors, `xfail` is strict, order is random.

## Checks

```sh
uv run pre-commit run --all-files
uv run ty check
uv run lint-imports
uv run pytest
```
