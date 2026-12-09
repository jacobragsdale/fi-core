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
- **Errors pickle as themselves**, with their fields, and carry `fi_job_contract` exit codes.
- **Fail closed on secrets:** the manifest classifies variables with `fi_job_contract.env_secrets`; never widen it here.
- **Public-repo hygiene:** `contoso` placeholders in tests and docs; no internal names, people, credentials or paths.
- **Tests:** no mocks or patches; fakes and `tmp_path`. Warnings are errors, `xfail` is strict, order is random.

## Checks

```sh
uv run pre-commit run --all-files
uv run ty check
uv run lint-imports
uv run pytest
```
