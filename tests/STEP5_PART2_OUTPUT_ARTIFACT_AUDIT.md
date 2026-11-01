# Step 5 Part 2: Persistent Output Artifact Lifecycle Audit

Date: 2026-10-21

## Requirement and scope

The Part 1 audit explicitly deferred persistent bridge output artifact lifecycle and returned-output persistence to Part 2. This audit covers the subprocess path through `Project1Adapter.execute_operation` and `vendor/project1_engine/src/project1_bridge.py`: the bridge writes DataFrame and Series results to the requested output directory, returns JSON descriptors, and the adapter may return those descriptors or load them into pandas objects. Operation dispatch remains allowlisted by the bridge.

## Inspected implementation and existing coverage

- `src/quant_agent/adapters/project1_adapter.py` sends either the adapter's configured output directory or the call-specific `output_dir`. Input DataFrames and Series live in a request-scoped temporary directory. With `load_artifacts=True`, nested Parquet and Series descriptors are resolved and reconstructed after the bridge returns.
- `vendor/project1_engine/src/project1_bridge.py` writes DataFrame and Series results as Parquet under the requested output directory and returns descriptors. The output directory is distinct from the adapter's temporary input directory.
- Before this Part 2 change, tests covered bridge-side DataFrame serialization and adapter-side nested DataFrame/Series descriptor loading independently. The real adapter tests also covered loaded DataFrame and Series results but did not assert the persisted output file remained after input cleanup.

## Changes and evidence

Only `tests/integration/test_project1_adapter.py` changed in implementation/tests:

- Added a real subprocess test, parameterized over `load_artifacts=False` and `True`, using a two-row hand-computable price panel. It checks the adapter input Parquet has been removed after execution, the configured output directory and its Parquet artifact still exist, and the output has a `0.1` one-period return followed by a missing terminal return.
- In descriptor mode, the test confirms the returned descriptor points to the persisted Parquet file and independently reads the file to inspect values. In loaded mode, it confirms the adapter returned a DataFrame.
- Extended the existing real subprocess Series/MultiIndex test to confirm the Series output Parquet is present in the configured persistent output directory while the loaded Series still matches the independently expected values and index.

No production code, operation contracts, schemas, or calculation code changed. No failures or skips were observed in the final commands below.

## Commands and observed results

- `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part2-focused-tmp` — **38 passed**.
- `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_all_operations.py -q --tb=short --basetemp=tests/.pytest-step5-part2-integration-tmp` — **118 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part2-full-tmp` — **363 passed**.

The actual configured Project 1 subprocess ran for these tests; neither real-subprocess case was skipped. The targeted operation is a transport/output-persistence check, not a broad claim of numerical correctness for every Project 1 operation.

## Limitations and remaining work

- Tests use temporary output directories under pytest's `tmp_path`; they establish persistence beyond request-scoped input cleanup, not persistence across machine restarts or a process-independent retention guarantee.
- No artifact retention, garbage collection, collision stress, concurrent writer, disk-full, or permissions policy is defined or tested here.
- `load_artifacts=False` returns a path descriptor, so callers remain responsible for retaining the output directory and its files.
- Existing operation output contracts and formats are unchanged. Step 5 Part 3 has not started.

See `docs/STEP5_CHANGELOG.md`, Part 2, for the chronological change record.
