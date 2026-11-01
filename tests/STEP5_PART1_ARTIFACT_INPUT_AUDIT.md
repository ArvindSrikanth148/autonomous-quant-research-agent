# Step 5 Part 1: Input Artifact and Temporary-Input Lifecycle Audit

Date: 2026-10-21

## Scope and architecture

This audit covers only the subprocess path from `Project1Adapter.execute_operation` through the JSON bridge in `vendor/project1_engine/src/project1_bridge.py`. The composable in-process integration in `src/quant_agent/adapters/project1_operations.py`, persistent output artifact policy, and Step 5 Parts 2 and 3 were not changed or started.

Project 1 remains responsible for the computations. Project 2 serializes tabular inputs to temporary Parquet artifacts or passes supported existing artifact paths to the allowlisted bridge. The adapter runs the configured Project 1 interpreter; the bridge loads the requested artifacts and routes only catalogued operations.

## Inspected implementation and prior coverage

- `src/quant_agent/adapters/project1_adapter.py`: `execute_operation` serializes DataFrames and Series into a `TemporaryDirectory`, accepts existing `.parquet`, `.csv`, and `.json` paths, creates the request JSON, invokes `_run_request`, and exits the temporary-directory context on success or exceptions.
- `vendor/project1_engine/src/project1_bridge.py`: `_load_artifact` reads Parquet, CSV, and JSON. `_load_series_artifact` reconstructs Series values and index levels from the adapter's Parquet format. `execute_catalogued_operation` invokes these loaders before calling the allowlisted operation.
- `tests/integration/test_project1_adapter.py`: already covered normalized DataFrame serialization with a mocked subprocess, cleanup of the normalized-input Parquet after success, adapter error handling, output descriptor loading, and output-Series MultiIndex reconstruction from a hand-built descriptor. It did not test the generic `execute_operation` input paths or cleanup after a generic bridge failure.
- `tests/integration/test_project1_bridge.py`: already ran a legacy evaluation and rejected an unsupported legacy operation using the configured Project 1 interpreter. It did not exercise generic DataFrame/Series artifact inputs.
- `tests/integration/test_project1_configured_dataset.py`: already covered the configured normalized-dataset bridge path, but not the generic tabular input contract.
- Step 4 audit files were inspected and preserved. No Step 4 tests or results were changed or rerun as part of this task.

## Changes and evidence

### Generic DataFrame and Series inputs

Added tests in `tests/integration/test_project1_adapter.py` that invoke the adapter's actual serialization code and the bridge's actual artifact loaders. The DataFrame case compares the entire Parquet-loaded DataFrame, including all four columns, three rows, values, timestamps, and dtypes. The Series case compares values and a two-level named MultiIndex.

The Series regression first failed: the index values survived, but `_load_series_artifact` reconstructed level names as transport names such as `__qa_series_index_0__`. This violated the adapter's stated index-preservation contract. With approval, the adapter now stores JSON-encoded index-level names in its temporary Parquet input, and the bridge validates and restores them when reconstructing the Series. Names outside the JSON scalar types supported by the bridge output descriptor are normalized to strings, matching the existing output descriptor convention. The Series value name is the registered input key, as required by the bridge's existing contract.

Real subprocess tests additionally invoke `alpha.future_returns` with (a) a DataFrame and (b) existing Parquet, CSV, and JSON files. They check the returned columns, four output rows, sorted symbols, prices, independently expected forward returns `110/100 - 1 = 0.1` and `180/200 - 1 = -0.1`, and missing terminal returns. The existing source files remain present after execution.

A real subprocess test invokes `costs.net_returns` with two named MultiIndex Series. It verifies the aligned output values `[0.005, 0.0175]` from gross returns `[0.01, 0.02]`, turnover `[0.5, 0.25]`, and cost rate `0.01`, plus exact index values and level names.

### Existing file paths and invalid inputs

Parameterized tests create Parquet, CSV, and JSON inputs. They verify that `execute_operation` sends each resolved source path unchanged as a string and that the bridge's actual `_load_artifact` reads it. Separate adapter validation tests verify a missing path raises `FileNotFoundError` with the missing-artifact message, and an `.xlsx` path raises `ValueError` naming the supported formats. Empty DataFrames/Series raise `ValueError`; a DataFrame with duplicate column names exercises the serialization error and raises `Project1AdapterError`. The bridge is not called for invalid values or paths.

### Temporary-input lifecycle

The tests observe the actual temporary directory and serialized file while each request is in progress, then assert both are absent after success and after failure. They also verify caller-owned source files still exist and have identical bytes.

There are two evidence levels:

- Mocked subprocess responses cover generic success and a structured bridge failure while using the real adapter request and cleanup code.
- Real subprocess wrappers allow the configured Project 1 bridge process to execute, observe the temporary Parquet file while it is available, and verify cleanup after both a real successful operation and a real unsupported-operation failure.

The tests write pytest-managed temporary inputs and outputs under `tmp_path`; they do not depend on pytest's user-level default temporary directory.

## Production change

- `src/quant_agent/adapters/project1_adapter.py` (production): store Series index-level names as temporary Parquet metadata.
- `vendor/project1_engine/src/project1_bridge.py` (production): read and validate that metadata and set the reconstructed Index or MultiIndex level names.
- Regression: `test_execute_operation_series_input_round_trips_values_and_multiindex` and `test_real_bridge_reconstructs_series_values_and_named_multiindex`.

No calculation code, registry, executor, plan validator, `project1_operations.py`, public operation IDs, or persistent output handling changed.

## Commands and observed results

- Initial focused run, before the test-harness correction and Series metadata fix: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part1-focused-tmp`  -  **24 passed, 2 failed** (26 total). One failure was a test-harness type mismatch (`Path` supplied to `_load_artifact`, which takes a string); the other exposed the named-MultiIndex defect.
- An intermediate run of the new real file-format cases had **27 passed, 4 failed** because the test expected `forward_return_1d`; source inspection confirmed the operation emits `future_return_1d`. A subsequent broad replacement also changed two legacy response expectations, producing **29 passed, 2 failed**. Those legacy expectations were restored. These were test expectation/edit errors, not production defects.
- Final focused run after adding empty/unserializable-input cases: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part1-focused-tmp`  -  **36 passed**.
- Final adapter and bridge integration group, including configured-dataset tests: `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py -q --tb=short --basetemp=tests/.pytest-step5-part1-integration-tmp`  -  **42 passed**.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part1-full-tmp`  -  **361 passed**.

Earlier runs before the final three input-validation cases were 33 focused / 39 integration / 358 full-suite passes; the results above supersede them.

The real Project 1 interpreter was available. The real subprocess tests were not skipped. The focused adapter file ran its mock-based and real-subprocess cases together; no tests were skipped in the final 36-test focused result.

## Remaining limits

- Series input reconstruction now preserves value data and index-level names for the tested named MultiIndex. It assigns the Series name from the input key, as the bridge previously did. Tests do not establish preservation of every pandas Index subclass (for example, `RangeIndex` identity), categorical index metadata, or arbitrary non-JSON-compatible index-name objects.
- CSV and JSON infer dtypes using pandas' corresponding readers; exact dtype equality is asserted for Parquet and exact values/columns are asserted for all three accepted formats.
- Temporary-input cleanup is tested. Persistent bridge output directory lifecycle and returned-output persistence belong to Part 2 and were not changed.
- This work validates transport and input lifecycle, not the numerical correctness of the Project 1 calculations beyond the simple expected output used to prove the bridge consumed the supplied data.
- Step 4 was not rerun. Step 5 Parts 2 and 3 were not started.
