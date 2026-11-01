# Step 5 Part 3: Artifact Loading, End-to-End Behavior, and Regression Audit

Date: 2026-10-21

## Scope

This audit covers the authoritative Part 3 requirements: descriptor return behavior with `load_artifacts=False`; DataFrame and Series materialization with `load_artifacts=True`; recursive nested descriptor loading; clear failures for missing or malformed output artifacts; representative end-to-end adapter-to-Project-1-subprocess behavior; and regression coverage for existing contracts.

## Requirement-to-test matrix

| Requirement | Existing or updated test | Evidence type | Coverage and action |
|---|---|---|---|
| Return output descriptors when `load_artifacts=False`, with format, path, and persisted file correct | `test_real_bridge_output_artifact_persists_after_temporary_input_cleanup` in `tests/integration/test_project1_adapter.py` | Real subprocess | Verifies DataFrame descriptor format, rows, columns, exact path, file existence, and independently read output values. |
| Load DataFrame output with expected type, contents, columns, row count, and relevant dtypes | Same real subprocess test, strengthened in Part 3 | Real subprocess | Compares the complete output with a hand-built expected frame. Checks timestamp values and datetime dtype; checks exact dtypes for symbol, price, and return columns. Date resolution may be `us` or `ns` across Parquet/pandas versions. |
| Preserve Series values and MultiIndex, and persist its output artifact | `test_real_bridge_reconstructs_series_values_and_named_multiindex` | Real subprocess | Existing assertion compares the full expected Series, including name/index behavior under the operation contract; also verifies the output Parquet remains present. |
| Load nested mixed DataFrame and Series descriptors recursively, preserving ordinary result structures | `test_execute_operation_recursively_loads_nested_dataframe_and_series_artifacts` | Bridge-loader/local artifacts | A deeply nested dictionary/list contains both descriptor types and an ordinary dictionary/list. Exact frame and Series values, Series name, MultiIndex values, and level names are asserted. |
| Reject missing output files and unreadable Parquet with actionable errors | `test_execute_operation_rejects_missing_output_artifact`; `test_execute_operation_wraps_corrupt_output_parquet` | Mocked adapter response/local artifact | Verifies `Project1AdapterError` messages for both descriptor formats with absent files and for corrupt Parquet bytes. |
| Reject malformed recognized descriptors while preserving ordinary result dictionaries | `test_execute_operation_rejects_malformed_recognized_output_descriptor`; `test_execute_operation_preserves_ordinary_result_dictionaries` | Mocked adapter response | Four malformed cases (missing/non-string path for `parquet` and `series-parquet`) now raise; unknown-format dictionaries remain unchanged. |
| Exercise input serialization, allowlisted operation, output persistence/loading, and input cleanup | Part 1 tests plus Part 2 real DataFrame and Series tests, retained in `tests/integration/test_project1_adapter.py` | Real subprocess and mocked boundary tests | Representative deterministic DataFrame and Series cases execute the actual bridge. Existing tests cover supported input paths and cleanup after success/failure. |
| Preserve legacy evaluation and the 61-operation allowlist/dispatch | `tests/integration/test_project1_bridge.py`; `tests/test_project1_bridge_all_operations.py` | Real subprocess, bridge tests, and mocked dispatch | Related suite passes. Catalogue/dispatch evidence confirms routing and integrity, not numerical correctness of all 61 operations. |

## Findings and changes

The initial malformed-descriptor tests demonstrated that a dictionary with `format` equal to `parquet` or `series-parquet`, but with a missing or non-string `artifact_path`, was returned unchanged. The adapter's descriptor loader only entered the artifact path when `artifact_path` was already a string, so these recognized malformed descriptors bypassed validation.

With approval, `src/quant_agent/adapters/project1_adapter.py` now checks that recognized artifact descriptors contain a non-empty string `artifact_path` before resolving or loading it. It raises `Project1AdapterError` with an actionable invalid-descriptor message when that field is missing, empty, or the wrong type. Dictionaries with other formats continue through recursive handling unchanged.

The real-subprocess DataFrame persistence test now compares the complete output against independently constructed expected values. Parquet returned `datetime64[us]` while the pandas expected frame used `datetime64[ns]`; the test now accepts datetime resolutions while still asserting datetime dtype and exact dtypes for the other output columns. The bridge's output format and operation behavior were not changed.

Only these files changed:

- `tests/integration/test_project1_adapter.py`: malformed/missing/corrupt artifact tests, ordinary dictionary preservation test, and full DataFrame output assertions.
- `src/quant_agent/adapters/project1_adapter.py`: validate artifact paths on recognized descriptors.
- `tests/STEP5_PART3_ARTIFACT_LOADING_AUDIT.md`: this audit.
- `docs/STEP5_CHANGELOG.md`: Part 3 chronological record.

No Project 1 calculations, bridge implementation, operation IDs, descriptor format, or dispatch behavior changed.

## Failures and resolution

- The first test run failed before reaching artifact handling because `make_adapter()` constructs an adapter with `__new__` and the new tests had not set `output_dir`. This was a test-harness setup issue; the tests now set the required temporary output directory.
- Before the production fix, the malformed recognized descriptor cases failed as intended: the loader silently returned each malformed dictionary instead of raising. The smallest approved adapter-side validation change resolved all four cases.
- The first full adapter run after strengthening DataFrame comparison had **44 passed, 2 failed** because Parquet timestamp resolution was microseconds (`datetime64[us]`) instead of pandas' default nanoseconds (`datetime64[ns]`). The assertion now permits either datetime resolution while checking values, datetime type, and exact non-date dtypes.
- No unresolved test failures or skips remained in final verification.

## Commands and observed results

- Initial malformed/error-test command before adding the test adapter's `output_dir`: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part3-output-errors-tmp -k "missing_output_artifact or corrupt_output_parquet or malformed_recognized_output_descriptor or ordinary_result_dictionaries"` — **8 failed** due to missing test-harness setup; no artifact behavior was reached.
- Same focused command after harness correction and before the fix: **4 failed, 4 passed**. All four malformed recognized descriptors were silently returned; missing-file, corrupt-Parquet, and ordinary-dictionary checks passed.
- Same focused command after the approved adapter fix: **8 passed, 38 deselected**.
- First focused adapter run with full DataFrame comparison: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part3-focused-tmp` — **44 passed, 2 failed** due only to timestamp-unit mismatch described above.
- Final focused adapter run: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part3-focused-tmp` — **46 passed**.
- Related adapter, bridge, configured-dataset, and catalogue tests: `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_all_operations.py -q --tb=short --basetemp=tests/.pytest-step5-part3-integration-tmp` — **126 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part3-full-tmp` — **371 passed**.

The actual configured Project 1 subprocess cases ran and were not skipped. Mocked artifact error tests verify adapter response handling only; they are not evidence of Project 1 calculations. The `future_returns` example uses a hand-computable two-row panel and checks the one-period return `110/100 - 1` plus the terminal missing value. The catalogue tests establish operation catalogue/dispatch behavior, not numerical correctness for all 61 operations.

## Remaining limitations

- Error tests use mocked bridge responses and local temporary artifacts; they do not simulate operating-system disk-full or permission failures in a real subprocess.
- Long-term artifact retention, cleanup/garbage collection, concurrent writers, collision stress, and persistence across machine restarts remain outside the stated Part 3 requirements and are not established by these tests.
- Existing real-subprocess numerical checks cover representative operations only; passing catalogue dispatch tests must not be interpreted as numerical validation of every operation.
- Full suite passing is regression evidence, not a claim of production readiness.

See `docs/STEP5_CHANGELOG.md`, Part 3, for the chronological record.

## Final coverage follow-up

The follow-up request added malformed Series metadata cases and mixed nested artifact reconstruction. The bridge's `_json_safe` output contract always emits `index_columns` as a list, `index_names` as a list with one JSON-scalar name per index level, and the Series value column `__qa_series_value__`. The adapter already rejected missing/invalid index columns and a missing value column, but it accepted missing, non-list, invalid-value, and count-mismatched `index_names`; the latter could silently lose the original MultiIndex level names.

After approval, the adapter now requires `index_names` to be a list whose length matches `index_columns`, with each name `None` or a JSON scalar (`str`, `int`, `float`, or `bool`). Malformed metadata raises `Project1AdapterError`; valid single- and MultiIndex reconstruction remains covered by the existing Series descriptor test and the real-subprocess Series test. The same test file now checks a deeply nested mixed DataFrame/Series result and confirms ordinary dictionaries and lists are unchanged.

### Follow-up commands and observed results

- Initial Series validation run: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-series-tmp -k "series_artifact_descriptor"` — **3 failed, 5 passed, 45 deselected**. Missing, non-list, and mismatched index names were silently accepted.
- After the approved fix: same command — **9 passed, 45 deselected**.
- Series validation plus mixed nested artifacts: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-mixed-tmp -k "series_artifact_descriptor or recursively_loads_nested_dataframe_and_series_artifacts"` — **10 passed, 44 deselected**.
- Final adapter integration file: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-adapter-tmp` — **54 passed**.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-final-full-tmp` — **379 passed**.

No skips or unresolved failures were observed in final verification. The focused metadata and nested-artifact tests use local Parquet files and call the adapter loader directly; the retained valid Series subprocess test exercises actual bridge output. These checks establish descriptor reconstruction for the tested shapes, not every pandas index subclass or arbitrary Series metadata.
