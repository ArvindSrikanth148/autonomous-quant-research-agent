# Step 5 Changelog

## Test suite consolidation and migration verification (2026-10-31)

- Grouped 19 related unit-test files into six responsibility-based modules covering domain schemas, research state/records, plan generation/validation, market features/portfolio, statistical inference, and data/robustness/falsification. Moved deterministic cross-component workflows into `tests/e2e/`; renamed the root bridge catalogue test while keeping it root-level because its vendored-engine discovery is location-relative.
- Test file count decreased from **46 to 33**. Original and final inventories each contain **403 test functions** and **620 collected node IDs**, including **247 parameterized instances**. `tests/TEST_MIGRATION_MATRIX.csv` maps every original case to an exact final node ID; collection sets matched exactly. No behavioral test was removed as redundant.
- Updated README commands and historical documentation references to the consolidated paths. Added `docs/TEST_SUITE_MIGRATION.md` with migration rationale, counts, coverage limits, and verification results.

### Verification

- Individual consolidated files: **16, 41, 11, 84, 11, and 21 passed**, respectively; after final formatting/import cleanup, affected individual modules passed again (**11, 41, and 84 passed**).
- Unit: **354 passed, 4 warnings**. Integration: **175 passed, 6 skipped, 5 warnings**. End-to-end: **11 passed**. Root bridge catalogue: **74 passed**.
- Final full run: `.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=tests/.pytest-consolidated-final2-full-tmp` — **614 passed, 6 skipped, 9 warnings**. The earlier full run after migration had the same result.
- Coverage: **78% statements** (4,819 statements; 1,070 missed). Original coverage was not instrumented, so a before/after percentage comparison is unavailable.
- The six consolidated modules pass full Ruff, Ruff import-order checks, and `ruff format --check`; `ruff check --select F src tests` passes repository-wide. Full repository Ruff reports 352 findings outside the consolidated modules. Configured schema mypy checks and `pip check` pass.

## Final Phase 6 recovery and release-readiness closure (2026-10-31)

- Recovery now records an interrupted running experiment as `uncertain`, retains the inconclusive evidence, stops the session, and consumes the already reserved budget. Recovery resolution is append-only and does not rewrite the experiment. Repeating the same prepared request does not dispatch the uncertain handler again.
- Added a subprocess termination test that uses `os._exit` after a fake handler durably writes a side-effect marker. Restart reconstructs the SQLite store and service, recovers the experiment as uncertain, and confirms the side effect marker still appears exactly once. This demonstrates at-most-once automatic redispatch for that boundary; it does not provide exactly-once side effects for arbitrary handlers.
- Artifact writes now hold the SQLite write lock while the temporary file is active; audit cleanup uses the same lock. Cleanup tests cover historical references, digest/missing references, path traversal, a symlink escape where supported, stale temp/orphan opt-in deletion, active temp-write serialization, write failure cleanup, and a concurrent reference commit.
- Fixed the pandas 3 string inference mismatch at the bridge/adapter read boundary and made regression expectations explicitly use the stable object-string contract where Parquet compatibility requires it. The values and strict dtype assertions are retained. The adapter can run the repository's vendored engine with the current Python environment when that vendored engine has no private virtual environment.
- GitHub hygiene: added `.gitignore`, deterministic Python 3.11 CI, README configuration/testing/development guidance, and MIT `LICENSE`; removed a dangling console entry point targeting a nonexistent `quant_agent.cli`. Tests and audit notes now use repository-relative/vendor defaults rather than machine-specific checkout paths. No dependency versions were added or changed.
- Remaining limits are explicit in `docs/PHASE6_RECOVERY_AND_EVALUATION.md`: lifecycle DB, checkpoint DB, artifact filesystem, and arbitrary handler effects are not one transaction; individual process-kill injection at every boundary is not complete; full-repository Ruff and mypy baselines remain; Git metadata is absent, so tracked-file/remotes cannot be audited here.

### Verification

- Final focused Stage 5-7: `.venv\Scripts\python.exe -m pytest tests/integration/test_research_lifecycle.py tests/integration/test_research_request_service.py tests/integration/test_adaptive_research_graph.py tests/unit/test_research_state_records.py tests/unit/test_dynamic_plan_composer.py tests/e2e/test_research_pipeline.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/e2e/test_project1_executor.py -q --tb=short --basetemp=tests/.pytest-closure-final-focused-tmp` — **146 passed, 3 skipped**.
- Final full suite after all code and test changes: `.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=tests/.pytest-closure-final-verified2-full-tmp` — **614 passed, 6 skipped, 9 warnings**. Three skips are opt-in Ollama tests; two require unavailable historical Project 1 data; one symlink case requires a Windows privilege unavailable in this environment.
- Ruff: full `ruff check src tests` reports **365 findings** (268 E501, 45 I001, 14 E701, 10 UP042, 9 UP017, 6 UP037, 5 B905, 5 E402, 2 UP035, 1 E731). `ruff check --select F src tests` passes; all 16 modified Python files pass full Ruff and `ruff format --check`.
- Mypy: full `mypy src` reports **33 errors in 14 files** (missing pandas stubs, vendored import paths, existing argument/nullable/index/assignment and LangGraph overload issues). `mypy` on the changed execution and research-record schemas passes.
- Dependency check: `pip check` — **No broken requirements found**. Python: **3.11.9**.
- Packaging: source distribution build through the declared setuptools backend — **passed**. Wheel build could not complete locally: `wheel` is absent from this environment, and isolated build dependency retrieval failed certificate verification against PyPI. No package was installed or upgraded.
- Documentation links and repository hygiene scans: no broken local links, machine-specific paths, or common committed-secret patterns found in the scanned non-ignored source/docs. `.git` metadata is absent, so tracked files and remotes could not be verified.

## Phase 6 recovery audit refresh (2026-10-29)

- Audited the current Stage 5 graph/service/lifecycle paths and the Stage 6 decision/action records before extending them. Fixed graph reconciliation to reject a persisted terminal action whose status conflicts with its authoritative experiment record. Existing plan execution remains delegated through `ResearchRequestService` and `ResearchLifecycle`.
- Added `tests/integration/test_research_lifecycle.py` coverage for history-aware artifact audit and cleanup: dry-run by default, path traversal rejection, retained historical artifact protection, stale temporary and unreferenced file opt-in deletion, plus missing and digest-mismatched references. Existing artifact code was sufficient; it was not redesigned.
- Added a SQLite close/reopen test in `tests/integration/test_adaptive_research_graph.py` for the interpretation-generated/checkpointed but not-yet-persisted decision boundary. Resume persists the cited decision/action and does not invoke the interpreter or operation twice.
- Added `docs/PHASE6_RECOVERY_AND_EVALUATION.md` with the verified Stage 5 matrix, pre-existing Stage 6/7 inventory, recovery guarantees, evaluation methodology, and explicit cross-store/crash-window and provider-telemetry limits. The deterministic pytest suites are the evaluation harness; latency/token/cost are not measured.
- Ruff import-order checks pass for all touched Python files. Full Ruff reports 89 style findings in the touched files (mostly line length and legacy import findings); isort is not installed as a separate module. `pip check` reports no broken requirements.

### Verification

- Stage 5 graph/service: `.venv\\Scripts\\python.exe -m pytest tests/integration/test_adaptive_research_graph.py tests/integration/test_research_request_service.py -q --tb=short --basetemp=tests/.pytest-recovery-stage5-tmp` — **26 passed**.
- Stage 6 lifecycle/schema: `.venv\\Scripts\\python.exe -m pytest tests/integration/test_research_lifecycle.py tests/unit/test_research_state_records.py -q --tb=short --basetemp=tests/.pytest-recovery-stage6-tmp` — **19 passed**.
- Stage 7 dynamic composer: `.venv\\Scripts\\python.exe -m pytest tests/unit/test_dynamic_plan_composer.py -q --tb=short --basetemp=tests/.pytest-recovery-stage7-tmp` — **27 passed**.
- Combined focused suite before the final import/format-only cleanup: **72 passed**. These 3 suites were run separately immediately afterward and passed at the same counts.
- Final full suite: `.venv\\Scripts\\python.exe -m pytest -q --tb=short --basetemp=tests/.pytest-recovery-final-full-tmp3` — **608 passed, 3 skipped, 3 failed, 9 warnings**. The three failures exactly match the recorded baseline: pandas 3.0.6 `StringDtype` versus expected `object` in Project 1 adapter DataFrame/output artifact tests. No new failure appeared in this refresh. The three skips are opt-in live Ollama tests; no provider was contacted.
- `.venv\\Scripts\\ruff.exe check --select I ...` on all touched Python files — **passed**. Full Ruff check — **99 existing style findings** across those files, mostly E501 plus legacy findings; not broadly reformatted in this focused recovery pass. `.venv\\Scripts\\python.exe -m isort` — unavailable (`No module named isort`). `.venv\\Scripts\\python.exe -m pip check` — **No broken requirements found**.

Stage 5 defects in the audited scope are fixed and focused-tested. Stage 6 decision/action persistence is integrated and tested at representative interruption boundaries, and artifact cleanup safeguards are tested. **Overall Phase 6 Stages 5–7 are not declared complete:** arbitrary process-kill injection at every persistence boundary and cross-resource/external-side-effect reconciliation are not demonstrated, and the full suite retains the three baseline pandas failures. See `docs/PHASE6_RECOVERY_AND_EVALUATION.md` for exact limits.

## Phase 5 Part 2 — research-state lifecycle and closure (2026-10-24)

- Added `ResearchSessionStore` and `ResearchLifecycle` in `src/quant_agent/research/research_lifecycle.py`. Sessions are initialized and revalidated through Part 1 schemas, retrieved with retained-artifact integrity checks, and updated as append-only SQLite snapshots/events. State versions begin at zero; each transaction uses `BEGIN IMMEDIATE` and compare-and-swap to reject stale writers.
- Added legal experiment status transitions (including partial completion when conditional steps are skipped), append-only note/evidence/conclusion updates, explicit stop/complete operations, and crash recovery. Supporting and contradicting evidence remain distinct; prior evidence and conclusions remain. Execution automatically records only inconclusive observation evidence and never changes hypothesis status.
- Trusted plan execution checks IDs against both the live registry and installed executor handlers, performs existing plan preflight, reserves budget with a durable `running` record, then calls `execute_plan`. Results, metrics, operation IDs, plan/configuration digest, package-version label, timestamps, and artifacts are captured. Failure/interruption consumes budget and is recorded as failed; no automatic refund occurs.
- Added local Parquet artifact storage with temporary-file/atomic-rename writes, SHA-256 checks, path traversal protection, and commit/retrieval validation. Executable stopping rules are limited to `max_experiments` and `max_failures`; budget exhaustion is always enforced. Free-text stopping conditions are not guessed or evaluated.
- Reproducibility remains `partial`: the plan and execution input snapshot are retained, but exact source revision, dependency lock, upstream data provenance, and long-term retention are not established. SQLite and artifact files are not one cross-resource transaction; crashes may leave unreferenced files. No adaptive loop or Phase 6 work was introduced.
- `ResearchLifecycle.capabilities()` exposes the existing live primitive catalog. No natural-language capability inference or new analytics were added.
- Added `tests/integration/test_research_lifecycle.py` for history/CAS, status transitions, retained-artifact digest rejection, real trusted execution, failure evidence, contradiction preservation, budget exhaustion, stopping rules, and interrupted-run recovery.

### Verification

- Focused lifecycle and schema tests: `python -m pytest tests/integration/test_research_lifecycle.py tests/unit/test_research_state_records.py -q --tb=short --basetemp=tests/.pytest-phase5-part2-focused-final3-tmp` — **14 passed**.
- Executor/registry regression: `python -m pytest tests/integration/test_research_lifecycle.py tests/unit/test_research_state_records.py tests/unit/test_experiment_executor.py tests/unit/test_experiment_execution_feature.py tests/unit/test_operation_registry.py -q --tb=short --basetemp=tests/.pytest-phase5-part2-regression-tmp` — **50 passed** (run before the final partial-status case; the final full suite below includes it).
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase5-part2-final2-full-tmp` — **530 passed**.
- Ruff: `python -m ruff check ...` was unavailable because Ruff is not installed (`No module named ruff`).

## Phase 5 Part 1: Research-state and experiment/evidence model

- Added `ResearchSessionRecord`, `ExperimentRecord`, `EvidenceRecord`, `AnalyticalConclusion`, dataset/schema/artifact records, and reproducibility metadata in `src/quant_agent/schemas/research_records.py`. Validation covers status literals, required explicit unknown/provenance fields, JSON safety, unique IDs, timestamp order, plan-operation capture, reproducibility claims, and cross-record references. The legacy `ResearchState` and `ExperimentPlan` interfaces remain unchanged.
- Added `src/quant_agent/research/primitives.py`, which resolves OBSERVE, TRANSFORM, COMPARE, MODEL, TEST, DISCOVER, EXPLAIN, and VALIDATE mappings against the current trusted registry and projects each operation's real inputs, outputs, declared types, and description. DISCOVER is unsupported; MODEL and EXPLAIN are partial. No placeholder IDs were registered.
- Exported the new record types from `quant_agent.schemas`; added `tests/unit/test_research_state_records.py` for positive/negative validation, relationships, explicit unknowns, observation/interpretation/conclusion separation, JSON round-trip, and live-registry mapping checks.
- Added `docs/PHASE5_RESEARCH_STATE_MODEL.md` with relationships, examples, capability gaps, and the Part 2 boundary as understood when Part 1 was implemented. Persistence and lifecycle were subsequently implemented in the Phase 5 Part 2 closure above; adaptive selection and orchestration remain out of scope. Phases 0–4 were not intentionally redesigned.

### Verification

- Focused: `python -m pytest tests/unit/test_research_state_records.py tests/unit/test_research_state_records.py -q --tb=short --basetemp=tests/.pytest-phase5-part1-focused-release-tmp` — **11 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase5-part1-full-release-tmp` — **522 passed**.
- Ruff: `python -m ruff check src/quant_agent/schemas/research_records.py src/quant_agent/research/primitives.py src/quant_agent/schemas/__init__.py tests/unit/test_research_state_records.py` was attempted; Ruff is unavailable (`No module named ruff`).

## Phase 4 focused statistical and financial correctness refresh (2026-10-23)

- Fixed four input-integrity defects found by reviewing existing Phase 4 evidence: forward-return construction now rejects malformed/duplicate temporal keys, invalid horizons, and non-finite/non-positive observed prices; cross-sectional IC normalizes dates and rejects duplicate date/security rows; portfolio return aggregation rejects duplicate date/security positions; risk metrics reject nonnumeric and infinite returns instead of silently coercing them away.
- Added independent/boundary regression cases in `tests/unit/test_project1_statistics_and_inference.py` and `tests/unit/test_project1_market_features_and_portfolio.py`. Existing hand-calculated return, portfolio, HAC, volatility, drawdown, and Sortino references remain unchanged.
- No new non-test files were added. No Project 1 formula or horizon semantics changed; forward horizons remain counts of observed rows per security. No multiple-testing correction was added because the plan does not retain complete signal/parameter/horizon/state/repeated-experiment history needed to define a valid testing family.
- Updated the seven-area Phase 4 disposition matrix in `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` and added evidence notes to `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`. Remaining explicit risks include calendar alignment, external feature/label provenance and split-boundary purging, inference under irregular/dependent/nonstationary samples, weight/holding-period provenance, execution-cost realism, and external dataset/action/universe completeness. Software tests do not establish empirical calibration or profitability.

### Verification

- Focused: `python -m pytest tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_portfolio_executor.py -q --tb=short --basetemp=tests/.pytest-phase4-validity-focused-tmp` — **33 passed**.
- Final focused regression: `python -m pytest tests/unit/test_project1_operations_composable.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_model_operations.py tests/e2e/test_research_pipeline.py -q --tb=short --basetemp=tests/.pytest-phase4-final-focused-tmp` — **72 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase4-final-full-tmp` — **516 passed**.
- Ruff: attempted `python -m ruff check` on the changed implementation and test files; unavailable because `ruff` is not installed (`No module named ruff`). The first full-suite attempt caught a changed missing-column error message expectation; the original message was restored and the final full suite passed.

## Phase 3 implementation closure (2026-10-23)

- Added the bounded `model.fit_ridge` / `model.predict_ridge` operations. Supported estimator: standardized linear Ridge only; tuning is a deterministic positive-alpha grid selected by validation MSE. Scaling/candidate selection uses training data, then the chosen alpha is refit on train+validation development data. The fit operation has no OOS input; prediction rejects dates at or before the recorded validation end. No arbitrary estimator code or Project 1 calculation was added.
- Plans can declare exact `required_capabilities` operation IDs. `report_capability_gaps()` and executor/preflight errors identify missing IDs and reasons; unused required capabilities fail. Free-form research-question text is not automatically mapped to capabilities.
- Static preflight now rejects references to undeclared output keys and checks compatible known types when producer and consumer contracts declare them. Contracts with dynamic DataFrame outputs remain runtime-checked. Existing Project 1 dynamic-column workflows retain their declared dynamic output behavior.
- Model fitting requires train/validation data from one chronological split or a consecutive nested split chain. Known Project 1 feature/signal construction before those splits is rejected. Date ordering is checked by the fitting operation; model prediction cannot reuse the validation period as final OOS. Features precomputed outside the plan and arbitrary custom transforms cannot be provenance-checked and remain caller responsibilities.
- Updated the Phase 3 exit matrix in `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`. Phase 3 is complete for this bounded scope; limitations include no other model families, no natural-language capability inference, incomplete static schemas for dynamic outputs, and no universal leakage prevention.
- `src/quant_agent/research/model_operations.py` is the only new non-test file; it is required to hold the fixed Ridge fit/predict interpreter. Other production changes extend operation contracts, plan metadata, preflight validation, and public capability reporting. Phase 0–2 behavior was not redesigned.

### Verification

- Focused: `python -m pytest tests/unit/test_model_operations.py tests/unit/test_experiment_execution_feature.py tests/unit/test_operation_registry.py tests/unit/test_plan_generation_and_validation.py tests/e2e/test_research_pipeline.py -q --tb=short --basetemp=tests/.pytest-phase3-focused-final2-tmp` — **49 passed**.
- Extension regression: `python -m pytest tests/unit/test_operation_extensions.py -q --tb=short --basetemp=tests/.pytest-phase3-extension-regression-tmp` — **22 passed**. Updated its missing-reference assertion to expect the earlier static rejection.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase3-closure-final-full-tmp` — **512 passed**, no skips reported.

## Phase 3–4 exit-gate review (2026-10-23)

- Confirmed real executor `$ref` coverage for feature/return/IC/inference, state-conditioned inference, IC decay, portfolio/cost/risk/falsification, and chronological splits.
- Added `tests/e2e/test_research_pipeline.py::test_chronological_validation_and_frozen_final_oos_evaluation_compose`. The plan sends actual chronological split outputs into validation and final OOS evaluation handlers and checks final OOS return values against a deterministic reference. The signal is fixed; the operation library has no model-fitting or tuning operation, and the test does not claim otherwise.
- Exit-gate matrix and defect dispositions are recorded in `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`. Phase 3 remains incomplete because model fitting/tuning and proactive missing-capability reports are absent. Static `$ref` output/type checks and temporal feature isolation remain documented limitations.
- Phase 4 audit deliverable is complete with explicit PARTIAL/FAIL statuses for data alignment/timing, leakage, inference assumptions, multiple testing, portfolio costs/timing, split discipline, risk/performance interpretation, and point-in-time data provenance. Synthetic tests establish selected software calculations only; they do not establish dataset quality or profitability.
- No production code, Project 1 formula, persistence behavior, Phase 2 lifecycle, or later-phase functionality changed.

### Verification

- Focused integration: `python -m pytest tests/e2e/test_research_pipeline.py -q --tb=short --basetemp=tests/.pytest-phase34-pipeline-focused-tmp` — **9 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase34-full-tmp` — **503 passed**, no skips reported.

## Phase 2 deployment-safety closure (2026-10-23)

### Implementation

- Added `ProcessSandboxRunner` to `src/quant_agent/research/extension_manager.py` as the default runner. It invokes a separate Python process with a temporary working directory, reduced environment, bounded JSON request/response, and enforced timeout. Worker start failures, crashes, malformed output, timeouts, output/reference mismatches, and same-process responses produce failed reports; failed reports cannot promote.
- Added `src/quant_agent/research/extension_validation_worker.py`, a new production file needed as the isolated subprocess entry point. It uses only the Python standard library, receives no Python source or pandas objects, validates test input/output schemas, executes only the fixed declarative `series_affine` form, and checks declared expected results against a scalar `Decimal` reference.
- The manager still rejects callable candidates. Promotion still registers only the existing trusted interpreter, and regular executor execution is unchanged. The process shares the application's OS account permissions; this boundary is used with data-only candidates and is not represented as filesystem/network sandboxing.
- Updated `docs/CONTROLLED_EXTENSIBILITY.md` and the extension-safety section of `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` with runner behavior, tested boundary, and limitations.
- `tests/unit/test_operation_extensions.py` now exercises the real child process, distinct PID, temporary working directory/reduced environment checks, the full promote-and-plan `$ref` path with the real runner, independent-reference mismatch rejection, timeout promotion rejection, and worker failure. Existing doubles remain limited to promotion-gate unit cases.

### Verification

- `python -m pytest tests/unit/test_operation_extensions.py -q --tb=short --basetemp=tests/.pytest-phase2-process-release-focused-tmp` — **22 passed**.
- `python -m pytest tests/unit/test_operation_extensions.py tests/unit/test_operation_registry.py tests/unit/test_experiment_execution_feature.py -q --tb=short --basetemp=tests/.pytest-phase2-process-release-regression-tmp` — **45 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase2-process-release-full-tmp` — **502 passed**, no skips reported.

Phase 2 is complete for the constrained declarative form: the actual subprocess runner and independent reference check pass in tests, and failed/untrusted implementations are rejected. Arbitrary Python remains unsupported; no persistence or Phase 3 work was added.

## Phase 2: Controlled custom-operation lifecycle (2026-10-22)

### Scope and implementation

- Traced proposal, validation, staging, promotion, registry installation, plan preflight, runtime `$ref` resolution, and error propagation. The previous manager promoted a candidate-provided Python callable after sandbox validation, then ran that callable inside the trusted executor process; schema checks did not close that execution gap.
- `src/quant_agent/research/extension_manager.py`: callable candidates are now rejected. Added a constrained data-only `series_affine` implementation form; promotion installs a handler that invokes only the fixed package interpreter. Added candidate snapshotting, promotion-report binding, implementation/schema compatibility checks, stricter schema keyword/type validation, and safe rejection of runner exceptions or malformed gate values. Custom operation dependencies are rejected; plans compose through `$ref`.
- The registry remains process-local. No persistence layer exists or was specified, so promoted custom operations must be rebuilt from approved declarative definitions at startup. No arbitrary handler serialization was added.
- Replaced `docs/CONTROLLED_EXTENSIBILITY.md` with a lifecycle specification covering state transitions, supported/unsupported forms, schema and runtime validation, sandbox boundary, restart behavior, tests, and limits.
- Corrected the stale extension-manager security description in `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` to reflect the declarative-only promotion path and the still-missing deployment sandbox.
- `tests/unit/test_operation_extensions.py`: covers a full lifecycle plan using real `signal.evaluate` output, the custom affine calculation, and downstream registered `stats.correlation`; malformed contracts/schemas, invalid dependencies, missing/wrong inputs, duplicate IDs, failed validation/promotion, unsupported callable/implementation forms, snapshot behavior, and error propagation.

The repository still does not provide an OS/container-isolated `SandboxRunner`. Test doubles exercise the promotion gate only. The safe declarative operation can be interpreted by trusted code, but any deployment claiming isolated candidate test/reference validation must supply a real runner; report booleans alone are not isolation. The code and tested declarative lifecycle are implemented, while Phase 2 remains **incomplete at the deployment exit gate** until a real runner is integrated and exercised. Arbitrary Python extension promotion remains explicitly unsupported.

### Verification

- `python -m pytest tests/unit/test_operation_extensions.py -q --tb=short --basetemp=tests/.pytest-phase2-extension-final2-tmp` — **19 passed**.
- `python -m pytest tests/unit/test_operation_extensions.py tests/unit/test_operation_registry.py tests/unit/test_experiment_execution_feature.py -q --tb=short --basetemp=tests/.pytest-phase2-regression-final2-tmp` — **42 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-phase2-full-final2-tmp` — **499 passed**, no skips reported.

## Part 1: Input artifact and temporary-input lifecycle validation (2026-10-21)

### Inspection

Reviewed `src/quant_agent/adapters/project1_adapter.py`, `vendor/project1_engine/src/project1_bridge.py`, `tests/integration/test_project1_adapter.py`, `tests/integration/test_project1_bridge.py`, and `tests/integration/test_project1_configured_dataset.py`. The existing adapter tests covered normalized DataFrame serialization and success cleanup with a mocked process, plus output artifact reconstruction. Generic `execute_operation` DataFrame/Series inputs, supported existing files, invalid generic paths, and generic failure cleanup were not adequately covered. The existing bridge integration tested legacy execution and unknown-operation rejection, not generic artifacts.

### Test-only changes

- `tests/integration/test_project1_adapter.py`: added generic DataFrame serialization checks against the real bridge loader; a named MultiIndex Series round trip; Parquet, CSV, and JSON path pass-through and bridge loading; missing/unsupported path and empty/unserializable input error checks; observable temporary directory cleanup on mocked success/failure while protecting caller-owned file bytes; real subprocess checks for DataFrame and all three supported existing-file formats; a real Series subprocess round trip; and real subprocess cleanup checks on success and an unsupported-operation failure.
- Evidence levels are distinguished in `tests/STEP5_PART1_ARTIFACT_INPUT_AUDIT.md`: some request/error tests mock subprocess execution, while the real-subprocess cases run the configured Project 1 interpreter and bridge.

### Approved production fix

The regression test showed that Series values and index values were transported, but index level names were lost and replaced by internal transport-column names. After the user approved changes to both production files:

- `src/quant_agent/adapters/project1_adapter.py` now records index level names alongside the Series values in the temporary Parquet input.
- `vendor/project1_engine/src/project1_bridge.py` validates the name metadata and restores the names when rebuilding a single Index or MultiIndex. Metadata validation accepts JSON scalar names; the adapter normalizes other name objects to strings, matching the existing bridge output descriptor convention.
- Tests `test_execute_operation_series_input_round_trips_values_and_multiindex` and `test_real_bridge_reconstructs_series_values_and_named_multiindex` cover the regression through the bridge loader and real subprocess respectively.

No Project 1 calculations, in-process `project1_operations.py`, registry, executor, schemas, or persistent output behavior changed.

### Failures and their resolution

- The first run's DataFrame test passed a `Path` object directly to `_load_artifact`; its bridge contract takes a string path. The test now supplies the adapter request's string path.
- The first named-Series reconstruction run demonstrated the actual defect: MultiIndex names were `__qa_series_index_0__` and `__qa_series_index_1__` instead of `entity` and `timestamp`. The narrowly scoped metadata fix and regression tests resolve it.
- Real future-return tests initially expected `forward_return_1d`; source inspection confirmed this operation emits `future_return_1d`. Only the test expectation was corrected to the existing operation contract.
- A broad correction to that new expected column also changed two legacy response expectations; the focused run caught both, and the legacy `forward_return_1d` response assertions were restored.
- Final focused and integration runs passed; no remaining failures or skips were observed.

### Commands and observed results

- Final: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part1-focused-tmp`  -  **36 passed**.
- Final: `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py -q --tb=short --basetemp=tests/.pytest-step5-part1-integration-tmp`  -  **42 passed**.
- Final: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part1-full-tmp`  -  **361 passed**.
- Earlier before the last three input-validation cases, the results were 33 focused / 39 integration / 358 full-suite passes; final results above supersede those counts.

Detailed per-case properties and limitations are in `tests/STEP5_PART1_ARTIFACT_INPUT_AUDIT.md`. Step 4 was not rerun. Step 5 Parts 2 and 3 were not started.

## Part 2: Persistent output artifact lifecycle and returned-output persistence (2026-10-21)

### Scope and changes

The Part 1 audit identified persistent bridge output artifact lifecycle and returned-output persistence as Part 2 work. The existing adapter/bridge behavior already writes tabular results to the configured output directory and supports either returning descriptors or loading artifacts into pandas objects. No production defect was found in the covered paths, so no production files changed.

- `tests/integration/test_project1_adapter.py`: added real-subprocess coverage for DataFrame output persistence with both `load_artifacts=False` (descriptor returned) and `load_artifacts=True` (DataFrame returned). Both cases assert that adapter temporary input has been removed, the configured output Parquet remains available, and the independently expected one-step return values are present. Extended the real Series/MultiIndex subprocess case to assert its Parquet output remains present.
- Created `tests/STEP5_PART2_OUTPUT_ARTIFACT_AUDIT.md` with the inspected behavior, evidence, results, limitations, and remaining work.

### Commands and observed results

- `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part2-focused-tmp` — **38 passed**.
- `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-step5-part2-integration-tmp` — **118 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part2-full-tmp` — **363 passed**.

The real subprocess cases were not skipped. These results establish artifact survival beyond temporary-input cleanup for the tested calls; they do not establish a long-term retention or cleanup policy. Full case details and limitations are in `tests/STEP5_PART2_OUTPUT_ARTIFACT_AUDIT.md`. Step 5 Part 3 has not started.

## Part 3: Artifact loading, end-to-end behavior, and regression (2026-10-21)

### Scope and changes

Part 3 follows the authoritative scope supplied for artifact descriptor return/loading, malformed output handling, representative end-to-end subprocess behavior, and regression verification. The initial tests showed that recognized `parquet` and `series-parquet` descriptors with a missing or non-string `artifact_path` passed through unchanged.

- `src/quant_agent/adapters/project1_adapter.py`: after approval, `_load_artifact_descriptors` now validates that recognized artifact descriptors contain a non-empty string path and raises an actionable `Project1AdapterError` otherwise. Ordinary dictionaries with other formats retain their existing behavior.
- `tests/integration/test_project1_adapter.py`: added mocked adapter-response cases for missing DataFrame/Series output files, corrupt Parquet, four malformed recognized descriptors, and preservation of ordinary dictionaries. Strengthened the real-subprocess DataFrame descriptor/load test to check the full frame, descriptor metadata, and relevant dtypes. Existing Series/MultiIndex persistence coverage remains in place.
- Created `tests/STEP5_PART3_ARTIFACT_LOADING_AUDIT.md` with the requirement matrix, evidence types, failure history, commands, and limits.

### Failures and their resolution

- The initial focused test attempt failed because the test helper constructs an uninitialized adapter without setting `output_dir`; this harness setup was added before evaluating artifact behavior.
- Before the production fix, four malformed recognized descriptor cases failed because the adapter silently returned those dictionaries. The approved path validation resolves them; all focused error cases then passed.
- A first full-frame comparison reported a Parquet timestamp resolution difference (`datetime64[us]` versus the expected `datetime64[ns]`). The final assertion allows either datetime resolution while checking timestamp values, datetime type, and exact dtypes for symbol, price, and future-return columns.

### Commands and observed results

- Focused error tests before fix: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part3-output-errors-tmp -k "missing_output_artifact or corrupt_output_parquet or malformed_recognized_output_descriptor or ordinary_result_dictionaries"` — after harness correction, **4 failed, 4 passed** (the four failures demonstrated malformed descriptor pass-through).
- Same focused error command after fix — **8 passed, 38 deselected**.
- First adapter run with the strict datetime unit assertion: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-part3-focused-tmp` — **44 passed, 2 failed** due to timestamp-unit mismatch.
- Final focused adapter run: same command — **46 passed**.
- Related adapter, bridge, configured-dataset, and catalogue suite: `python -m pytest tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-step5-part3-integration-tmp` — **126 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-part3-full-tmp` — **371 passed**.

No skips or unresolved failures were observed in final verification. Real-subprocess tests executed with the configured Project 1 interpreter. Mocked error tests establish adapter error handling only. The catalogue/dispatch tests do not establish numerical correctness for all 61 operations. Full audit and remaining limits are in `tests/STEP5_PART3_ARTIFACT_LOADING_AUDIT.md`.

### Follow-up: Series descriptor metadata and nested mixed artifacts

- `tests/integration/test_project1_adapter.py`: expanded the existing recursive-loading test to cover DataFrame and Series descriptors at multiple nesting levels, asserting exact DataFrame values, Series values/name, MultiIndex values/names, and unchanged ordinary dictionary/list values. Added malformed Series metadata cases for missing/invalid `index_columns`, missing value column, and missing, invalid, or mismatched `index_names`.
- The first Series metadata run produced **3 failed, 5 passed, 45 deselected**: missing, non-list, and mismatched `index_names` were accepted despite the bridge emitting one scalar name per index column. After approval, `src/quant_agent/adapters/project1_adapter.py` validates that contract and raises `Project1AdapterError` for malformed names. Existing valid single/MultiIndex behavior remains tested.
- Focused after fix: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-series-tmp -k "series_artifact_descriptor"` — **9 passed, 45 deselected**.
- Focused Series plus nested mixed artifacts: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-mixed-tmp -k "series_artifact_descriptor or recursively_loads_nested_dataframe_and_series_artifacts"` — **10 passed, 44 deselected**.
- Final adapter integration file: `python -m pytest tests/integration/test_project1_adapter.py -q --tb=short --basetemp=tests/.pytest-step5-final-adapter-tmp` — **54 passed**.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-final-full-tmp` — **379 passed**.

No skips or unresolved failures were observed. Focused descriptor tests use local artifacts; valid real-subprocess Series/MultiIndex behavior remains covered by the existing integration case. Full evidence and limitations are recorded in `tests/STEP5_PART3_ARTIFACT_LOADING_AUDIT.md`.

## Executor extensibility: Tranche A feature and return construction (2026-10-21)

### Scope and implementation

Following the operation audit, Tranche A exposes six reusable Project 1 functions as individual plan-level operations through the existing direct in-process registry. It does not register the generic 61-operation bridge catalogue and does not change the adapter/subprocess route.

- Added `p1.alpha.future_returns`, `p1.decay.forward_returns`, `p1.features.returns`, `p1.features.volatility`, `p1.features.liquidity`, and `p1.features.volume` in `src/quant_agent/adapters/project1_operations.py`.
- Each new operation accepts a `panel` DataFrame, dispatches to its existing vendored Project 1 function, and returns a stable mapping with `data`, `row_count`, `columns`, `operation`, and `project1_function`. Plans can pass the transformed panel to another step through `$ref: step_id.data`; dynamic DataFrame columns are not exposed as result mapping keys.
- Added handler-boundary validation for non-empty DataFrames, unique columns, valid non-missing date/security keys, unique date/security observations, positive integer horizons/periods/windows, supported windows, boolean flags, and a finite positive volume threshold. Project 1 calculation implementations were not changed.
- Updated the registry contract test to preserve the original 26 `p1.*` IDs and verify the six additions. Added independent numerical/error tests and a two-operation executor-plan integration test.

### Failures and their resolution

- Test-first run before production wiring: **7 failed**; registry lookup and executor evidence confirmed the six proposed IDs were unavailable to plans. After adding the contracts and handlers, those operations were registered.
- During test expansion, one assertion expected the plural word `periods` while the validator correctly named the individual invalid `period`; the test expectation was aligned with the validator message. A test regex warning was also fixed by making the pattern raw.
- Final runs had no unresolved failures or skips.

### Commands and observed results

- Final focused: `python -m pytest tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_operations_composable.py tests/e2e/test_research_pipeline.py::test_tranche_a_feature_operations_compose_through_plan_references -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-focused-tmp` — **23 passed**.
- Final related regression: `python -m pytest tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-regression-tmp` — **118 passed**.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-full-tmp` — **395 passed**.

The regression set includes the existing 61-operation bridge catalogue tests, which check route integrity/dispatch separately from the new numerical tests. The new feature and return plan nodes execute Project 1 functions in process; the existing adapter-backed IC integration retains its real-subprocess coverage. Tranche B portfolio operations, Tranche C statistical operations, grouped data preparation, and the Jensen's alpha decision remain deferred. Detailed contracts, evidence types, and limitations are in `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md`.

## Project 1 Executor Extensibility — Tranche B (2026-10-21)

### Scope and changes

Before implementation, reran the requested Tranche A checks: the original 26 Project 1 operation IDs remained registered within 32 direct contracts; the executor integration test passed `returns.data` to `p1.alpha.future_returns`; feature tests used independent representative calculations and covered invalid parameters, duplicate date/security rows, missing columns, and unsupported plan inputs; the full suite passed **395 tests with no skips reported**.

Tranche B exposes the existing Project 1 portfolio-return and exposure-statistics functions through the direct in-process operation registry. The direct contract count is now 34 and the original 26 IDs remain preserved. The generic bridge catalogue and subprocess path are unchanged.

- `src/quant_agent/adapters/project1_operations.py`: registered `p1.portfolio.returns` and `p1.portfolio.exposure_statistics`. Both return the source DataFrame using stable mapping keys. Portfolio returns additionally expose a date-indexed `portfolio_returns` Series named `portfolio_return`, enabling downstream plan references. Boundary checks validate DataFrame shape, required columns, parseable dates, numeric finite present values; exposure weights cannot be missing. Project 1's existing missing return/weight pair dropping remains intact.
- `tests/unit/test_project1_portfolio_executor.py`: added independent weighted-return and exposure checks, return Series contract checks, missing-pair semantics, registration, and invalid-input coverage including numeric strings.
- `tests/unit/test_project1_operations_composable.py`: updates the expected direct contract count from 32 to 34; assertions preserving the original 26 IDs remain.
- `tests/e2e/test_research_pipeline.py`: adds a real executor-plan chain from the existing portfolio builder to both new operations and onward from `portfolio_returns` into `p1.costs.net_returns`.
- `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md`: records contracts, semantics, evidence, limitations, and exact files changed.

No Project 1 calculation code, Project 2 registry/executor runtime, schemas, adapter, or bridge was changed. An initial end-to-end expected value was incorrect; the test was corrected using the explicit long-short calculation. No production result was changed to satisfy the test.

### Commands and observed results

- Test-first: `python -m pytest tests/unit/test_project1_portfolio_executor.py -q --tb=short --basetemp=tests/.pytest-tranche-b-red-tmp` — **4 failed**, because both new operation IDs were absent from the registry.
- Final focused: `python -m pytest tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_operations_composable.py tests/e2e/test_research_pipeline.py::test_tranche_b_portfolio_returns_and_exposure_compose_through_plan -q --tb=short --basetemp=tests/.pytest-tranche-b-focused-tmp` — **12 passed**.
- Related regression: `python -m pytest tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-tranche-b-regression-tmp` — **177 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-tranche-b-full-tmp` — **400 passed**, no skips reported.

The new executor tests are in-process and verify exact deterministic values; the DAG test confirms references resolve through executor execution. Adapter and bridge regression tests also passed in the related run, including the catalogue suite, but do not imply that every bridge operation's numerical behavior is correct. Tranche C remains deferred. Market-calendar alignment and the plan author's responsibility for weight/return timing remain limitations.

## Project 1 Executor Extensibility — Tranche C (2026-10-21)

### Scope and changes

Tranche C exposes four higher-level conditional/decay inference operations through the direct Project 1 in-process registry. The direct contract count is now 38; the original 26 IDs remain preserved. The generic 61-operation bridge catalogue and adapter/subprocess route were not changed.

- `src/quant_agent/adapters/project1_operations.py`: added `p1.conditional.state_difference_inference`, `p1.conditional.interaction_inference`, `p1.decay.ic_inference`, and `p1.decay.non_overlapping_ic_inference`, targeting existing vendored Project 1 functions. Added DataFrame/Series, required-column, confidence-level, bandwidth/lag, horizon, and minimum-observation validation.
- `tests/unit/test_project1_inference_executor.py`: added registration, independent state-difference/interaction/decay calculations, and invalid-input tests.
- `tests/unit/test_project1_operations_composable.py`: updates the contract count from 34 to 38 while preserving the original 26-ID assertion.
- `tests/e2e/test_research_pipeline.py`: adds a real executor plan that passes daily interaction coefficient results by `$ref` into the new interaction inference step.
- `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md`: records contracts, measured evidence and remaining composition gaps.

Project 1 calculation files and Project 2 schema, registry implementation, executor runtime, adapter, and bridge were not modified. Decay inference accepts date-level IC observations; `p1.decay.ic` emits only horizon-level summaries, so it is not a valid upstream for the new inferencers. State-difference inference accepts two date-indexed Series, but there is no existing executor operation that produces those two arbitrary state Series. These limitations are explicitly recorded in the audit.

### Commands and observed results

- Test-first: `python -m pytest tests/unit/test_project1_inference_executor.py -q --tb=short --basetemp=tests/.pytest-tranche-c-red-tmp` — **5 failed**, confirming the proposed IDs were not registered.
- Focused: `python -m pytest tests/e2e/test_research_pipeline.py::test_tranche_c_interaction_inference_composes_through_plan_references tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py -q --tb=short --basetemp=tests/.pytest-tranche-c-focused-tmp` — **13 passed**.
- Related regression: `python -m pytest tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-tranche-c-regression-tmp` — **211 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-tranche-c-full-tmp` — **406 passed**, no skips reported.

The new calculation checks are deterministic in-process tests. The end-to-end interaction test exercises real executor-plan reference resolution; it does not use the bridge subprocess. Existing adapter/bridge tests passed in the related regression run. They do not establish the numerical correctness of all 61 bridge operations.

## Project 1 registry, pipeline, and research validity audit follow-up (2026-10-21)

### Verified inventory and implementation

- Recounted the current source: 61 allowlisted generic bridge routes, 59 direct Project 1 executor contracts, six Project 2 built-ins, and one optional adapter-backed `project1.cross_sectional_ic` operation. The original 26 direct `p1.*` IDs remain preserved.
- Added direct contracts for the useful bridge capabilities not previously exposed to plans, including IC summaries/statistics, reversal construction, conditional transforms and state reports, transaction-cost summaries, Jensen's alpha, and data-cleaning/research-panel builders. Existing Project 1 functions remain the calculation source.
- Added two trusted composition handlers: date/state IC into paired state inference, and panel-derived date/horizon IC observations into overlapping/non-overlapping decay inference. The corporate-action route uses a wrapper that validates mapping records and constructs Project 1's typed actions.
- Added `test_bridge_catalogue_is_accounted_for_by_direct_contracts_or_explicit_grouping` to ensure each current bridge route has a direct contract or an explicit grouping/alias/wrapper disposition. The crosswalk is **56 exact callable targets**, three grouped scalar inference helpers, one source-level cumulative-return alias, and one typed corporate-action wrapper.
- Added executor-plan integration coverage for feature→future return→IC→inference, date/state IC→state-difference inference, date-level decay IC→both inferencers, portfolio→returns/exposures→net costs, and chronological train/validation/test splitting.
- Created `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` with the complete 61-operation matrix, architecture/counts, pipeline evidence, financial/statistical limitations, and agent extension safety model. Updated `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md` with the reconciled current registry and results.

### Files changed and rationale

- `src/quant_agent/adapters/project1_operations.py` — direct contracts, boundary validators, typed wrappers, and normalization for the newly plan-accessible Project 1 capabilities.
- `tests/unit/test_project1_remaining_operations_executor.py` — representative independent outputs and input checks for the additional operations.
- `tests/unit/test_project1_inference_executor.py` — producer/consumer contract checks for date-state and decay inference composition.
- `tests/unit/test_project1_operations_composable.py` — count/preservation checks and a live bridge-to-executor coverage crosswalk.
- `tests/e2e/test_research_pipeline.py` — actual executor-plan reference chains and expected results.
- `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`, `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md`, and this changelog — inventory, evidence, limitations, and chronology.

No bridge dispatch table, Project 1 calculation source, adapter/subprocess protocol, operation registry implementation, executor runtime, or plan schema was changed. The direct route calls trusted vendored functions in-process; the bridge remains separately allowlisted. Internal inference helpers and the alias are not promoted to redundant standalone plan nodes.

### Commands and observed results

- Focused numerical, contract, and pipeline tests: `python -m pytest tests/unit/test_project1_remaining_operations_executor.py tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/e2e/test_research_pipeline.py -q --tb=short --basetemp=tests/.pytest-registry-audit-final-focused-tmp` — **62 passed**.
- Crosswalk test: `python -m pytest tests/unit/test_project1_operations_composable.py -q --tb=short --basetemp=tests/.pytest-bridge-crosswalk-tmp` — **8 passed** (prior focused run; superseded by the subsequent 62-test run).
- Related regression: `python -m pytest tests/unit/test_project1_remaining_operations_executor.py tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-registry-audit-final-regression-tmp` — **225 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-registry-audit-final-full-tmp` — **420 passed**, no skips reported.

The end-to-end workflows exercise the actual in-process executor and its `$ref` resolution; they are not mocked bridge dispatch tests. The adapter and bridge tests in the regression set cover their separate subprocess route. The full suite does not establish numerical correctness for all 61 generic operations or statistical validity on all real-market distributions. Open limitations, including static output-key/type checking, look-ahead control across split/feature order, market calendar and point-in-time data assumptions, and multiple testing, are recorded in the new registry audit.

## Project 1 execution-path and contract verification refresh (2026-10-22)

### Findings and fixes

- Inspected required callable signatures for every direct contract. This found that `alpha_evaluation.inference.test_ic_significance()` requires `bandwidth`, while `p1.alpha.ic_inference` had declared it optional. `src/quant_agent/adapters/project1_operations.py` now declares `bandwidth` required, and the signature audit rejects future contracts that omit a required callable parameter.
- The per-contract direct call tests found that contract-declared options for functions implemented with `**kwargs` were missing from `OperationDefinition.optional_inputs`. Registry construction now preserves only the explicitly declared options. `p1.falsification.parameter_robustness` can therefore receive its declared parameter grid through plans, while undeclared plan inputs remain rejected.
- `tests/integration/test_project1_direct_contract_execution.py` invokes the registered handler for all 59 direct Project 1 contracts against actual vendored functions. It checks registration, valid and missing required data, unsupported inputs, output contract existence, operation/function metadata, and output-kind shape. Operation-specific independent numerical tests remain the evidence for calculations.
- Rechecked the crosswalk exceptions: the high-level IC test uses all three grouped inference helpers; cumulative forward returns matches the source forward-return function; and the corporate-action wrapper accepts safe action mappings, preserves split adjustments, and rejects malformed records.
- Reran the configured subprocess bridge smoke audit for all 61 catalogue IDs. The real Project 1 interpreter and bridge reported **61/61 PASS** with nonempty outputs. The updated audit JSON/CSV and materialized files are under `artifacts/step2_operation_audit/`.
- Extended `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` with current direct-call and subprocess evidence, identified contract fixes, temporal/financial/statistical review, and limits. Added the direct-call coverage and production changes to the supporting extensibility audit.

### Files changed

- `src/quant_agent/adapters/project1_operations.py` — required-callable signature enforcement, required `bandwidth`, and propagation of explicitly declared optional `**kwargs` parameters into registry input contracts.
- `tests/integration/test_project1_direct_contract_execution.py` — new 59-contract real-handler execution and plan-input checks.
- `tests/unit/test_project1_operations_composable.py` — required bandwidth/optional parameter regression checks and grouped inference result fields.
- `tests/unit/test_project1_remaining_operations_executor.py` — corporate-action wrapper error cases.
- `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`, `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md`, and this changelog — verified evidence, defects, and limitations.
- `artifacts/step2_operation_audit/summary.json`, `operation_execution_report.csv`, `operation_execution_report.json`, and `outputs/` — refreshed real-subprocess smoke evidence, previously authorized for update.

No Project 1 calculation formulas, generic bridge routes, schemas, or executor runtime changed. The bridge and direct-handler smoke sweeps establish real execution and output shape, not independent numerical correctness for every operation. The full numerical and financial limits are documented in the authoritative registry audit.

### Commands and observed results

- Real bridge smoke: `PROJECT1_ROOT` configured to the external Project 1 checkout; `python scripts/verify_project1_operations.py` — **61 attempted, 61 PASS**; subprocess calls ran in the configured Project 1 virtual environment. PASS means a real handler ran and returned nonempty output.
- Direct contract sweep: `python -m pytest tests/integration/test_project1_direct_contract_execution.py -q --tb=short --basetemp=tests/.pytest-direct-contracts-registered-final-tmp2` — **60 passed** (59 contract cases and one all-signatures check).
- Focused contracts and workflows: `python -m pytest tests/integration/test_project1_direct_contract_execution.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_remaining_operations_executor.py tests/unit/test_project1_inference_executor.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/e2e/test_research_pipeline.py -q --tb=short --basetemp=tests/.pytest-execution-path-final-focused-tmp` — **125 passed**.
- Related regression: `python -m pytest tests/integration/test_project1_direct_contract_execution.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_remaining_operations_executor.py tests/unit/test_project1_inference_executor.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-execution-path-final-regression-tmp` — **314 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-execution-path-final-full-tmp2` — **483 passed**, no skips reported.

## Final Project 1 operation certification review (2026-10-22)

- Expanded `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` with a 59-row direct-contract ledger (source callable, primary input, required/optional parameters, output kind/fields, real-handler and numerical evidence, validation/downstream evidence, and verdict) and a 61-row bridge-route verdict ledger linked to the existing 61-row numerical coverage matrix.
- Accounted separately for the six Project 2 built-ins, optional `project1.cross_sectional_ic`, three grouped inference helpers, the cumulative-return alias, and the typed corporate-action wrapper. No inaccessible distinct bridge research capability was identified within the catalogue/direct-target scope.
- Added `tests/unit/test_experiment_execution_feature.py` coverage for built-in `stats.correlation` (independent centered-vector Pearson reference, invalid method, misaligned indexes), `stats.subgroup_ic` (hand-derived group values and error cases), and the signal summary shape.
- The direct-operation ledger marks all 59 contracts **PARTIALLY VERIFIED**: all have actual handler invocation evidence, but coverage does not exhaust all declared parameter/error branches or execute every contract as a complete `ExperimentExecutor` DAG with downstream consumers. Every bridge route is likewise marked **PARTIALLY VERIFIED** because the recorded 61-route smoke audit proves real execution/nonempty output, not route-by-route numerical parity.
- Final overall verdict: **CERTIFIED WITH EXPLICIT LIMITATIONS**. Remaining evidence gaps and statistical/financial assumptions are stated in the authoritative audit. No production code changed during this certification review; the built-in validation tests above were added.

### Commands and results

- Isolated built-in checks: `python -m pytest tests/unit/test_experiment_execution_feature.py -q --tb=short --basetemp=tests/.pytest-cert-builtins-tmp3` - **18 passed**. Earlier test-authoring runs had assertion/fixture setup failures; these were corrected without production changes and are described in the audit.
- Focused certification suite (including `tests/unit/test_experiment_execution_feature.py`): `python -m pytest tests/integration/test_project1_direct_contract_execution.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_remaining_operations_executor.py tests/unit/test_project1_inference_executor.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_data_robustness_and_falsification.py tests/unit/test_project1_data_robustness_and_falsification.py tests/unit/test_project1_data_robustness_and_falsification.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py -q --tb=short --basetemp=tests/.pytest-final-cert-focused2-tmp` - **195 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-final-cert-full2-tmp` - **485 passed**, no skips reported.
- The previously recorded configured subprocess audit remains **61 attempted, 61 PASS**; it was not rerun during this review and is not counted as numerical evidence.
