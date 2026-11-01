# Phase 6 Recovery Audit and Evaluation

**Audit refresh:** 2026-10-31  
**Scope:** Stage 5 correctness, Stage 6 decision/action persistence, and Stage 7 deterministic evaluation and operational hardening.  
**Evidence rule:** source and tests in this repository are the evidence; test success does not establish scientific validity or economic value.

## Status matrix

| Area | Status | Implementation and evidence | Remaining limit |
|---|---|---|---|
| Stage 5 load, planning, validation, execution, interpretation, routing | Verified with targeted tests | `adaptive_research_graph.py` delegates preparation/execution to `ResearchRequestService`; executor submission remains through lifecycle. `test_adaptive_research_graph.py` covers real graph composition, invalid plans, partial/failure results, evidence grounding, contradiction reassessment, budget and stop rules. | Tests cover controlled cases, not every concurrent schedule or provider behavior. |
| Stopping rules before side effects | Fixed | `_ensure_executable()` persists a stop and raises before input artifact or budget reservation. Lifecycle and graph tests cover `max_experiments` and `max_failures`. | Only implemented rule kinds are executable; free-text conditions are descriptive. |
| Recovery scope | Fixed | `recover_incomplete(session_id, experiment_id=...)` targets the matching running attempt; omission preserves session-wide compatibility. Service and graph pass the target ID. A two-running-experiment regression ensures unrelated work remains running. | A running record recovered after interruption becomes uncertain/inconclusive and does not refund consumed budget. External side effects cannot be rolled back. |
| Dataset/registry identity | Verified for prepared plan resume | Prepared plan fingerprints are checked before execution. SQLite graph tests change dataset or registry after checkpoint and assert rejection before handler invocation. | A new logical iteration may use a changed runtime dataset only if it remains declared and is independently prepared; fingerprints do not prove upstream data provenance. |
| Context packet construction | Fixed and bounded | `_planning_context()` retains valid JSON and current experiment/evidence/failure fields, removes older context by policy, and errors if essential current information exceeds the bound. `_next_context()` rejects oversized content rather than slicing JSON. | The fixed 24,000-character limit can reject unusually large valid records. |
| Status semantics | Fixed for exercised paths | Graph `completed` is distinct from lifecycle `stopped`; terminal action/experiment mismatch now raises a reconciliation error. Tests cover iteration bound, stop, failure, and persisted result reconciliation. | Cross-store/checkpoint commits are not atomic; an operator may need to inspect a failure if persistence itself fails during reconciliation. |
| Stage 6 typed decisions/actions and history | Implemented before this refresh; verified by integrated graph tests | `research_records.py`, `research_lifecycle.py`: decision proposal then acceptance, action transition, deterministic identity, evidence link, action→experiment link, append-only session snapshots. Graph test checks initial request, interpretation evidence, execution action and stop action. | SQLite lifecycle records and LangGraph checkpoints are independent transactions. No distributed atomic transaction exists. |
| Stage 6 interruption and idempotency | Tested with a documented limitation | SQLite close/reopen tests cover persisted execution and interpretation checkpoints. A subprocess is killed with `os._exit` immediately after a fake handler durably records a dispatch side effect; restart recovers the experiment as uncertain and the same request does not redispatch. | No exactly-once guarantee across arbitrary process crashes. A crash after a handler performs an external side effect but before its result is persisted leaves an uncertain outcome; external effects are not transactionally fenced. |
| Stage 6 crash before/after action persistence | Tested with a documented limitation | Graph integration covers proposal/acceptance and SQLite saver close/reopen after interpretation and after execution. Persisted terminal experiments reconcile action status; terminal mismatch is rejected. | No process-kill injection exists at every graph node/checkpoint instruction boundary. Cross-resource commit ordering is not atomic. |
| Artifact audit/cleanup | Verified with added tests | `ResearchSessionStore.audit_artifacts()` defaults to dry run, scans all historical snapshots, validates references/digests and root-contained paths, and only deletes opt-in stale temporary or unreferenced root files. New lifecycle tests cover historical retention, dry run, stale cleanup, missing/mismatched refs, and traversal rejection. | SQLite and files are not a single transaction. Unknown or malformed references abort cleanup; cleanup only scans files directly under the artifact root. |
| Stage 7 dynamic extensibility | Verified | `tests/unit/test_dynamic_plan_composer.py::test_registry_update_after_composer_construction_is_discovered` confirms a later registered operation is discovered; integration graph plans are composed and executed against the live registry. | New operations remain trusted registry additions; this is not arbitrary model-authored code execution. |
| Stage 7 deterministic evaluation | Verified for listed scenarios | Focused suites use fake models and real LangGraph composition for multi-step plans, repair, invalid/unknown capabilities, successful/partial/failed execution, contradiction, evidence grounding, budget, stopping, duplicate prevention, fingerprint mismatch and checkpoint resume. | There is no separate benchmark harness or aggregate score artifact; pytest is the reproducible acceptance harness. |
| Latency and token/cost evaluation | Not measured | No trustworthy provider telemetry is available in deterministic fake-model tests, and live provider tests are opt-in. | Requires an explicitly configured local Ollama model and telemetry collection. No model was contacted in this audit. |

## Decision → action → experiment trace

The adaptive graph records the caller request as an accepted `user_request` decision and `execute_plan` action without fabricating evidence. A validated interpretation is first stored as a proposed decision citing persisted experiment evidence; the lifecycle then accepts it with a stable action ID. Continue/revise produces an accepted execution action, bound to the prepared plan fingerprint and idempotency key. The lifecycle persists a running experiment and budget reservation before invoking the trusted executor, then records succeeded/partial/failed status, outputs, artifacts, and inconclusive observation evidence. The graph reconciles the action status from the persisted experiment. Stop produces a persisted stop action and terminal session state. Evidence remains inconclusive by default; interpretations and conclusions are distinct records.

## Recovery guarantees

- SQLite lifecycle writes use transactions, version increments and compare-and-swap. History is append-only.
- LangGraph SQLite checkpoints survive saver close/reopen in the exercised tests. Runtime execution context and services are supplied again on resume and are not graph state fields.
- Repeating a logical request with its thread/session/iteration identity reuses stable decision/action/experiment identity and validates request/fingerprint consistency.
- A persisted terminal experiment is authoritative over a checkpoint's apparent status. A persisted `running` attempt recovered after interruption becomes `uncertain` with explicit interruption details and inconclusive evidence; it is never treated as success or automatically redispatched.
- Lifecycle DB, checkpoint DB, artifact files and arbitrary operation side effects do not share a transaction. Exactly-once handler execution across arbitrary crashes is not claimed. If an operation has an external side effect in the gap before result persistence, its effect may be unknown and requires operator-specific reconciliation.

## Evaluation methodology and measurements

The deterministic harness is the existing focused pytest set, using fake planner/interpreter models with actual LangChain runnable wrappers where applicable, real `ResearchRequestService`, `ResearchLifecycle`, SQLite session store, `OperationRegistry`, and LangGraph SQLite saver. Assertions directly measure outcomes: valid/invalid plan routing, called handler sequence, remaining budget, experiment/evidence/decision/action counts and links, checkpoint `next` nodes, retained artifact digests, and cleanup results. These are software behavior measurements, not predictive or financial metrics.

On 2026-10-29 the lifecycle, service, adaptive-graph, record-schema and dynamic-composer focused command completed **72 passed**. The historical environment baseline recorded earlier in the recovery work was **600 passed, 3 skipped, 3 failed**; the three failures were adapter assertions expecting pandas `object` dtype while installed pandas returned `StringDtype`. That historical diagnosis is not a substitute for the final full-suite result, which is recorded in the changelog for this refresh. The three optional Ollama smoke tests are skipped unless `RUN_OLLAMA_SMOKE=1`; they are not live compatibility evidence.

No latency, token count or cost is reported: fakes do not provide trustworthy provider telemetry, and the local provider was not invoked. No test establishes market-data provenance, statistical calibration across regimes, hypothesis truth, tradability, or profitability.

## Operational limits

- Graph and lifecycle state transitions are recoverable but not distributed-transaction atomic.
- Concurrent SQLite writers are serialized by `BEGIN IMMEDIATE` and optimistic session versions; concurrent execution side effects are not exactly-once protected outside the lifecycle idempotency identity.
- Stable handler identity fingerprints use registered callable module/qualified name plus operation contract. They do not hash arbitrary deployed code bytes or external dependencies.
- Retained Parquet files are content checked on retrieval/commit/audit. Artifact retention policy beyond the configured local root and backups is deployment-owned.
- Structured output and provider exceptions are handled by the Stage 1/graph wrappers, but malformed output policies do not prove any model's planning quality.

## Final repository closure refresh (2026-10-31)

This section supersedes earlier recovery descriptions where they differ. The exact current full-suite and quality-check results are recorded here after the final code changes.

### Written audit checklist

- [x] Inspect lifecycle, request service, adaptive graph, records, executor, composer, dependency metadata, tests, and recovery documentation.
- [x] Reproduce the prior pandas 3 string-dtype failures and fix the artifact-reading boundary without changing numerical behavior.
- [x] Map persistence and side-effect boundaries; add a real child-process termination test at handler dispatch.
- [x] Recover ambiguous running execution as `uncertain`; stop the session, preserve evidence, consume reserved budget, and prohibit automatic redispatch.
- [x] Validate explicit operator adjudication without rewriting the uncertain experiment.
- [x] Serialize artifact cleanup and retained-reference commits; test the concurrent orphan deletion/reference commit race.
- [x] Reject symlink-resolved paths outside the artifact root; retain dry-run and opt-in deletion behavior.
- [x] Remove machine-specific default paths from tests and historical audit notes; add ignore rules, README setup, and CI workflow.
- [x] Verify all gates after final edits: focused suites, full pytest, Ruff, mypy, dependency consistency, and source-distribution build; record the unavailable local wheel build explicitly.

### Recovery boundary matrix

| Boundary | Evidence/test | Result and limit |
|---|---|---|
| Initial user request decision/action | Real adaptive graph success workflow | Session links and action creation are tested in-process; no process kill injected between each individual SQLite write. |
| Interpretation proposal and acceptance | SQLite saver close/reopen after interpretation in `test_sqlite_resume_after_interpretation_persists_decision_without_reinvoking_model` | Decision is persisted/resumed without a second interpreter call; close/reopen is tested, not a forced kill at every write instruction. |
| Accepted action and plan binding | Real graph continue/revise workflow plus fingerprint mismatch tests | Stable plan/idempotency identity is exercised; no atomic transaction spans graph checkpoint and lifecycle database. |
| Input artifact and running/budget reservation | Lifecycle execution tests and hard-kill child test | Input artifacts and reservation are persisted before handler call; hard kill observes reserved budget after restart. No forced kill at the exact artifact rename/DB commit boundary. |
| Handler completion and side effect before result persistence | `test_process_kill_after_handler_side_effect_recovers_uncertain_without_redispatch` | **Resolved and tested** for this representative boundary: the fake handler durably writes its marker and returns success; an executor subclass exits with `os._exit` before lifecycle output/evidence persistence. Restart records `uncertain`, budget remains consumed, and repeated request does not dispatch again. Arbitrary external effects remain unknown and require reconciliation. |
| Output artifact, evidence creation, final experiment commit | `test_trusted_execution_persists_artifacts_evidence_and_budget`; write-failure cleanup test | **Tested with a documented limitation**: normal commit and failed temporary write are covered; process kill between output artifact creation, evidence creation, and final session commit is not injected separately. Orphan artifacts are safe to audit later. |
| Lifecycle commit before action reconciliation | Graph SQLite checkpoint resume and action reconciliation tests | Persisted experiment status is authoritative; disagreement is rejected. Exact process-kill injection between lifecycle commit and reconciliation is not present. |
| Uncertain experiment to action-history reconciliation | `test_uncertain_experiment_reconciles_to_uncertain_action_history` | **Resolved and tested**: the accepted execution action is linked to the persisted uncertain experiment and becomes terminal `uncertain`, without changing the experiment or decision. |
| Action transition before graph checkpoint advances | SQLite graph close/reopen after execute/interpret tests | Resume uses persisted session/action records in covered cases; no process-kill injection at every checkpoint write boundary. |
| Unrelated concurrent running experiment | `test_targeted_recovery_leaves_unrelated_running_experiment_unchanged` | **Resolved and tested**: only the targeted experiment is made uncertain. |
| Duplicate identity and conflicting fingerprints | Service idempotency and graph dataset/registry mismatch tests | **Resolved and tested** for the tested request identity; external handler-level idempotency is not inferred. |
| Artifact cleanup against concurrent reference commit | `test_artifact_cleanup_lock_prevents_concurrent_reference_commit_race` | **Resolved and tested**: `BEGIN IMMEDIATE` spans reference scan/deletion, and commits acquire the same SQLite write lock before validating artifacts. |
| Atomic artifact writes, temp cleanup, historical references, digest/path checks | Lifecycle artifact tests | **Resolved and tested** for injected write failure, historical retention, missing/mismatch, traversal, symlink escape, dry-run, and opt-in deletion. SQLite and files still cannot commit atomically. |

### Status vocabulary

- `completed` is a terminal graph action whose persisted experiment succeeded.
- `partial` means the plan completed with conditional/skipped work and is not equivalent to success of every requested step.
- `failed` means the executor returned a known failure and the lifecycle persisted failure details.
- `uncertain` means the lifecycle had durably reserved and dispatched (or may have dispatched) a handler, but could not persist its outcome. It stops automatic continuation and redispatch. An append-only `UncertainExecutionResolution` records operator/application adjudication; the original experiment remains uncertain.
- `interrupted` is an action-history status for an interrupted execution, reconciled against an experiment with `uncertain` status. It is not evidence that the handler did no work.

### Recovery and publication dispositions

| Item | Status | Impact and remaining evidence |
|---|---|---|
| Unknown external handler outcome | **Tested with a documented limitation** | Safe behavior is at-most-once automatic dispatch with an explicit uncertain record; manual/domain reconciliation is needed before continuation. Exactly-once would require a handler-level idempotency or query contract and transactional integration with its side effect. |
| Graph/lifecycle/artifact multi-store atomicity | **Not resolved** | A crash can leave a checkpoint ahead/behind lifecycle state or an orphan file. Recovery reconciles persisted experiment/action identity; cleanup can remove proven old orphans. No distributed transaction is added. |
| Uninjected individual crash points | **Not resolved** | Output artifact-to-evidence, every graph checkpoint write, and every decision/action write are not individually killed/restarted. The representative process-kill test proves the handler ambiguity policy only at its precise point. |
| Artifact cleanup safety | **Resolved and tested** | Historical references, hashes, traversal, symlink escape, write cleanup, opt-in deletion and concurrent writer race are covered. Artifact root is assumed locally controlled; this is not a defense against a privileged actor replacing filesystem paths concurrently outside application locking. |
| Dataset/registry fingerprints | **Tested with a documented limitation** | Changes to in-memory dataset identity/registry contracts reject checkpoint resume. Fingerprints do not prove vendor data history, external file bytes unless included in prepared context, or handler code/dependency identity beyond declared fingerprints. |
| Pandas 3 string dtype compatibility | **Resolved and tested** | Bridge and adapter Parquet reads pin legacy string inference off at the read boundary. Values and string/object dtype expectations remain asserted. |
| Full Ruff style baseline | **Not resolved** | Full Ruff reports 365 findings: 268 E501, 45 I001, 14 E701, 10 UP042, 9 UP017, 6 UP037, 5 B905, 5 E402, 2 UP035, 1 E731. All 16 modified Python files pass full Ruff and formatting; the unused-name check passes repository-wide. Broad legacy cleanup was kept out of this focused pass. |
| Full source mypy | **Not resolved** | Full `mypy src` reports 33 errors in 14 files: 14 import-untyped, 3 import-not-found, 6 arg-type, 4 union-attr, 3 index, 1 assignment, 2 call-overload. The changed execution and research-record schemas pass. Full resolution needs pandas stubs, a vendor-aware import configuration, and typing work across unrelated modules. |
| Wheel packaging | **Tested with a documented limitation** | The source distribution build passes. The local wheel build is unavailable because the venv lacks `wheel`; isolated pip build dependency retrieval failed SSL certificate verification for PyPI, while the non-isolated attempt failed with missing `bdist_wheel`. No dependencies were installed. Rerun wheel build in CI or a network-enabled clean environment. |
| GitHub tracked-file audit | **Not applicable in this workspace** | `.git` metadata is absent, so staged/tracked status and remote cleanliness cannot be verified. `.gitignore` excludes local environments, databases, caches, editor files, and generated artifacts; verify against a real clone before publishing. |

The final focused Stage 5-7 run completed **146 passed, 3 skipped**. The final full suite completed **614 passed, 6 skipped, 9 warnings**. The six skips are three opt-in Ollama checks, two checks requiring a historical Project 1 panel/private environment, and the local Windows symlink case (symlink creation is denied by this account). The nine warnings are existing Pandas future concat-sort warnings in Project 1's regime robustness implementation.

The deterministic CI workflow runs Python 3.11, installs `.[dev]`, runs the Ruff unused-name check, schema mypy check, and pytest. It does not contact Ollama. The test defaults use the vendored Project 1 engine; external Project 1 checkout selection is explicit via `QUANT_PROJECT1_ROOT`. CI itself was not run from this workspace.

### Detailed unresolved issue register

| Issue and location | Why unresolved / attempt and evidence | Risk | Safest behavior now | Required future work |
|---|---|---|---|---|
| Cross-store crash atomicity in `ResearchLifecycle.execute`, graph checkpoint nodes, and artifact storage | Lifecycle SQLite, LangGraph checkpoints, files, and handler side effects have no shared transaction. A real process kill was injected after a fake handler returned success but before lifecycle output/evidence commit; other boundaries are covered by normal and close/reopen tests, not individual process kills at every write. | A checkpoint, session snapshot, or orphan file can remain at a different commit boundary. A handler's external effect may already have happened. | Reconcile from persisted experiment/action records; mark unknown outcomes `uncertain`; consume reserved budget; never auto-redispatch; keep artifact cleanup dry-run by default. | Add durable outbox/handler idempotency or query contracts and targeted kill tests for selected remaining boundaries. A distributed transaction is outside this repository's scope. |
| Full lint/type baselines | Full Ruff has the 365 findings above. Full mypy has 33 errors in 14 files. This pass checks all modified Python files cleanly, plus repository-wide `--select F` and mypy on the changed schemas. | Broader source style and type problems remain outside tested modified paths. | CI gates targeted Ruff unused-name checks, core schema typing, and deterministic pytest; broad failures are documented rather than suppressed. | Separate repository-wide cleanup: import/line formatting and type work, including pandas stubs and vendor import configuration. |
| Local wheel build and package registry access | Non-isolated `pip wheel` failed with `invalid command 'bdist_wheel'`; isolated build dependency retrieval failed SSL certificate verification. The source distribution build passed with local setuptools. | A wheel was not verified in this environment. | Preserve declared build requirements (`setuptools`, `wheel`); CI will install the project in a clean environment. | Re-run wheel build in CI or a network-enabled clean environment. |
| GitHub tracked-file and remote audit | `.git` metadata is absent, so `git status` and `git ls-files` are unavailable. Source/docs scans found no common secret patterns or machine-specific paths outside ignored local folders. | Cannot determine whether ignored/generated files are already tracked in the publishing clone or whether a remote is configured. | `.gitignore` excludes local databases, artifacts, caches, environments, editor files and temporary outputs. No push or remote changes were made. | In the real clone, check `git status`, inspect tracked ignored/generated files, and run the hosting platform's secret scan before publishing. |
| External data and live provider behavior | Historical Project 1 panel/private environment and Ollama were not available; three provider checks remain opt-in. | Historical-data compatibility and live provider behavior are not validated here. | Synthetic vendored workflows and fake model tests run without network/provider access. | Run historical-data and local Ollama smoke checks only in a provisioned environment with reviewed data/model settings. |

