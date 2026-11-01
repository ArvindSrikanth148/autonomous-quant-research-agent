# Phase 5 Part 1: Research-State and Evidence Model

## Scope

Part 1 adds validated, JSON-serializable contracts for a research session, experiment, evidence, and conclusion. It defines records only. The legacy `ResearchState`, `ExperimentPlan`, hypothesis schema, operation registry, and executor remain available and keep their existing behavior.

## Records and relationships

- `ResearchSessionRecord` is the session snapshot: version, objective, dataset references, hypotheses, experiments, evidence, assumptions, uncertainties, limitations, unresolved questions, conclusions, remaining budget, and stopping conditions.
- `DatasetReference` carries an optional URI, metadata, schema descriptions, quality findings, and an explicit `verified` / `unverified` / `unknown` provenance status. Unknowns remain null or explicitly listed; they are not treated as verified.
- `ExperimentRecord` embeds the validated `ExperimentPlan`, names trusted operation IDs and input datasets/artifacts/schema, records parameters, status, timestamps, outputs/metrics, validation results, failures, evidence IDs, and reproducibility status. A record marked reproducible must name retained input artifact IDs, reference those artifacts as retained, and include a configuration digest and code version.
- `EvidenceRecord` links to one originating experiment and one or more hypotheses. It separates a JSON result/metrics/provenance from optional interpretation and records evidence type, stance, assumptions, limitations, and uncertainty.
- `AnalyticalConclusion` is a separate interpreted claim supported by evidence IDs. Session validation checks ID uniqueness and all dataset, hypothesis, experiment, evidence, and conclusion references, including support/contradiction consistency.

Example: a hypothesis can be `testing`; an observation record can state `stance="supports"` while its interpretation says that the sample is too small to establish predictive value; a low-confidence conclusion can reference that evidence and retain its limitations. This makes the observation, interpretation, and conclusion distinct machine-readable fields.

Pydantic v2 supplies JSON Schema with `ResearchSessionRecord.model_json_schema()`. Records round-trip through `model_dump_json()` / `model_validate_json()`. Plans and summaries must be JSON-serializable; tabular outputs belong in artifact references rather than embedded pandas objects. The existing executor's `ExperimentRunResult` is run-time output and does not persist input artifacts or guarantee reproducibility.

## Primitive taxonomy

`quant_agent.research.primitives.list_research_primitives()` builds the current trusted registry and includes the real registered input/output contracts for each mapped operation. It does not create operation IDs or plan workflows.

| Primitive | Support | Representative registered operations / gap |
|---|---|---|
| OBSERVE | Supported | `p1.alpha.cross_sectional_ic`, `p1.conditional.date_state_ic`, `p1.portfolio.returns`, `p1.risk.max_drawdown` |
| TRANSFORM | Supported | `signal.evaluate`, `p1.features.returns`, `p1.data.build_research_panel`, `p1.alpha.future_returns` |
| COMPARE | Supported | `stats.correlation`, `p1.conditional.compare_states`, `p1.risk.factor_regression` |
| MODEL | Partial | `model.fit_ridge`, `model.predict_ridge`; standardized linear Ridge only |
| TEST | Supported | IC/decay/conditional inference, `stats.permutation_test`, Project 1 placebo tests |
| DISCOVER | Unsupported | No registered capability proposes or searches hypotheses/signals; evaluation requires a supplied expression |
| EXPLAIN | Partial | Factor regression and interaction coefficients provide statistical attribution, not causal or natural-language explanation |
| VALIDATE | Supported | Chronological split/OOS evaluation and supported robustness/falsification operations |

Each returned operation entry includes actual required/optional input names, output keys, declared types, and the registry description. Missing mapped operations raise a catalog error rather than disappearing silently. Availability is based on the default trusted registries; adapter-specific operations may be deployment-dependent.

## Part 2: Controlled lifecycle

`quant_agent.research.research_lifecycle` provides initialization, validated retrieval, append-only note/evidence/conclusion updates, explicit stop/complete transitions, history retrieval, and trusted plan execution. Every persisted update revalidates the complete Pydantic reference graph and retained artifacts. SQLite stores the current snapshot and append-only snapshot/event history in one `BEGIN IMMEDIATE` transaction. `state_version` starts at zero and advances once per committed update; stale writers fail compare-and-swap rather than overwriting newer state.

Experiment status transitions are constrained (`planned -> running -> succeeded|partial|failed`, with planned cancellation/skipping supported); terminal states cannot be reopened. A plan with conditionally skipped steps is recorded as partial. Execution preflights the live registry, reserves one unit of budget with the `running` record before invoking the existing executor, and then calls `execute_plan`. A failure consumes the reservation and is recorded with failure details and inconclusive execution evidence. A process interruption leaves a recoverable `running` record; `recover_incomplete()` closes it as failed and does not refund the reservation.

The store writes input and tabular output artifacts as Parquet under the configured artifact root using temporary files plus atomic rename. It records SHA-256 digests and rejects path traversal, missing files, and digest mismatch. SQLite and the filesystem cannot share one transaction: a crash before state commit can leave an unreferenced artifact, while a crash after budget reservation is recovered as failed. Back up the database and artifact directory together. No retention or garbage-collection policy is supplied.

Only `max_experiments` and `max_failures` are executable stopping rules; budget exhaustion is always enforced. Existing free-text `stopping_conditions` remain descriptive and are never interpreted as executable rules. Successful execution creates `observation` evidence with `inconclusive` stance; it never changes hypothesis status or automatically supports a claim. Contradictory evidence and conclusions append without deleting prior records. The lifecycle exposes the existing live primitive catalog.

Configuration digest, package-version label, plan, operation IDs, input snapshot, results, metrics, timestamps, and artifact references are captured. Reproducibility stays `partial`: exact source revision, locked dependencies, source-data provenance, and long-term artifact retention are not established. No adaptive loop, natural-language capability inference, or new analytics were added.

### Part 2 exit assessment

The Part 2 deliverables are implemented and exercised: structured state and evidence provenance, live trusted-operation mapping, transactional version history, lifecycle transitions, artifact checks, executor integration, budget/stopping gates, and interrupted-run recovery. Completion is bounded by the explicit limitations above: no cross-resource transaction between SQLite and files, no retention/backup service, no source revision or dependency lock capture, and free-text stopping conditions remain non-executable. These limits do not prevent the structured lifecycle exit gate, but they prevent a claim of full reproducibility or autonomous research control.

## New files

- `src/quant_agent/schemas/research_records.py` — required typed, validated records and relationship checks.
- `src/quant_agent/research/primitives.py` — required live-registry-backed taxonomy and contract projection.
- `tests/unit/test_research_state_records.py` — focused schema, reference, serialization, and mapping tests.

Phases 0–4 behavior was not intentionally redesigned.
