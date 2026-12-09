# Current Status and Roadmap

## Phase 3F.8 implementation status

The adaptive live CLI now has separate LLM2A scientific interpretation and LLM2B research strategy stages. LLM2A's accepted, evidence-referenced interpretation is persisted before LLM2B runs, so a strategy validation/provider failure does not erase it. LLM2B chooses a direction or stop using only exact packet-local evidence, uncertainty, limitation, capability and resource references; canonical ResearchDesign generation remains LLM1's responsibility. The legacy combined graph path remains for callers that do not supply a strategist model.

Deterministic targeted verification passed **87 tests, 1 skipped** after adding regression coverage for both normal design and methodology-revision binding prompts; a separate compiler/request-service/state/binding run passed **54 tests**. Compileall, focused Ruff E9, CLI argument inspection and `.env` presence/ignore checks passed. The two authorized live sessions used three successful Groq requests and 13,473 reported tokens, but neither produced an accepted compilable design or executed an experiment. The first output used unsupported `@features.momentum_5d`; the second session's methodology revision omitted the `@` from `@signal:momentum_signal`. Its initial plan also proposed paired inference across provably disjoint date partitions, correctly rejected by the compiler. Both prompt gaps are corrected offline; the two-session limit is exhausted. LLM2A/LLM2B remain unverified with live outputs, and a distinct scientific reconsideration after an infeasible follow-up is still missing. The Phase 3F.7 pilot below remains historical evidence and is not overwritten.

## Phase 3F.7 current status

The prior disjoint-partition paired IC failure now has a deterministic compiler guard based on trusted observation intervals. It reports the selected resources and date ranges; same-partition and overlapping-date compositions remain accepted, subject to runtime checks for actual paired observations. LLM1 planning now encourages focused experiments and has a bounded, trace-preserving methodology revision path for actionable compile-time scientific incompatibilities. Failed execution without usable numerical results is not sent to ordinary LLM2 interpretation. The final focused regression set passed 102 tests with one existing Windows symlink skip.

The fresh live pilot `.local_runs/phase3f7-live-research-01/` completed with three provider requests and one successful trusted experiment. LLM2 correctly flagged that significance was not established, but its first continuation referenced unavailable real-market data; the bounded repair failed Groq strict-schema validation. No accepted interpretation or second experiment resulted. The first experiment, evidence and redacted traces are retained. No second live session was started because the remaining issue is model/provider structured-output reliability, not an offline-correctable deterministic integration defect. The submission command is executable but does not demonstrate a complete adaptive research loop.

## Phase 3F.6 continuation status — 2026-12-07 (supersedes earlier Phase 3F.6 status below)

The provider schema adapter, HTTPX trace path, early failure finalization, unique named-signal alias binding, completion allocation, and date-range context have deterministic regression coverage. The frozen CLI dataset is the preserved Phase 3F.5C synthetic panel; its stored-byte digest is in `data/demo_panel.metadata.json`. The latest targeted suite passed **152 tests with 1 Windows symlink-permission skip**.

Two live continuation sessions were attempted with the same objective and synthetic dataset. Session one made one request (4,967 reported tokens) and failed compilation because the generated split date preceded the dataset. The second request included a corrected temporal range; its six-template design compiled and passed `PlanValidator`, but execution failed when paired IC comparison received disjoint discovery and validation dates. Two LLM2 calls (3,815 and 3,227 tokens) could not produce an accepted continuation: the first lacked required evidence references and the repaired candidate named `execution_successful` as additional data, which is not an available dataset resource. Across both sessions, four requests used 17,358 provider-reported tokens and 27,571 conservatively reserved task tokens. One experiment record exists, with failed execution and no computed results. The two-session authorization is exhausted. The integrated autonomous research demonstration is **not submission-ready**. See [Evaluation and findings](EVALUATION_AND_FINDINGS.md) for details and preserved traces.

**Next:** before any separately authorized live evaluation, address the trusted composition/contract issue that permits `compare_ic_evaluations` to bind disjoint temporal partitions, and strengthen interpretation handling for failed execution. Do not infer scientific reliability from passing mocked integration controls. Preserve the six-template limit and synthetic-data caveats.

## Implemented

- Trusted operation registry, deterministic plan validation and execution, including Project 1 adapters.
- `ResearchDesign` schemas and six-template default scientific registry, with trusted compilation to `ExperimentPlan`.
- Bounded signal-expression AST and ordered return, volume and volatility feature transforms.
- SQLite research lifecycle, evidence/artifact records, checkpoints and recovery support.
- Opt-in request-service planning modes and a LangGraph adaptive workflow with evidence interpretation and continuation validation.
- A broader expanded scientific template catalog exists for explicit development use; it is not the six-template default.

## Verified boundaries

Before cleanup, the complete deterministic baseline in `.venv` passed **955 tests, skipped 8 and emitted 10 warnings**. After consolidation, the retained suite passed **876 tests, skipped 8 and emitted 9 warnings** (884 collected). Selected model-generated designs have passed provider/schema checks, compilation, trusted execution and independent numerical verification. This is evidence of individual compositions under frozen synthetic fixtures, not a reliability rate for general research requests. The full history and failure classifications are summarized in [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

The source-less ResearchDesign representation and Phase 3F.5 evidence-reasoning interface are evaluation-only. Phase 3F.5 deterministic preflight and 9 focused tests passed. A repeated authenticated HTTPX models request returned 200 and listed the requested Groq model. The four-attempt Phase 3F.5 run ended with F1 response lost by runner instrumentation, F2 schema-invalid, F3 rejected for an unsupported feasibility claim, and F4 truncated at the fixed completion limit. No retry, follow-up execution or adaptive episode ran. Phase 3F.6 is not authorized by these results.

Phase 3F.5B's initial F1 response-capture failure remains preserved as a historical, unassessable attempt. A separately authorized continuation replaced the event-hook path with non-streaming HTTPX response capture and passed 42 focused Phase 3F.5B/3F.5 tests plus 25 ResearchDesign compiler/operation-contract tests. Four interpreter requests (F3, F2, F4, F1) were captured: 20,359 tokens total. F3, F4 and F1 chose stops, with evidence-fidelity caveats for unsupported p-value claims in F4/F1; F2 failed canonical evidence-reference validation and proposed a follow-up blocked by missing group data. No continuation was accepted, so no planner call, compilation, execution or adaptive episode ran. Estimated historical plus current accounting is 138,804 tokens; provider daily remaining quota was not visible. See the 3F.5 report for the preflight, individual traces, assessments and ledger.

## Immediate next steps

Phase 3F.5C preserved new G1/G2 prompts and traces. The G1 interpreter failed canonical evidence motivation and made an unsupported p-value claim in free text; G2 was truncated at the provider completion ceiling. Neither produced an accepted handoff; no planner or new experiment ran. Evidence-fidelity safeguards remain evaluation-only and do not guarantee prose validation. Phase 3F.6 is not justified. See the [updated Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md).

1. Preserve all Phase 3F.5, 3F.5B and 3F.5C prompts, schemas, evidence and traces, including uncaptured or truncated attempts.
2. Address free-text numerical claims with an explicit scientific-review boundary; structured metric references alone do not validate unrestricted prose.
3. Do not consider an integrated adaptive pilot until an evidence-grounded continuation, independently constructed methodology, execution and independent verification have all passed.
4. Maintain independent review of scientific scope, statistical interpretation and resource bindings even when compilation succeeds.

## Unresolved questions

- Can the model identify meaningful evidence-linked uncertainty and select a materially distinct follow-up without a fixed continuation policy?
- Does the current production interpretation boundary need simplification after live evidence exists? It has duplicate next-question/context fields and stop synthesis currently uses a separate call.
- How should the system validate point-in-time feature availability and target/horizon provenance for real datasets?
- Which additional templates are justified by independently accepted research workflows, rather than operation count alone?

See [Phase 3F.5 results](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) for the connectivity reconciliation, live outcomes and preserved traces; do not treat the limited run as evidence of general model reliability. See [Development and testing](DEVELOPMENT_AND_TESTING.md) for local verification commands.

Phase 3F.5D evaluated a smaller evidence-interpretation contract against frozen G1/G2 cases. Both Groq GPT-OSS 120B responses completed, using 8,499 tokens total; the schema was 59.43% smaller and prompts 11–15% smaller than 3F.5C. G1 passed canonical validation but exceeded the conditional-analysis method's inferential scope. G2 gave a defensible stop and numerically consistent paired comparison, but an evaluator validator rejected limitation descriptions allowed by the contract. There were no planner calls or new evidence. The result does not justify Phase 3F.6; keep the compact contract evaluation-only and preserve the G2 validator mismatch as observed. See [Phase 3F.5 results](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md).

## Phase 3F.6 status — 2026-12-06

The opt-in adaptive CLI and bounded Groq provider path are implemented, with a two-experiment pilot ceiling, offline replay, exact-resource operational correction, local session/report/trace outputs, and hosted tracing disabled. Final focused regressions passed **110 tests, 1 skipped**. One authenticated non-inference model-list request returned 200 and listed `openai/gpt-oss-120b`.

The one live pilot request was rejected by Groq before generation because the canonical ResearchDesign schema contains an ambiguous `SignalExpression.operator` `anyOf`. Usage is one attempted provider call and zero reported tokens; no experiment, hypothesis, evidence, interpretation, follow-up, correction, or scientific conclusion was produced. No retry or further live inference is authorized or performed. The saved session is a failed, zero-experiment provider-compatibility trace, not a successful demo. The earlier stale “live inference is blocked by Cloudflare” descriptions apply only to prior attempts; this run's connectivity succeeded and its blocker is schema compatibility. See [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

**Roadmap:** first make a provider-only schema adaptation that preserves canonical Pydantic validation and pass deterministic provider-schema compatibility checks. Review and complete the broader scripted runtime preflight. Any new live request requires separate authorization; do not replay Phase 3F.6 as a successful experiment. The project is not yet ready to demonstrate a live autonomous research loop.

## Phase 3F.8 continuation status — 2026-12-08

Deterministic reference normalization now handles both preserved historical provider responses, including the methodology-revision path, without weakening paired-period compatibility. LLM1B preservation now uses a revised candidate when correcting its missing signal leaf. LLM2A metric input and persistence contracts use scalar nested metric paths. Final focused verification passed 149 tests with one Windows symlink-permission skip; focused Ruff E9, compilation and `git diff --check` passed.

Two authorized fresh live sessions are complete. Session 01 executed one synthetic predictive-association experiment, but LLM2A and its bounded repair were rejected and LLM2B was not reached. Session 02's planner selected a minimum cross-sectional sample of 30 for a 24-entity dataset; trusted execution failed with no eligible dates. Total fresh usage was four requests, 15,416 provider-reported tokens and 26,118 conservative reservations. Do not start another live session under this task. The end-to-end adaptive demonstration remains incomplete; see [Evaluation and findings](EVALUATION_AND_FINDINGS.md) for numerical verification, trace locations and the tested CLI command.
Phase 3F.5E tested a bounded planner-feedback loop. LLM1 recognized that the significance-of-difference question exceeded the group-summary method, but an evaluation-schema defect blocked its first response. LLM2 then proposed descriptive group ICs, and LLM1 selected the matching method; unsupported resource references prevented canonical conversion. No execution or new evidence resulted. Three calls used 16,656 tokens; 126 focused tests passed after correcting the evaluation schema. Keep the work evaluation-only and do not start Phase 3F.6. See the [Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) and [3F.5E artifacts](../tests/.pytest-phase3f5e-feasibility/).
## Phase 3F.5F update — 2026-12-06

The 3F.5E resource-binding failure was operational. The model prompt exposed `R_DATASET_PANEL` as an interpreter alias without showing how it mapped to `@dataset`, and bare feature names passed the provider schema even though canonical conversion rejected them. The saved design was recovered offline by exact alias normalization and independently executed; this is a counterfactual, not a rewritten historical score. Saved-candidate LLM1B repeated the malformed representation, so it added no value beyond normalization.

A fresh LLM1 call chose the appropriate descriptive conditional association and exact volatility group with canonical dataset/signal references but omitted the required signal leaf. One conditional LLM1B correction supplied the exact existing `reversal_3d` feature leaf. The corrected design compiled, passed `PlanValidator`, executed, and matched independent numerical checks. This achieved the first model-selected handoff-to-execution milestone, with correction. The synthetic group means are descriptive and do not establish between-group significance.

The three Groq free-tier calls used 14,451 tokens total; the sandbox-blocked local socket invocation used none. The focused tests passed **113**. Keep the adapter and correction evaluation-only. A bounded, separately authorized Phase 3F.6 integrated pilot is now a justified next step, but was not started in this task. See [the updated Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) and [Phase 3F.5F artifacts](../tests/.pytest-phase3f5f-resource-binding/).

## Outstanding live-development verification

The corrected LLM2A metric-reference contract still needs a successful live verification. Unsupported statistical claims in unrestricted text need further review, and data-aware cross-sectional feasibility checks remain outstanding. Live LLM2B strategy selection is unverified. The workflow also lacks a verified distinct scientific reconsideration after an infeasible follow-up, and a complete live multi-experiment adaptive loop remains unverified. The prepared offline university demo must not be presented as resolving these gaps.
