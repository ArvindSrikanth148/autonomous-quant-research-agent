# Architecture

## Phase 3F.7 composition and failure controls

The compiler propagates observation date bounds alongside dataset, target, horizon, alignment and partition provenance. A paired IC comparison is rejected before plan submission only when the two bound intervals are provably disjoint; potentially overlapping resources proceed to the existing runtime common-date and sample-size checks. Persisted daily IC artifacts carry the source partition and observation bounds so later designs can use the same compatibility boundary.

An actionable scientific composition incompatibility may receive one bounded methodology revision in the existing `ResearchRequestService` planning boundary. The revision may change methods and bindings but must preserve the selected question and hypothesis; original and revised designs, feedback and response are traced. The established operational correction remains limited to representation defects. Failed execution without numerical results finalizes without invoking the ordinary evidence interpreter, while its lifecycle record and consumed execution budget remain intact.

Phase 3F.7's live session successfully executed and persisted one momentum association experiment. LLM2 identified the significance limitation but could not produce an accepted continuation: unavailable real-market data was rejected by deterministic resource validation, and its bounded repair hit Groq's strict JSON-schema validator. No second session was run. See the saved [live session report](../.local_runs/phase3f7-live-research-01/report.md).

## Phase 3F.6 provider boundary and current live status

The opt-in adaptive CLI sends strict structured requests through the bounded synchronous HTTPX Groq transport. `provider_design.py` adapts the canonical ResearchDesign JSON schema and wire representation; provider output is converted back and validated by the canonical Pydantic schema before compilation. This boundary retains canonical scientific validation. A uniquely named signal definition may satisfy generic `@signal` references only when no primary signal is defined and exactly one named definition exists; ambiguous definitions are not guessed. Requests and raw HTTP responses are traced locally before parsing, and credentials are excluded.

The live path uses the actual LangGraph, compiler, validator, executor and lifecycle. A request-aware allocator budgets against the serialized request and schema, the observed 8,000 TPM limit, and a protected future-interpreter reserve; sequential requests are paced and provider retries remain disabled. The CLI persists raw responses before parsing. The planner receives a trusted timestamp range and must place a temporal split inside it. The Phase 3F.6 paired-comparison failure has a Phase 3F.7 compiler guard; see above and [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

## Runtime flow

The application accepts a research request, selects a configured planning path, validates the resulting experiment plan against trusted capabilities, runs registered operations, and records the experiment and evidence through the research lifecycle. The default `ResearchRequestService` planning mode is `direct_dag`; opt-in modes are `intent_compiler`, `research_design`, and `decomposed_research_design`. These modes coexist as selectable implementations. Evaluation results do not imply that every mode has equal reliability.

```text
Research request
      |
      v
ResearchRequestService / LangGraph
      |
      v
Planner mode -> trusted operation/template registry
      |
      v
ExperimentPlan -> PlanValidator
      |
      v
ExperimentExecutor -> registered handlers only
      |
      v
ResearchLifecycle -> experiment, evidence, artifacts, decisions, checkpoints
      |
      v
Interpretation -> validated continue/revise/stop decision
```

Model output is data. It is validated and translated into the canonical plan; generated Python is not executed. `OperationRegistry` provides the available trusted operations and their input/output metadata. Project 1 operations enter through the composable adapter. Template expanders lower scientific nodes into `OperationStep` DAG nodes.

## Planning representations

`ResearchDesign` is a compact, versioned scientific graph. It carries a question, optional hypothesis, bounded `SignalExpression` trees, named signals, a sequential whitelist of feature transforms, packet-local memory references, and labeled template analyses with semantic inputs. Supported references include `@dataset`, `@features`, `@signal`, `@signal:NAME`, invocation-local artifact aliases such as `@artifact:A1`, and prior analysis ports such as `association.ic_observations`. The compiler resolves labels and artifact bindings; it does not make missing scientific choices for the model.

`ResearchDesignCompiler.compile_research_design()` checks template/operation availability, unique analysis labels, required ports, parameter contracts, source compatibility, feature availability, target/identity leakage and port compatibility. It expands trusted handlers into a canonical `ExperimentPlan`. `PlanValidator.validate_plan()` checks registered operation IDs and inputs, references and producer outputs, known type/role compatibility, dataset features, step limits and required capabilities. Runtime checks still matter when a contract leaves a type or alignment fact unknown.

`ScientificTemplateRegistry()` returns the six-template default catalog. `expanded_catalog()` adds five development templates; those additions are opt-in and are not silently part of the production default. The separate `OperationRegistry` has broader primitive coverage than the template catalog.

## Trusted execution and artifacts

`ExperimentExecutor.execute_plan()` topologically orders steps, resolves explicit output references, applies execution context, and calls only handlers registered in the trusted registry. Each operation returns structured outputs and runtime metadata. The executor enforces execution bounds and records failure state rather than invoking arbitrary model code.

`ResearchLifecycle` stores versioned SQLite records for sessions, experiments, evidence, hypotheses, decisions, budgets, checkpoints, and artifact metadata. Artifact descriptors retain identity, hash, type, semantic role, lineage and dataset context; lifecycle audit/reconciliation verifies on-disk content against persisted metadata. Cross-session artifact discovery is available through lifecycle/catalog APIs, while model-facing packet aliases are scoped to an invocation and resolved by trusted code.

## Adaptive research and persistence

The live adaptive CLI uses three model boundaries. **LLM1** receives the current objective, scientific state and resource/capability context and proposes a `ResearchDesign`; Python normalizes references and compiles the design. **LLM2A** receives the completed experiment's methodology, scope, trusted outputs and relevant prior findings, and returns only hypothesis assessments, evidence-linked findings, uncertainties and limitations. Its `ScientificInterpretationRecord` is validated and persisted before strategy selection. **LLM2B** receives that accepted interpretation, the remaining execution budget and packet-local references to available capabilities/resources; it returns continue/stop, a question, rationale and those exact reference choices. Python validates and resolves references, constructs the existing canonical lifecycle decision and routes the workflow. LLM2A cannot select the next investigation, and LLM2B cannot rewrite findings or specify executable methods. The old combined interpreter boundary remains available for backward compatibility when no strategist model is supplied; the live CLI supplies both roles explicitly.

The provider-facing LLM2 contracts are compact and separate from canonical lifecycle models. Findings cite evidence and metric references; Python resolves numerical values from persisted evidence. A strategy continuation must cite an accepted uncertainty, available capability and available resources, and may not repeat the current or earlier question. If strategy fails validation after its single repair, the already persisted LLM2A interpretation remains available for factual finalization. The current implementation has bounded LLM1 conditional correction and methodology-revision paths; a distinct scientific reconsideration of an infeasible follow-up proposal is not implemented yet.

The LangGraph adaptive workflow coordinates planning, validation, execution, interpretation, continuation, termination and recovery. The graph checkpoints state and records evidence through the lifecycle. Continuation proposals are checked against budget, available data and capabilities. Finalization can use the accepted interpretation directly, avoiding an additional synthesis request in the live CLI. Exact plan-signature detection canonicalizes step IDs and ignores random-seed-only changes; this prevents exact computational repeats but is not semantic novelty detection.

`ResearchKnowledgeState` contains structured findings, hypothesis assessments, unresolved questions, assumptions, blocked proposals and follow-up candidates. `ResearchMemory` provides bounded lexical retrieval and exact normalized design fingerprints. It does not prove semantic equivalence or automatically determine scientific novelty.

`python -m quant_agent.research.run --mode live` is an opt-in CLI over `ResearchRequestService(planning_mode="research_design")`, the existing adaptive LangGraph, SQLite lifecycle, trusted compiler/validator/executor, and a Groq provider. It allows up to two experiments in the pilot, uses deterministic final-report synthesis from accepted interpretation to avoid an additional model role, and uses the persisted hypothesis produced by the initial design. A single exact operational correction is eligible only for an unambiguous omitted feature leaf. The CLI sets hosted LangSmith tracing off and records session, trace, manifest and report files under `.local_runs/`.

The integrated workflow has not completed a live experiment. The Phase 3F.6 Groq request was rejected before generation because the provider does not accept the current `SignalExpression.operator` `anyOf` schema. Do not describe this opt-in path as a verified live autonomous workflow. Offline replay loads a saved session and executes its canonical plans without a model; an empty/failed session is not a successful research replay.

## Production and evaluation boundaries

The default request path, registries, compiler, validator, executor, lifecycle and adaptive graph are application code. `tests/evaluation/` contains opt-in research harnesses, including the direct ResearchDesign and source-less provider representations. The source-less adapter is not a production schema change. The Phase 3F.5 evidence-reasoning contract is evaluation-only and is not wired to lifecycle state. No evaluation-only model behavior should be described as deployed capability.

## Reproducibility and limits

Runs store plan/input/output identities and evidence provenance; dataset fingerprints and artifact hashes support audit. Deterministic fixtures verify software execution and calculations. Synthetic panels do not establish market validity, point-in-time data quality, causality, transaction-cost calibration or profitability. Data provenance and future-outcome alignment remain declarations that must be correct for a real dataset. See [Scientific capabilities](SCIENTIFIC_CAPABILITIES.md), [Evaluation findings](EVALUATION_AND_FINDINGS.md), and [Development and testing](DEVELOPMENT_AND_TESTING.md).

## Phase 3F.8 continuation correction boundary

Provider ResearchDesign output now passes through `normalize_provider_design_payload()` before canonical validation, including already parsed provider payloads and methodology revisions. The normalizer performs only exact, unambiguous representation changes (including a uniquely defined numeric feature signal and an omitted `@` on an exact signal name) and records original/canonical references. The existing LLM1B correction remains bounded to an explicitly identified missing signal feature; one correction allowance is shared across initial planning and methodology revision. Scientific incompatibility still invokes the separate bounded methodology revision, and the paired-date compatibility guard remains active.

LLM2A now receives flattened numeric leaf metrics with exact dotted references into persisted nested results. The exact direct-observation sentence contract is included in its prompt, and lifecycle/research-knowledge checks resolve those dotted paths against the cited persisted evidence. This fixes the former mismatch where a whole `step_results` mapping was exposed as one metric and then required verbatim as a direct observation. The mocked CLI regression verifies persistence before strategy selection. This does not establish live interpretation or adaptive reliability.
