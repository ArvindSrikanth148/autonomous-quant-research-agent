# Evaluation and Findings

## Phase 3F.8 — Interpretation and strategy decomposition

### Implementation and offline verification

The former combined LLM2 responsibility is split into LLM2A (scientific interpretation) and LLM2B (research strategy). LLM2A assesses the active hypotheses, produces evidence/metric-referenced findings, and records uncertainties and limitations. Python resolves metric references from trusted persisted evidence and durably records the validated `ScientificInterpretationRecord` before any strategy request. LLM2B receives that accepted record with available resources and capabilities, then proposes continue/stop and a follow-up question; it does not receive formula construction or method-selection authority. Exact packet-local references and repetition/budget checks are validated before the existing canonical decision/lifecycle path proceeds. If strategy fails, the LLM2A interpretation remains persisted.

The live provider schemas are `LLM2AScientificInterpretation` and `LLM2BResearchStrategyDecision`; they are materially separate from the retained canonical `ResearchInterpretation` lifecycle model. The older combined graph path remains for compatibility. The current CLI explicitly supplies the strategist, selecting the decomposed path. Deterministic checks passed: **74 tests, 1 skipped** for provider, decomposition contracts, adaptive graph, lifecycle and mocked CLI integration; **54 tests passed** for ResearchDesign compiler, request service, state records and bindings. The skip is the Windows symlink permission limitation. Compileall, focused Ruff E9, CLI `--help`, credential-presence-without-value, `.env` ignored/untracked and `git diff --check` checks passed. The mocked CLI integration exercises two synthetic numerical experiments and six mocked provider responses; it is not live inference evidence.

### Live evaluation status

The first authorized Phase 3F.8 session, `phase3f8-live-research-01`, made one successful HTTP 200 request to Groq using `openai/gpt-oss-120b`, temperature 0 and medium reasoning. Groq reported **3,044 prompt + 1,559 completion = 4,603 tokens**, including 1,124 reasoning tokens. The task ledger conservatively reserved **7,672 tokens**. The 4,000 completion-token limit was not reached; the response ended normally. The actual system and human messages were 2,058 and 8,078 bytes; the submitted ResearchDesign schema was 2,892 bytes. Rate headers reported an 8,000 TPM limit and 4,556 tokens remaining in the current short window, not a daily balance. The model returned a focused `momentum_5d` / next-day-return predictive-association experiment with a chronological partition and IC summary inference, but bound the signal input to `@features.momentum_5d`. That syntax is unsupported: `@features` names the transformed panel as a whole; signal ports must bind to `@signal` or `@signal:NAME`, while feature columns belong inside SignalExpression leaves. Canonical validation correctly rejected the proposal at `analyses.1.inputs`; compilation, validation, execution, interpretation and strategy were not reached. No experiment or scientific evidence was produced.

Offline inspection confirmed that the canonical validator and provider-to-canonical converter correctly reject the unsupported reference. The model-facing composition rule had not explicitly distinguished a whole-panel `@features` binding from a signal-expression feature leaf. This prompt-contract defect is now covered by regression. The first session and its full request/response traces are preserved. The post-correction targeted suite passed **87 tests, 1 skipped**; the skip remains the Windows symlink permission limitation. A second fresh live session was run under this offline-correctable-defect allowance.

#### Second live session: `phase3f8-live-research-02`

The initial LLM1 response passed provider-to-canonical validation and proposed a named `momentum_5d` signal, a temporal split, discovery and validation predictive associations, IC summaries, and a paired comparison between the two partition-specific IC series. The split was 2023-03-15, with discovery dates 2023-01-01 through 2023-03-14 and validation dates 2023-03-15 through 2023-05-30. The comparison template requires common dates, so the compiler correctly rejected this scientifically incompatible paired comparison with `SCIENTIFIC_RESOURCE_INCOMPATIBILITY` at `compare_ic`: the date intervals are provably disjoint. This was an incompatible model-selected method composition; no numerical operations were executed.

The bounded methodology-revision request attempted to preserve the question and hypothesis while dropping the paired comparison. Its second response had two defects on offline inspection: it wrote `signal:momentum_signal` without the required `@` prefix, so canonical validation rejected both signal bindings; and it removed the paired comparison while retaining the question about consistency across discovery and validation. Separate period summaries may support a descriptive consistency assessment, but this revision no longer supplies a paired difference. The invalid references prevented canonical acceptance. No further retry was allowed; both authorized fresh sessions have been used.

For session 2, request 1 had 10,658 bytes of message content and a 2,892-byte schema; request 2 (methodology revision) had 6,675 bytes of message content and the same schema. Each request had a 4,000-token completion allocation. Groq reported 5,435 tokens on request 1 (3,149 prompt, 2,286 completion, including 1,541 reasoning) and 3,435 on request 2 (2,316 prompt, 1,119 completion, including 480 reasoning). Both ended normally with HTTP 200. The CLI waited 59 seconds to obey TPM pacing before its second request. There was no provider failure or unknown token usage.

The methodology-revision prompt also lacked exact signal-alias syntax. This second offline-correctable prompt defect has now been fixed and regression-tested, but no third session is permitted. No experiment executed in either session; LLM2A and LLM2B were not invoked. Interpretation persistence and the strategy handoff therefore have mocked integration coverage only, not live-model validation.

#### Combined live accounting and outcome

Across both sessions: **2 sessions, 3 provider requests, 13,473 provider-reported tokens, 22,249 conservatively reserved task tokens**, zero unknown usage, zero provider retries, zero execution attempts and zero completed experiments. The task's 100,000-token and 14-request ceilings were not approached. The 8,000 TPM limit was visible in response headers, but a remaining daily quota was not. The live pilot did **not** establish the primary adaptive-workflow acceptance criterion or a successful submission-ready demonstration.

Across both historical and Phase 3F.8 accounting, precise remaining daily quota is unavailable from local records. Historical Phase 3F.7 usage was 8,082 provider-reported tokens and 20,722 conservatively reserved task tokens, with unknown usage for one failed HTTP 400 response. Earlier Phase 3F.5/3F.6 calls also consumed quota. The requested Phase 3F.8 cap is a maximum, not evidence of remaining provider quota. Do not treat the prior 200,000-token daily allowance as a live balance or assume a reset.

The tested CLI interface and requested pilot command are:

```powershell
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode live --dataset data/demo_panel.csv --objective "Investigate predictive usefulness and robustness of short-term signals in this dataset. Formulate and test meaningful hypotheses, investigate relevant uncertainties emerging from the evidence, and identify what conclusions can and cannot be supported." --max-experiments 3 --provider groq --model openai/gpt-oss-120b --session-id phase3f8-live-research-02 --output-dir .local_runs/phase3f8-live-research-02
```

The preserved dataset is `data/demo_panel.csv` with digest-checked sidecar `data/demo_panel.metadata.json`; it is synthetic. Required credential name: `GROQ_API_KEY`, loaded from ignored `.env`. The tested command is retained for reproduction, but it produces a failed session with zero experiments; it is not a successful demo. See `.local_runs/phase3f8-live-research-02/report.md` and the first session under `.local_runs/phase3f8-live-research-01/`. The latest methodology-revision prompt regression was run after the live calls; no inference was made against that final prompt correction.

### Schema footprint and call cost

Using minified strict provider JSON schemas, the legacy combined `LLMResearchInterpretation` schema is **4,031 bytes**, the new base `LLM2AScientificInterpretation` schema is **1,554 bytes**, and `LLM2BResearchStrategyDecision` is **850 bytes**. Runtime reference enums add evidence/resource-specific values. Smaller aggregate schemas do not establish lower total inference cost. A normal completed iteration now requires one LLM1 design call, one LLM2A interpretation call and one LLM2B strategy call (three calls versus two with combined LLM2); bounded corrections and revisions can add calls. LLM2A/LLM2B were not invoked live, so their actual prompt sizes, allocations and token costs remain unknown. The only live byte measurements are the three LLM1 requests above.

### Acceptance milestones

| Milestone | Phase 3F.8 result |
|---|---|
| A — Independent live scientific planning | Not achieved: two candidates were generated, but neither produced an accepted canonical and compilable design. |
| B — Initial successful numerical experiment | Not reached. |
| C — Accepted LLM2A interpretation | Not reached. |
| D — Interpretation independently persisted | Not reached live; durable persistence has deterministic test coverage. |
| E — Accepted LLM2B decision | Not reached. |
| F — Model-selected follow-up reaches LLM1 | Not reached. |
| G — Successful follow-up numerical experiment | Not reached. |
| H — Interpretation of follow-up evidence | Not reached. |
| I — Correct decision and research-session termination | Not reached; both sessions failed before evidence existed. |
| J — Submission-ready live CLI demonstration | Not achieved. |

No hypothesis, result, interpretation or follow-up evidence is claimed from these failed live sessions. Their request, response and allocation records remain under `.local_runs/phase3f8-live-research-0N/provider_traces/`.

## Phase 3F.7 — Scientific composition and adaptive pilot

### Offline corrections

- `compare_ic_evaluations` now receives trusted observation-date bounds propagated from dataset partitions through compiled IC outputs and persisted artifact metadata. The compiler rejects only provably disjoint input intervals with a structured resource-incompatibility error naming both references, partition roles and observed bounds. Same-partition and overlapping intervals remain composable; the executor still enforces the minimum of three usable paired dates.
- The trusted six-template descriptions now state key limits: conditional association is descriptive, temporal partitioning alone is not out-of-sample evidence, IC summary inference does not fabricate an uncomputed p-value, and paired IC inference requires common dates. LLM1 is instructed to select one focused investigation while retaining freedom over its scientific method and signal.
- The existing ResearchDesign planning boundary supports one bounded LLM1 methodology revision for an actionable scientific-resource incompatibility; it preserves the original question and hypothesis exactly and retains original/revised candidates, feedback and provider response in traces. Revision calls are accounted against the session cap, including blocked proposals. Operational correction remains a separate representation-only path.
- Failed executions without a successful or partial numerical result no longer go to the ordinary LLM2 evidence interpreter. The failed experiment and evidence record remain persisted, the attempt consumes lifecycle budget, and the workflow finalizes as failed.
- The CLI now allows up to three execution attempts; `--max-experiments` continues to count attempts, including failed attempts, and does not count rejected pre-execution designs.

Focused verification: the six-suite preflight passed **100 tests, 1 skipped**; after adding methodology-revision/trace regressions and fixing the failure path they cover, the relevant compiler/service/adaptive/HTTPX set passed **69 tests**. The skip is the existing Windows symlink-privilege case. Phase 3F.6 traces and scores remain unchanged.

### Live run: `phase3f7-live-research-01`

The existing CLI ran the actual Groq free-tier workflow with `openai/gpt-oss-120b`, temperature 0, medium reasoning, strict structured output, synchronous HTTPX and no SDK retries. It made **3 of 12 allowed requests**, reported **8,082 tokens**, and reserved **20,722 task tokens**. The third request returned HTTP 400 with no usage object, so its provider charge is unknown. Response headers showed the previously observed 8,000 TPM limit; they did not reveal a daily token balance. No second session was started.

LLM1 independently selected one focused momentum investigation. It proposed `momentum_5d`, `predictive_association`, and `ic_statistics_inference`. The design compiled, passed `PlanValidator`, executed, and persisted one successful experiment and evidence record. No methodology revision or operational correction was needed. The question asked about statistical significance, while the hypothesis asserted only positive daily IC. The selected IC-statistics template returned a t statistic but no p-value or confidence interval, so the design did not establish significance. This is a method-scope mismatch in the model-generated design, not a compiler defect.

Trusted execution reported 145 daily observations across 3,480 evaluated rows: mean Pearson IC **0.11343573329386251**, mean Rank IC **0.10844377811094452**, IC standard deviation **0.2046308745804479**, and t statistic **6.675176040141976**. An independent calculation from the preserved CSV reproduced all four values. These are synthetic-data results and do not establish market predictiveness, profitability, causality, or statistical significance under a declared inferential model.

LLM2's first response correctly stated that significance was unconfirmed and cited the positive mean IC. It then returned `continue` with a candidate requiring `real_market_returns`, which is absent from the supplied dataset. Canonical validation rejected it with `continue candidates must use available dataset resources`. The bounded interpreter repair asked it to stop and list the missing prerequisite. Groq then rejected the generated repair JSON because `established_findings[0].metrics` was an object where the strict schema requires an array. No accepted interpretation or follow-up was persisted; the workflow finalized as failed with one successful experiment retained. The raw response and failed schema generation are preserved in the provider traces. This is a model/provider structured-output failure; it is not grounds for another session to search for a preferred result.

The recent-usage reconciliation is conditional because Groq does not expose the organization’s remaining daily token balance. The latest earlier same-window estimate was about **31.2K** provider tokens (Phase 3F.5F reporting), followed by **17,358** in the Phase 3F.6 completion-capacity continuation, **5,765** reported in the Phase 3F.6 integrated continuation, and **8,082** in this run: about **62.4K known or estimated**, plus unknown charges for HTTP 400 responses. If all entries share the user-reported 200K window, the nominal remainder is about 137.6K before unknown charges; this is not authoritative. An older 138.8K estimate belongs to a different historical accounting point and cannot safely be combined without knowing the provider window. No assumption was made about an IST midnight reset.

Session report, persisted experiment/evidence, request bodies, allocations and raw provider responses are under [`.local_runs/phase3f7-live-research-01`](../.local_runs/phase3f7-live-research-01/). The single-session, two-success target was not achieved: one experiment succeeded; interpretation and evidence-driven continuation did not. The CLI command in the README is tested as an invocation, but it is not a successful adaptive research demonstration.

This is a consolidated record of significant architecture and model evaluations. It separates deterministic software verification, model-generated results, offline counterfactuals and provider failures. Rates from different fixtures or interfaces are not aggregated into a single success score.

## Phase 3F.6 completion-capacity continuation — 2026-12-07

This continuation used the preserved `data/demo_panel.csv` (3,600 synthetic rows, 150 dates, 24 entities, `future` target at one day; stored-byte SHA-256 `d12b5f8ab83c85dac6ccceb8e780f62dcbf1dac328746747222ce15ac2ca6ac2`). Provider was Groq free tier, model `openai/gpt-oss-120b`, temperature 0, medium reasoning effort, strict structured output, synchronous HTTPX and no retries. The original two sessions and their artifacts remain unchanged. This continuation's two new session directories are `.local_runs/phase3f6-completion-capacity-20261207/` and `.local_runs/phase3f6-completion-capacity-followup-20261207/`.

### Offline corrections and verification

- The provider-facing ResearchDesign schema and conversion boundary are reused from `provider_design.py`; the canonical schema remains authoritative. The six default scientific templates and all feature/method contracts were preserved.
- The provider request now reserves output tokens from exact serialized request and schema bytes, an 8% input margin with a 300-token minimum, the observed 8,000 TPM limit, a 75,000-token task reserve, and a 15,000-token protected future budget. ResearchDesign targets 4,000 completion tokens, with a 2,800 minimum (33% above the largest complete planner response observed in this pilot); interpretation targets 3,600. A 65-second request pace reduces burst pressure. Provider retries remain disabled; HTTP 429 stops the run. Actual response body/status/rate headers are saved before parsing.
- A prompt audit found the planner received the `Date` column but not the actual timestamp range. It now receives trusted minimum/maximum dates and an explicit requirement that any split date lie strictly inside that range. This fixed the first session's invalid 2022 split against a 2023 dataset.
- Removed established duplicate prompt content: generic signal alias text, duplicate artifact syntax, a repeated scope sentence, and boilerplate accepted-caller history. Dataset columns are represented as a name-to-type map. A concise hypothesis/analysis consistency instruction remains in the planner prompt.
- Targeted preflight command: `python -m pytest tests/unit/test_model_provider.py tests/unit/test_groq_http_structured_model.py tests/unit/test_research_run.py tests/unit/test_research_design_bindings.py tests/unit/test_operation_registry.py tests/unit/test_experiment_executor.py tests/unit/test_runtime_lineage.py tests/unit/test_adaptive_research_citations.py tests/integration/test_phase3f6_live_cli_httpx_integration.py tests/integration/test_research_request_service.py tests/integration/test_research_design_compiler.py tests/integration/test_compiled_research_workflows.py tests/integration/test_research_lifecycle.py tests/integration/test_adaptive_research_graph.py -q --tb=short` — **152 passed, 1 skipped**. The skip is a lifecycle symlink test requiring a Windows privilege unavailable in this environment. Focused Ruff passed for `run.py`, `model_provider.py` and the provider/CLI regression tests. Existing lint issues remain in broad legacy files; no broad cleanup was done.

### Live sessions and accounting

| Session | Requests | Provider tokens | Experiment result | Terminal status |
|---|---:|---:|---|---|
| `phase3f6-completion-capacity-20261207` | 1 | 4,967 | Planner proposed split `2022-01-01`, outside observed `[2023-01-01, 2023-05-30]`; compilation rejected it, so no experiment ran. | failed |
| `phase3f6-completion-capacity-followup-20261207` | 3 | 12,391 | One model-selected experiment compiled and passed `PlanValidator`, but execution failed at `stats.paired_ic_comparison`: discovery and validation partitions have no common dates. | failed |
| **Total** | **4** | **17,358** | **0 successful experiments; 1 failed execution record** | **failed** |

Conservative task reservations total 27,571 tokens (7,456 + 20,115). All four live requests returned usage; unknown usage was not treated as zero. The second session's LLM2 first response had empty evidence references and was repaired once. The repaired response asked to acquire `execution_successful` as additional data, which is not a dataset resource; canonical validation rejected it. No follow-up planner was called. There was no provider 4xx/429, credential failure, retry, operational correction or scientific reconsideration. No daily balance was available; rate headers showed the 8,000 TPM setting and requests were paced.

The first session's request body was 13,115 bytes (3,156 estimated input tokens); it allowed 4,000 completion tokens and Groq reported 2,858 prompt plus 2,109 completion tokens. In the second session, the planner request was 13,363 bytes with a 5,014-byte provider schema; Groq reported 2,927 prompt and 2,422 completion tokens. The two interpreter request bodies were 8,445 and 11,493 bytes; they used 1,973/1,254 and 2,647/1,168 prompt/completion tokens, respectively. These actuals show the larger completion allowance was available; the remaining blockers were invalid method composition and interpretation validation, not response truncation.

### Scientific and operational assessment

The second planner response selected `momentum_5d`, a March 15, 2023 discovery/validation split, and six analyses: predictive association on both partitions, discovery IC summary inference, paired IC comparison between the partitions, and liquidity-state conditional association. The split was valid and the graph compiled. Two scientific inconsistencies remain in that model-selected plan:

1. `compare_ic_evaluations` requires at least three common dates. Discovery and validation partitions are disjoint by construction, so paired comparison of those outputs cannot execute. The compiler currently allows this incompatible pairing; the execution error is `paired IC comparison requires at least three common non-missing dates`.
2. The hypothesis asserted no significant IC difference across liquidity states, but `conditional_association` supplies descriptive subgroup IC summaries. The selected graph did not include a valid inferential procedure for that no-difference claim. Compilation and `PlanValidator` did not reject this mismatch.

The first session's split-date problem was a prompt-context defect and was corrected before the second session. The disjoint-period comparison is a distinct scientific compatibility gap, not repaired in Python. The failed execution retained an evidence record without computed metric outputs; no independent numerical verification is possible or claimed. The output did not reach a meaningful LLM2 assessment of scientific results. Its failed-execution interpretation attempted to continue, then failed strict resource validation. Session termination was controller-enforced failure, not a model-selected stop.

### Tested CLI and milestones

The exact live command used for the second session was:

```powershell
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode live --dataset data/demo_panel.csv --objective "Investigate predictive usefulness and robustness of short-term signals in this dataset. Formulate and test meaningful hypotheses, investigate relevant uncertainties emerging from the evidence, and identify what conclusions can and cannot be supported." --max-experiments 2 --provider groq --model openai/gpt-oss-120b --session-id phase3f6-completion-capacity-followup-20261207 --output-dir .local_runs/phase3f6-completion-capacity-followup-20261207
```

It ran the actual CLI/LangGraph and genuine inference, but the same session ID is already present. For another separately authorized evaluation, use a new unique session ID and output directory; this continuation's allowance of two sessions is exhausted. Saved raw prompts, schemas, responses, rates, allocations and session records are under each session's `provider_traces/`, `trace.json`, `session.json`, `manifest.json` and `report.md`.

| Milestone | Result |
|---|---|
| A. Initial plan generated by LLM1 | Partial: generated a valid bounded ResearchDesign; included incompatible disjoint-date paired comparison and an unsupported inferential claim. |
| B. Initial experiment executed and independently verified | No: execution failed at paired IC comparison; no metric outputs. |
| C. Evidence interpreted by LLM2 | No accepted interpretation; execution-failure output failed resource validation. |
| D. Evidence-based follow-up selected | No: candidate was invalid and based on needing execution success, not a new scientific uncertainty. |
| E. Follow-up executed and verified | No. |
| F. Follow-up evidence interpreted | No. |
| G. Session terminated and reported | Yes, as failed; no scientific conclusion fabricated. |
| H. Live CLI exercised | Yes, genuine Groq inference via the actual LangGraph. |

The tested command can start live inference and uses the real graph, but the complete adaptive research loop was **not demonstrated**. It is not ready as a successful university submission demo. Remaining blockers: compiler-level compatibility checks for paired common-date comparison, deterministic or model-level enforcement that every scientific hypothesis condition has supporting analysis, and valid failed-execution interpretation/termination behavior. Any later live evaluation requires fresh authorization and must retain the same synthetic-data caveat.

## Planning, execution and adaptive workflow

Early deterministic DAG and operation-registry evaluations expanded the available trusted Project 1 procedures and demonstrated plan validation, reference resolution, execution and numerical regressions. The main recurring boundary is clear: broader operation availability does not itself provide the model with scientific contracts or prove that a selected combination answers the question. Phase 1/2 prompt and readiness diagnostics found that large operation inventories and history can burden model planning, while compact template-level interfaces reduce the exposed decision surface. Neither compactness nor schema validity alone establishes scientific reasoning quality.

Adaptive Qwen3 evaluations showed that the workflow can run and persist an initial synthetic association, produce evidence records and interpret it directionally. Follow-up planning repeatedly proposed duplicate analyses, unsupported operations/parameters or invalid input placement. Validators rejected invalid proposals; no full multi-experiment adaptive acceptance was established. Phase 1.5 Qwen3:4B interpretation recognized some descriptive results but proposed unavailable synthetic/external resources and failed correction. These were different prompts, fixtures and models; they are historical diagnostics, not controlled comparisons.

## Decomposed and incremental planning

Phase 3C found global method-graph generation unreliable across eight Qwen3:8B composition trials. Diagnostic conditions tested reasoning mode, natural-language methods and reduced structured interfaces. Natural-language stepwise reasoning was comparatively stronger than complete graph generation, but did not supply trusted executable bindings. Incremental planning was prototyped with Python-maintained symbolic graph state; it demonstrated the value of separating mechanical identities and references from model scientific decisions, but its inference cost and decision-level reliability did not establish it as a production replacement.

Phase 3C.3 and Phase 3D/3D.1 investigated operational reasoning and native tool calling. Tool calls improved the action protocol but did not remove the need for correct scientific choices, exact entities, formulas and bindings. The retained conclusions are: deterministic code should own IDs, dependency ordering and contract checks; the model still has to supply unsupported scientific judgments; and compilation success cannot substitute for semantic review.

## GPT-OSS 120B direct-design and composition results

Groq GPT-OSS 120B evaluations used strict JSON Schema, temperature 0, medium reasoning effort, bounded requests and synthetic panels. Phase 3F.3 received two of three responses: both were schema-valid, compiled, passed `PlanValidator`, executed and matched independent numeric checks; only one met the complete scientific rubric. B4 failed before a response, so it was inconclusive, not a reasoning failure.

- **C1:** built a valid five-day reversal feature and correctly bound it to `@features`, then added unrequested IC-statistics inference. Computation was correct, but scope overreach caused scientific rejection.
- **C2:** built `negate(return_3d)`, evaluated the generated feature panel and composed IC-statistics inference from the exact association output. It passed the frozen scientific and operational rubric on a synthetic panel. One accepted trial is feasibility evidence, not general reliability.
- **B2 offline counterfactual:** selected correct transforms/formulas and candidate-minus-baseline comparison, but both association panels pointed at `@dataset` rather than the generated `@features`; the scientific graph was not executed. A valid explicit `max_lag=0` choice was consequential and differed from the absent-parameter default. It remains a panel-binding failure, not a successful empirical comparison.
- **B3 equivalence-aware review:** a formula represented as a feature leaf was mathematically equivalent to the independently authored negated return feature. The original identity-based rejection was too strict; values and lineage are the scientifically relevant comparison. No unsupported equivalence generalization should be assumed beyond tested transforms.

Phase 3F.4 accepted two complete live designs: **B4**, paired reversal-minus-momentum comparison with correct identities and operand direction, and **D1**, independent short-term reversal association plus IC statistics. D1 chose a positive directional hypothesis although the request left direction open; it was treated as a testable proposition, not an empirical claim. **D2** returned provider HTTP 400 `json_validate_failed` with empty failed generation; scientific selection was unassessable. **D3** later returned the same structured-output error class, with an invalid `source` in its parseable candidate; no repair was scored. The exact reason for D2 truncation/schema rejection was not established.

Phase 3F.4B removed the redundant `ResearchAnalysis.source` field from an evaluation-only provider view while requiring explicit panel-port bindings. Deterministic round-trip and computational equivalence passed for 14 eligible saved designs, including negative controls. The offline D3 source-only conversion compiled, executed, matched independent numeric checks and passed its frozen checks. Its period-specific statistics remain descriptive: the active paired comparison cannot test disjoint periods. Two later D2/D3 client attempts failed with `APIConnectionError` before HTTP responses; no live capability conclusion follows from them.

## Phase 3F.5 evidence-reasoning preparation

Phase 3F.5 built four frozen evidence packets (F1–F4) for evidence interpretation, hypothesis assessment, uncertainty, follow-up novelty/feasibility and stopping. Trusted re-execution verified D1, B4, C2 and the offline D3 counterfactual. Its compact schema passed provider-schema preflight and focused tests passed 9/9. The earlier authenticated Groq models GET returned Cloudflare 403 Error 1010, but the same HTTPX request later returned 200 and listed `openai/gpt-oss-120b`; the old trace lacks headers, so the discrepancy's exact cause is unknown. The four authorized inference attempts were: F1 completion lost by runner instrumentation, F2 complete but canonically invalid (empty evidence-reference arrays), F3 canonical-valid but scientifically rejected for claiming unsupported rolling-window inference, and F4 truncated/rejected at the 3,000-token limit. F2/F3 reported 9,436 tokens total. There were no retries or follow-up executions. Phase 3F.6 is not justified. See [Phase 3F.5 results and trace index](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md).

The first Phase 3F.5B run stopped after its F1 response-capture failure and preserved that attempt. A separately authorized continuation replaced the SDK event hook with synchronous non-streaming HTTPX and passed mocked transport regressions. The four new interpreter responses were captured (F3, F2, F4, F1 order), with 20,359 actual tokens total. F3 produced a defensible stop; F2 failed citation validation and proposed a question blocked by a missing group column; F4 and F1 chose stops but included p-value claims absent from their evidence, and F1 misstated the availability of subgroup capability versus its missing data prerequisite. No continuation passed acceptance, so LLM1 was not called and no compile/execute/new evidence result exists. The final preflight reserved 35,413 tokens for four interpreters plus one planner and passed the task/daily-estimate/last-observed-TPM gates. Estimated historical plus current usage is 138,804, including prior conservative reservations; daily quota remaining is not provider-visible. Phase 3F.6 remains unjustified. Full prompts, schemas, responses, ledger and case assessments are linked in the final Phase 3F.5 report section.

## Phase 3F.5C evidence fidelity and resource-aware handoff

Phase 3F.5C added evaluation-only metric-reference checks, separate evidence and motivation links for untested explanations, registry-derived capability/resource views, and frozen G1/G2 synthetic fixtures. Offline checks passed 120 combined focused tests and 50 evidence/refinement regressions. Initial designs and three follow-up feasibility probes compiled, passed `PlanValidator`, executed and matched independent calculations. The 3,600-row synthetic data is not market evidence. One authenticated non-inference Groq models request returned HTTP 200 and listed `openai/gpt-oss-120b`.

G1 returned HTTP 200 (6,054 tokens) but failed canonical evidence-motivation validation. Offline review found an unsupported `p < 0.001` prose claim, a real-world-generalization uncertainty paired with subgroup analysis, and a claim of per-regime significance beyond the method's scope. No planner request was made. G2 returned HTTP 400 because the 2,900-token completion was truncated before required fields; usage is unavailable and the 6,392-character partial generation is preserved. No G2 planner request was made. The prompts and schemas were frozen; the reduced completion ceilings kept estimated charges below the observed 8,000 TPM. G1 actual plus G2 reservation is 14,001 task tokens; no new experiment or scientific evidence resulted. The numerical-evidence controls flagged prose for review but did not automatically stop the G1 unsupported claim. Phase 3F.6 remains unjustified. See [the Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) and [Phase 3F.5C traces](../tests/.pytest-phase3f5c-evidence-fidelity/).

## Conclusions and limits

1. Trusted compilation, validation, execution, lifecycle persistence and independent numerical verification are useful foundations and have broad deterministic regression coverage.
2. Strict structured output can fail at provider generation time and can also admit scientifically over-scoped but computationally valid plans. The two failure classes need separate reporting.
3. Explicit panel/feature bindings and source-less provider representation reduce ambiguity, but only if the model respects the scientific resource it selected.
4. Successful model-generated compositions are isolated feasibility demonstrations. Synthetic results are not market evidence.
5. Evidence-grounded continuation and justified stopping remain unaccepted: the Phase 3F.5 run produced no scientifically accepted case, and one response was lost to evaluation instrumentation.
6. The source-less interface and Phase 3F.5 contract remain evaluation-only. No experiment in these reports warrants a production planner replacement or a claim of autonomous quantitative research reliability.

## Phase 3F.5D compact decision-interface evaluation

The evaluation-only contract reduced required response fields from 49 to 20, lowered serialized schema size by 59.43%, and reduced the frozen G1/G2 prompts by 11.24% and 14.87%. The same deterministic preflight passed 146 combined tests; 62 focused Phase 3F.5B/C/D tests passed. Using Groq free tier `openai/gpt-oss-120b`, medium reasoning, temperature 0, strict structured output and no retries, both interpreter responses completed (8,499 tokens total). G1 passed canonical checks but proposed a significant volatility-group difference test that the active `conditional_association` procedure cannot perform. G2's paired statistics and stop decision were scientifically defensible, but its limitation reference format was rejected by a validator expecting bare IDs despite the prompt/schema permitting descriptions. There were no planner calls, retries, follow-up execution or new evidence. Thus completion improved in these two cases, but scientific acceptance did not; Phase 3F.6 remains unjustified. Full details and preserved traces are in the [Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) and [3F.5D artifacts](../tests/.pytest-phase3f5d-compact-decision/).
## Phase 3F.5E planner feasibility and bounded reconsideration

Using the frozen G1 handoff, LLM1 identified that group means are descriptively available but the active methods do not test a group difference. Its first structured response was blocked by an evaluation-only schema nesting defect, preserved without retry. The actual limitation was passed to LLM2, which reformulated the question as descriptive subgroup mean ICs; this response validated, though it restated supplied numerical values and its captured reasoning derived an unreported p-value. The final LLM1 call selected `conditional_association` for the revised question, but invalid panel/signal references prevented canonical conversion. No compilation, execution or new evidence resulted. Phase 3F.5E used three inference calls and 16,656 tokens; 126 focused tests passed after the schema correction. A strict G2 limitation-reference mapper resolved only exact trusted strings; the frozen G2 response still failed on one paraphrased limitation and its historical status remains unchanged. The interaction showed a useful reconsideration but did not produce an executable handoff. Phase 3F.6 is not justified. See the [Phase 3F.5 report](PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md) and [3F.5E traces](../tests/.pytest-phase3f5e-feasibility/).
## Phase 3F.5F resource binding and conditional correction

Phase 3F.5F completed the previously missing handoff-to-execution boundary on the frozen synthetic G1 case. Phase 3F.5E had exposed `R_DATASET_PANEL` in the interpreter-reference list but omitted its canonical crosswalk from the model-facing inventory; the provider schema accepted arbitrary reference strings, while canonical conversion rejected the alias and bare `reversal_3d`. The method and `volatility_state` group were correct. Exact evaluation-only normalization of the saved response produced an offline counterfactual that compiled, passed `PlanValidator`, executed, and matched independent calculations; this does not revise the historical 3F.5E failure.

Saved-candidate LLM1B repeated the malformed references and null signal, so deterministic normalization—not LLM correction—recovered that case. The fresh LLM1 selected the right question, conditional-association template, group and canonical references but omitted the signal leaf. Compilation raised `ScientificGraphError: Signal definitions are missing for ['@signal']`. With the exact feature identity supported by the question, prior frozen design and offered inventory, one conditional LLM1B supplied `reversal_3d` as a named feature leaf. The design preserved the scientific method and passed compilation, validation, trusted execution and independent numerical verification. Therefore Milestone C was achieved **with conditional correction**.

On the frozen one-day-horizon synthetic panel, each of three groups had 145 eligible dates and 1,160 observations. Mean daily Pearson IC was high −0.274174, low +0.043433, mid −0.028238; mean daily Rank IC was high −0.255665, low +0.046141, mid −0.041379. This is descriptive and does not establish significant between-group differences. Exactly three Groq free-tier inference requests used 14,451 tokens (reasoning included in completion), with no SDK retries. The focused regression set passed **113 tests**. Full prompts, schemas, provider traces and numerical outputs are preserved in [the Phase 3F.5F artifacts](../tests/.pytest-phase3f5f-resource-binding/).

This result supersedes the earlier “Phase 3F.6 is not justified” decision for the evidence available before 3F.5F. A separately authorized, bounded integrated Phase 3F.6 pilot is now justified; it was not launched here. Approach A should handle exact mechanical normalization first, while a single conditional correction can recover clearly typed, unambiguous representation errors. Neither supports general automatic scientific equivalence.

## Phase 3F.6 integrated workflow and CLI attempt

The opt-in runtime path was wired through the existing `ResearchRequestService(planning_mode="research_design")`, adaptive graph, trusted compiler/validator/executor, SQLite lifecycle, and the six-template default catalog. A Groq provider factory uses `openai/gpt-oss-120b`, medium reasoning, temperature 0, non-streaming synchronous HTTPX, zero SDK retries, a 2,100-token completion ceiling, 65-second request pacing, and hard ten-attempt/70,000-reserved-token caps. Live mode was limited to two experiments so an interpretation request could be budgeted after each execution. Initial startup failed before inference due to compiling an already compiled LangGraph object; that wiring was fixed and tested, and the same still-empty session was resumed. No provider request was repeated.

The single permitted authenticated non-inference Groq models request returned HTTP 200 and listed the exact model. The local `.env` credential was available without its value being printed; `.env` was ignored by `.gitignore` and not tracked. Historical usage was reconciled conservatively: approximately 16.7K reported before Phase 3F.5F plus 14,451 Phase 3F.5F tokens is roughly 31.2K if both belong to the same provider window. This is not authoritative remaining daily quota; Groq did not expose a daily balance. The last observed TPM limit was 8,000.

The first live ResearchDesign request received HTTP 400 before model generation. Groq rejected `/$defs/SignalExpression/properties/operator/anyOf` because its branches were not disambiguated by a required discriminator or exclusive key sets. Exact error was persisted in the session's blocked proposal and trace. The provider usage ledger reports one attempted call and zero prompt, completion, or total tokens. The SDK raised before returning a structured-response envelope, so the actual planner prompt/raw provider envelope was not captured; this is a trace-completeness defect. No automatic retry, correction, follow-up, additional model call, template change, or scientific result was made. A LangSmith client also attempted telemetry and received 401; the CLI now disables hosted LangChain/LangSmith tracing before model creation. No further live request was made.

The failed graph reached its failure finalizer without a persisted original hypothesis, so the lifecycle remained active and its final synthesis was not persisted. The CLI report/manifest now surface graph failure details rather than presenting the active lifecycle state as successful termination. The failed session artifacts are in `.local_runs/phase3f6-integrated-20261206/`: `session.json`, `trace.json`, `manifest.json`, and `report.md`. They contain zero experiments and zero evidence. The provider schema rejection means no hypothesis or methodology was generated.

Deterministic checks after the final wiring and trace changes: **110 passed, 1 skipped** across provider/budget, correction binding, CLI replay, adaptive graph, request service, lifecycle, operation contracts, and ResearchDesign compiler tests. Ruff passed for the new provider, binding helper, CLI and focused tests. The replay regression used a zero-experiment synthetic session and asserted that no provider client is created; this verifies CLI replay plumbing only, not replay of a successful live research session. The much broader 24-item scripted full-loop preflight was not completed. No live scientific accuracy, execution, independent numerical verification, adaptation, or termination judgment is evidenced.

| Milestone | Result |
|---|---|
| A. Integrated architecture and bounded CLI | Implemented opt-in; focused regressions pass. Full 24-item scripted preflight remains incomplete. |
| B. Live planner request | Attempted once; provider schema rejected before generation. 0 tokens reported. |
| C. Trusted execution and evidence | Not reached; 0 experiments and 0 evidence. |
| D. Adaptive interpretation and follow-up | Not reached; no LLM2 request or reconsideration. |
| E. Replay and submission demonstration | Offline replay plumbing tested; no successful session exists. Not ready as a live autonomous research demonstration. |

Critical milestone answers: the objective reached the provider request but produced no accepted LLM1 response; no experiment, LLM2 assessment, selected follow-up, correction, or scientific reconsideration occurred. No termination decision was made by the model; the run was provider-schema-failure enforced. The CLI help and replay command work, but the live one-command demonstration remains blocked on an offline provider-schema compatibility fix and renewed authorization for any subsequent inference. Do not use the presented synthetic panel's prior Phase 3F.5 findings as if they came from this session.

The currently documented one-day accounting estimate is about 31.2K/200K if the user-reported starting usage and Phase 3F.5F usage share a window; remaining allowance cannot be confirmed. Task usage for Phase 3F.6 was one provider attempt with zero reported tokens (plus one local startup failure with zero provider attempts). The hosted telemetry 401 is also part of this run's failure record.
# Phase 3F.6 integration continuation — 2026-12-07

## Integration correction

The original provider 400 came from submitting the canonical Pydantic ResearchDesign JSON Schema, whose recursive `SignalExpression.operator` Optional[Literal-union] was emitted as an ambiguous `anyOf`. The original live request's complete body was not captured, so that schema explanation is reconstructed from the runtime model and the exact provider error, not an exact historical request dump. The runtime now uses the application-level `GroqHTTPStructuredModel` and the evaluation-proven adapter in `provider_design.py`: the operator is represented as one nullable enum preserving every supported value; dynamic named mappings become strict named-entry arrays; omitted provider-only `source` is reconstructed from explicit panel bindings; and all outputs still pass canonical `ResearchDesign.model_validate()`. Strict-schema adaptation closes object properties without dropping their names. The production canonical schema and expression limits were not weakened.

The runtime used to follow an SDK structured-output path unlike the prior evaluation's direct synchronous, non-streaming HTTPX path, which could fail before saving the request/response body. The live CLI now uses HTTPX directly, writing sanitized request content before submission and raw response/status/rate headers before parsing. Retries are disabled. Usage is reported only when returned by Groq. This lets schema errors, generation errors, truncation, malformed output, canonical validation and transport failures be recorded at the actual stage.

The initial historical session also exposed a lifecycle edge case: failure before any hypothesis led final scientific synthesis to raise “requires a persisted original hypothesis”, leaving lifecycle status active. `ResearchLifecycle.fail()` and the graph's failure-finalization path now record terminal failure and skip scientific synthesis when no hypothesis/evidence exists. The original historical trace was preserved unchanged; both fresh continuation reports instead show matching failed workflow/lifecycle statuses and no fabricated hypothesis or conclusion.

| Area | Previously verified mechanism | Integrated runtime correction |
|---|---|---|
| Planner schema | Provider-facing strict ResearchDesign adaptation | Reused by the live provider wrapper; canonical validation remains final. |
| Transport | Non-streaming HTTPX and pre-parse trace persistence | Integrated into the CLI provider path; no retry. |
| Canonical conversion | Source-less provider representation and named entries | Added deterministic unique `@signal` alias normalization after a live response exposed the missing mapping. |
| Resource normalization | Exact artifact aliases and references | Existing ResearchRequestService normalization is retained; only selected artifact payloads enter execution context. |
| Operational correction | Bounded correction for explicit representation defects | Preserved; it was not used in either fresh live session. |
| Interpreter | Compact, strict evidence interpretation contract | Retained on the real adaptive graph; neither session produced evidence, so LLM2 was never invoked. |
| Scientific reconsideration | Bounded feasibility/reconsideration path | Retained; not invoked because no experiment produced evidence. |

The first post-correction live session reached Groq and returned a valid structured ResearchDesign response (one request; provider reported 3,695 prompt, 2,070 completion, 5,765 total tokens), but the compiler rejected an analysis input bound to `@signal`. The raw response contained `signal: null`, exactly one named `momentum_signal` expression using the existing `momentum_5d` feature, and analysis inputs bound to generic `@signal`. The provider adapter converted the named-entry array but did not normalize this uniquely resolvable alias to `@signal:momentum_signal`. This was a deterministic canonical-binding integration defect, not a missing formula. `provider_to_canonical()` now performs that conversion only when the primary signal is null and there is exactly one named definition. With zero or multiple definitions it does not guess. A unit regression covers both the unique and ambiguous cases, and the real CLI integration regression now exercises a named signal through the alias and trusted execution.

The response also contained a scientific mismatch that was deliberately not repaired in Python: its hypothesis asked whether predictive association differed between high and low volatility states, while its graph evaluated discovery and validation partitions and compared those periods. It omitted `conditional_association`, which would be needed to describe state-stratified association. Compilation success would not establish fidelity to that hypothesis.

## Live outcomes and accounting

After the offline correction, the one remaining authorized fresh session was run as `.local_runs/phase3f6-integrated-final-20261207/`. Groq returned HTTP 400 with `code=json_validate_failed` and `failed_generation="max completion tokens reached before generating a valid document"`. The request allowed 2,100 completion tokens; the model did not complete a strict ResearchDesign document. The provider supplied no usage object, so exact charged tokens are unknown (the CLI records zero *reported* tokens, not proof of zero charge). Rate headers showed 3,866 tokens remaining in the observed 8,000 TPM window. No retry or further live call was made.

| Session | Provider outcome | Reported tokens | Executed experiments |
|---|---|---:|---:|
| `.local_runs/phase3f6-integrated-followup-20261206/` | HTTP 200; valid JSON/schema; compiler rejected generic signal alias before correction | 5,765 | 0 |
| `.local_runs/phase3f6-integrated-final-20261207/` | HTTP 400; completion ceiling reached before valid JSON | unavailable | 0 |

The preserved earlier Phase 3F.6 session `.local_runs/phase3f6-integrated-20261206/` remains the pre-generation schema-rejection record. These records are separate and were not overwritten. Across the two authorized continuation sessions there were two requests, one response with reported usage (5,765 tokens), no operational correction calls, no scientific reconsideration calls, no hypotheses persisted from these runs, no experiment execution, and no numerical evidence. The last run ended `failed`; its workflow and lifecycle states agree, and final synthesis was correctly skipped because no hypothesis existed. Provider-side JSON generation failure is the final blocker. No further inference is authorized within this task.

## Dataset identity reconciliation

`data/demo_panel.csv` is the preserved frozen Phase 3F.5C synthetic artifact identified by sidecar dataset ID `phase3f5c-synthetic-v1`, seed 35051, 3,600 rows, 150 dates and 24 entities. Its raw stored-byte SHA-256 is `d12b5f8ab83c85dac6ccceb8e780f62dcbf1dac328746747222ce15ac2ca6ac2`. Replacing CRLF with LF before hashing yields `57e28642204668fee080bd2d54544a0660eb4fa48238a9b08fa17b68b7a4af36`, the earlier recorded digest. The prior claim that this difference came from in-memory precision versus CSV rounding was incorrect; the verified discrepancy is line-ending normalization. The existing data file matches the preserved source artifact byte-for-byte. The sidecar now records both digests and their meaning. No numerical differences are implied by line-ending conversion.

## Verification and milestone result

The focused deterministic integration command was:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_model_provider.py tests/unit/test_groq_http_structured_model.py tests/unit/test_research_run.py tests/unit/test_research_design_bindings.py tests/unit/test_operation_registry.py tests/unit/test_experiment_executor.py tests/unit/test_runtime_lineage.py tests/unit/test_adaptive_research_citations.py tests/integration/test_phase3f6_live_cli_httpx_integration.py tests/integration/test_research_request_service.py tests/integration/test_research_design_compiler.py tests/integration/test_compiled_research_workflows.py tests/integration/test_research_lifecycle.py tests/integration/test_adaptive_research_graph.py -q --tb=short
```

Result: **149 passed, 1 skipped** in 50.97s. The skip is the existing artifact symlink test requiring a Windows privilege unavailable in this environment. Targeted Ruff checks passed for `provider_design.py` and the two changed regression files after formatting. The previous 24-case scripted preflight remains only partially covered; mocked CLI integration is a software regression and not autonomous-research evidence. Credential availability was previously checked without printing its value; `.env` is Git-ignored and untracked.

| Milestone | Result |
|---|---|
| A — LLM1 independently plans initial hypothesis and method | Not established: first response had a hypothesis/design but mismatched its hypothesis and graph; final request did not produce a valid document. |
| B — Initial execution and independent numerical verification | Not reached. |
| C — LLM2 interprets actual evidence | Not reached. |
| D — LLM2 selects follow-up passed unchanged to LLM1 | Not reached. |
| E — Follow-up execution and independent verification | Not reached. |
| F — LLM2 interprets new follow-up evidence | Not reached. |
| G — Correct terminal failure/report | Achieved for the final session; failure is explicit and no scientific conclusion was fabricated. |
| H — Live CLI exercised | Achieved as a live request, but not as a successful research demonstration. |

The tested PowerShell command shape is shown in `README.md`. It invokes live Groq inference through the actual LangGraph workflow; it does not provide a fallback. A single CLI command is available, but it is **not submission-ready as a successful adaptive research demonstration**: no live experiment has executed in Phase 3F.6, and the last strict-JSON request failed at the fixed completion ceiling. Displayed metrics from the dataset are synthetic and cannot establish real-market predictiveness, profitability or causality. Possible viva limitations include model generation limits, incomplete scientific handoffs, no point-in-time source-timestamp audit, and the distinction between structural/schema validity and scientific correctness.

## Phase 3F.8 continuation — operational recovery and live result (2026-12-08)

The historical root cause was a split recovery boundary. Initial and methodology-revision responses could fail in `canonical_design_response()` before the compile-time correction catch. The existing LLM1B helper was intentionally narrow: it only recognized the exact compiler error for a missing `@signal`, and only when one numeric feature name appeared uniquely in the question. The revision response had its own parse path. Phase 3F.8 session 1 contained an existing `momentum_5d` signal expression and an explicit partition panel, so `@features.momentum_5d` had a unique deterministic conversion to `@signal`; session 2's revised exact signal name allowed `signal:momentum_signal` to become `@signal:momentum_signal`. Neither historical response required LLM1B. The initial disjoint-period paired comparison in session 2 remains rejected by the compiler; the revised separate-period summaries compiled. These are offline counterfactual regressions; saved live outcomes were not rewritten.

`canonical_design_response()` now applies `normalize_provider_design_payload()` to provider payloads regardless of whether the adapter already parsed them, and the same helper handles methodology revisions. It records original/canonical forms. The shared `correction_events` list prevents an operational allowance reset after methodology revision; the separate one-revision cap and composition guard remain. If a revised candidate has the uniquely recoverable missing-signal condition, LLM1B now uses that revised candidate—not the rejected initial design—as its preservation baseline. A deterministic regression confirms correction does not restore the incompatible paired comparison or alter the question, hypothesis or selected feature. Unknown or ambiguous bindings are rejected rather than guessed. No live LLM1B request occurred in this continuation.

The first fresh live session, `.local_runs/phase3f8-correction-live-01/`, used three Groq HTTP 200 requests: LLM1 planning, LLM2A interpretation and its one repair. LLM1 chose a 3-day return signal and the `predictive_association` plus `ic_statistics_inference` templates. Plan validation passed and trusted execution succeeded on all 3,600 rows. The 145 eligible daily results had mean Pearson IC **0.0973501977**, mean Rank IC **0.0827406297**, standard error **0.0178089071**, and t statistic **5.4663768593**. An independent pandas/SciPy calculation reproduced all four values and the 3,480 evaluated rows (24 entities per eligible day). This is synthetic-data evidence only.

LLM2A's first direct-observation claim was not in the validator's required exact `Persisted metric <path> = <JSON value>.` form and cited the broad `E1.step_results` object. Its repair still gave prose, including an unsupported `p<<0.01` statement even though the selected inference method only reports a t statistic. LLM2A was therefore rejected after its bounded repair; no interpretation was persisted and LLM2B did not run. This exposed the concrete integration defect: the interpreter received a nested result bundle as one metric port, while exact observation validation expected one scalar metric. The exact output format was also absent from the prompt.

The correction flattens numeric leaves into exact dotted metric paths, states the exact direct-observation format in the LLM2A system prompt, and resolves dotted metric paths against nested persisted evidence in lifecycle and research-knowledge validation. The mocked HTTPX workflow verifies that an accepted interpretation persists before LLM2B. This corrected contract did not receive another live LLM2A trial: the second fresh session failed before interpretation.

The second and final fresh session, `.local_runs/phase3f8-correction-live-02/`, used one Groq HTTP 200 planning request. The design compiled and passed `PlanValidator`, but selected `min_observations=30` while the dataset has 24 entities. Independent inspection confirms there are no dates with 30 available cross-sectional observations, so `stats.cross_sectional_ic` failed with “No dates have enough usable observations for IC evaluation.” No retry or further inference was made. The failed execution is persisted and is not scientific evidence.

| Live accounting | Result |
|---|---:|
| Fresh sessions | 2 (authorized maximum) |
| Inference attempts | 4 of 14 maximum |
| Provider-reported tokens | 15,416 |
| Conservative task reservations | 26,118 (18,320 + 7,798) |
| Executions | 2 (one succeeded, one failed) |
| Operational-correction calls | 0 |
| Methodology-revision calls | 0 |
| Accepted live interpretations / strategies | 0 / 0 |

The earlier Phase 3F.8 usage remains separate: 3 requests, 13,473 provider-reported tokens and 22,249 conservative reservations. The supplied 200,000-token daily allowance is not an authoritative remaining-quota reading; current daily balance was unavailable. No standalone connectivity smoke test, retry, paid-tier request, fallback, or additional inference was used.

| Milestone | Status |
|---|---|
| A — live LLM1 selected a meaningful initial question and method | Achieved in session 01 |
| B — representation recovery is correct | Achieved in deterministic regressions using both saved historical responses; not needed live |
| C — initial experiment executed | Achieved once, session 01 |
| D/E — LLM2A accepted and independently persisted | Not achieved live; first interpretation and repair rejected |
| F/G — LLM2B decision and follow-up to LLM1 | Not reached |
| H/I — follow-up execution and interpretation | Not reached |
| J — terminal session status/report | Both sessions ended explicitly failed with saved reports |
| K — successful live adaptive CLI demonstration | Not achieved; not submission-ready |

The exact tested command for session 01 (its output already exists; do not rerun into the same directory) was:

```powershell
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode live --dataset data/demo_panel.csv --objective "Investigate predictive usefulness and robustness of short-term signals in this dataset. Formulate and test meaningful hypotheses, investigate relevant uncertainties emerging from the evidence, and identify what conclusions can and cannot be supported." --max-experiments 3 --provider groq --model openai/gpt-oss-120b --session-id phase3f8-correction-live-01 --output-dir .local_runs/phase3f8-correction-live-01
```

The reports are `.local_runs/phase3f8-correction-live-01/report.md` and `.local_runs/phase3f8-correction-live-02/report.md`; full redacted request/response traces, schemas, allocations, manifests and session records are in each directory. No third session is authorized in this task. The exact results do not establish a completed adaptive workflow, real-market predictiveness, statistical significance beyond the computed t statistic, profitability, causality, or robustness.
