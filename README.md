# Autonomous Quant Research Agent

A stateful Python research application that turns quantitative research requests into validated experiments, executes trusted registered operations, and preserves results and evidence. It is designed to support hypothesis-driven research; the repository's synthetic examples verify software behavior and do not establish investment performance.

## Current capabilities

- Four selectable planning paths, with `direct_dag` as the request-service default and template-based `research_design` available as an opt-in mode.
- Six default scientific templates for predictive association, permutation inference, conditional association, temporal partitioning, IC summary inference, and paired IC comparison.
- Trusted feature transforms, a bounded signal-expression tree, plan validation and registered-operation execution.
- SQLite research sessions, experiment/evidence records, artifact lineage, checkpoints and recovery.
- An adaptive LangGraph workflow that interprets persisted evidence and validates continuation proposals. Full model-driven adaptive acceptance has not been established.

The opt-in live CLI now separates three reasoning responsibilities: LLM1 proposes an experimental design; LLM2A interprets completed results and persists its scientific assessment; LLM2B selects a research direction or stop decision from that accepted interpretation and trusted resource inventory. The deterministic compiler, validator, executor and lifecycle retain responsibility for canonical plans, trusted execution and persistence. Offline integration coverage is available; a successful live adaptive session is not yet established.

## Quick start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

The deterministic suite needs no API credentials, local model or external data. Copy `.env.example` to `.env` only when a local provider configuration is needed. Never commit credentials. `QUANT_PROJECT1_ROOT` can select an external Project 1 checkout; otherwise the vendored engine is used.

## Architecture

Planning produces a canonical `ExperimentPlan`. `PlanValidator` checks it against the trusted operation registry; `ExperimentExecutor` invokes registered handlers only. `ResearchLifecycle` persists sessions, experiments, evidence, artifacts and checkpoints. See [Architecture](docs/ARCHITECTURE.md) for component boundaries and planning modes.

## Verification and limitations

The deterministic suite covers schemas, scientific operations, compilation, validation, execution, persistence and multi-step workflows. Phase 3F.6 provider-schema, transport tracing, alias binding, and temporal-range context corrections are covered by deterministic tests. Phase 3F.8 separated LLM2A interpretation from LLM2B strategy and passed focused mocked integration checks. Its two live sessions used three requests and 13,473 provider-reported tokens, but both stopped before an accepted design or execution; there is no accepted interpretation, strategy decision or completed adaptive loop. See [Evaluation and findings](docs/EVALUATION_AND_FINDINGS.md).

The live-development status remains incomplete. In particular, the corrected LLM2A metric-reference contract has not passed a successful live trial; unsupported statistical claims in free text need further review; data-aware cross-sectional feasibility checks remain outstanding; live LLM2B strategy selection is unverified; distinct scientific reconsideration after an infeasible follow-up is unverified; and a complete live multi-experiment adaptive loop has not been demonstrated. The offline university demonstration is not evidence that these limitations are resolved. See [Current status and roadmap](docs/CURRENT_STATUS_AND_ROADMAP.md).

The software does not establish causal effects, prove point-in-time feature availability, calibrate market impact, or establish real-market profitability. A successful synthetic run is not market evidence.

## Core documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Scientific capabilities](docs/SCIENTIFIC_CAPABILITIES.md)
- [Evaluation and findings](docs/EVALUATION_AND_FINDINGS.md)
- [Current status and roadmap](docs/CURRENT_STATUS_AND_ROADMAP.md)
- [Development and testing](docs/DEVELOPMENT_AND_TESTING.md)

## Phase 3F.8 live CLI (opt-in)

The frozen synthetic panel is `data/demo_panel.csv`. Configure `GROQ_API_KEY` in the ignored `.env`; live mode uses Groq and `openai/gpt-oss-120b`. The command below invokes genuine live inference and the actual LangGraph. `--max-experiments` counts execution attempts, including failures; rejected pre-execution designs do not count.

```powershell
.\.venv\Scripts\python.exe -m quant_agent.research.run --help
Get-Item data/demo_panel.csv, data/demo_panel.metadata.json
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode live --dataset data/demo_panel.csv --objective "Investigate predictive usefulness and robustness of short-term signals in this dataset. Formulate and test meaningful hypotheses, investigate relevant uncertainties emerging from the evidence, and identify what conclusions can and cannot be supported." --max-experiments 3 --provider groq --model openai/gpt-oss-120b --session-id phase3f8-live-research-02 --output-dir .local_runs/phase3f8-live-research-02
Get-Content .local_runs/phase3f8-live-research-02/report.md
```

The command requires `GROQ_API_KEY` in ignored `.env` and makes live provider calls, with at most three execution attempts. It uses Groq free tier and `openai/gpt-oss-120b`; no provider fallback is enabled. Phase 3F.7 remains a historical incomplete pilot. The Phase 3F.8 result must be assessed from its saved session before this can be called a successful end-to-end demonstration. It writes the report, manifest, session, local SQLite state and redacted request/response traces under the selected output directory. Replay recomputes saved trusted plans and never invokes a model. Exact outcomes and limitations are in [Evaluation and findings](docs/EVALUATION_AND_FINDINGS.md).

The Phase 3F.8 continuation corrected deterministic ResearchDesign reference normalization and nested persisted-metric validation. Offline regressions use the actual saved Phase 3F.8 responses and the mocked HTTPX CLI. Two fresh live sessions were then run; the first executed one experiment but its LLM2A interpretation was rejected, and the second experiment failed because the selected minimum cross-sectional sample size exceeded the dataset's entity count. No live LLM2B decision or two-experiment adaptive run was established. See [Evaluation and findings](docs/EVALUATION_AND_FINDINGS.md) for traces, accounting and the exact tested CLI invocation.
