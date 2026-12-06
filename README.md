# Autonomous Quant Research Agent

A stateful Python research application that turns quantitative research requests into validated experiments, executes trusted registered operations, and preserves results and evidence. It is designed to support hypothesis-driven research; the repository's synthetic examples verify software behavior and do not establish investment performance.

## Current capabilities

- Four selectable planning paths, with `direct_dag` as the request-service default and template-based `research_design` available as an opt-in mode.
- Six default scientific templates for predictive association, permutation inference, conditional association, temporal partitioning, IC summary inference, and paired IC comparison.
- Trusted feature transforms, a bounded signal-expression tree, plan validation and registered-operation execution.
- SQLite research sessions, experiment/evidence records, artifact lineage, checkpoints and recovery.
- An adaptive LangGraph workflow that interprets persisted evidence and validates continuation proposals. Full model-driven adaptive acceptance has not been established.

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

The deterministic suite covers schemas, scientific operations, compilation, validation, execution, persistence and multi-step workflows. Individual model-generated synthetic designs have passed end-to-end checks, alongside failures from scope overreach, incorrect panel binding, structured-output rejection and provider connectivity. These are not a general reliability claim. The current Phase 3F.5 evidence-reasoning fixtures are prepared; live inference is blocked by a Groq Cloudflare 403 and has not produced model results.

The software does not establish causal effects, prove point-in-time feature availability, calibrate market impact, or establish real-market profitability. A successful synthetic run is not market evidence.

## Core documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Scientific capabilities](docs/SCIENTIFIC_CAPABILITIES.md)
- [Evaluation and findings](docs/EVALUATION_AND_FINDINGS.md)
- [Current status and roadmap](docs/CURRENT_STATUS_AND_ROADMAP.md)
- [Development and testing](docs/DEVELOPMENT_AND_TESTING.md)
- [Phase 3F.5 evidence-reasoning preparation](docs/PHASE3F5_EVIDENCE_DRIVEN_SCIENTIFIC_REASONING.md)
