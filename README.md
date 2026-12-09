# Autonomous Quant Research Agent

A stateful Python research application that turns quantitative research requests into validated experiments, executes trusted registered operations, and preserves results and evidence. It is designed to support hypothesis-driven research; the repository's synthetic examples verify software behavior and do not establish investment performance.

> **For this branch:** the public university demo uses prepared LLM responses at the planning, interpretation and strategy boundaries. Compilation, validation, numerical execution, evidence persistence and workflow routing run through the actual research application. No API key is required.

The `master` branch is the live research-development branch. `demo/university-submission` is the bounded presentation branch. Both use the trusted scientific computation architecture, while this branch's Streamlit UI cannot invoke live providers.

## Run the university demonstration

Requirements: Python 3.11. From a fresh clone, install the app extra and launch Streamlit:

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[demo]"
python -m streamlit run streamlit_app.py
```

Linux / macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[demo]'
python -m streamlit run streamlit_app.py
```

Select **Start Research Demonstration** on **Research Overview** for a fresh isolated session. The frontend runs the fixed four-experiment workflow, saves session-specific outputs, and checks its numeric results against the bundled synthetic data. It needs no secrets. Use **Refresh progress** to check progress during execution; navigation does not interrupt the background run. To use the CLI without Streamlit:

```shell
python -m quant_agent.research.run --mode demo --session-id university-demo-01 --output-dir .local_runs/university-demo-01
python scripts/verify_university_demo.py .local_runs/university-demo-01
```

See [the university demo guide](docs/UNIVERSITY_SUBMISSION_DEMO.md) for architecture, results, limitations, report inspection and Community Cloud setup.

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

The public demonstration needs no API credentials, local model or external data. Its interface runs only the explicitly selected offline demonstration. `QUANT_PROJECT1_ROOT` can select an external Project 1 checkout for development; otherwise the vendored engine is used.

## Architecture

Planning produces a canonical `ExperimentPlan`. `PlanValidator` checks it against the trusted operation registry; `ExperimentExecutor` invokes registered handlers only. `ResearchLifecycle` persists sessions, experiments, evidence, artifacts and checkpoints. See [Architecture](docs/ARCHITECTURE.md) for component boundaries and planning modes.

## Verification and limitations

The focused demo tests exercise the interface, offline workflow and independent verifier. The software does not establish causal effects, prove point-in-time feature availability, calibrate market impact, or establish real-market profitability. A successful synthetic run is not market evidence. Live model reliability is not evaluated by this branch.

## Core documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Scientific capabilities](docs/SCIENTIFIC_CAPABILITIES.md)
- [Development and testing](docs/DEVELOPMENT_AND_TESTING.md)

## Live research development

Live provider integration is intentionally not exposed by this branch's public interface. The ongoing live implementation and its documented evaluation status are maintained on `master`. The offline demonstration does not establish successful live-model or multi-experiment adaptive research.

## University submission demonstration (offline)

`--mode demo` runs the actual adaptive LangGraph, ResearchRequestService, ResearchDesign compiler, PlanValidator, trusted executor, ResearchLifecycle and SQLite persistence. Only the model response boundary is replaced by prepared, explicitly labelled structured decisions. It does not load `.env`, construct a live provider, contact a service, or require credentials. Four synthetic-panel experiments run actual numerical operations; the final strategy stops with one of five execution slots unused. Live-mode limits and behavior are unchanged. The demo does not establish live model reliability or real-market results.

From the isolated `demo/university-submission` worktree, run in PowerShell:

```powershell
python -m streamlit run streamlit_app.py
```

The landing page is **Research Overview**. Select **Start Research Demonstration** to begin. Progress is refreshed explicitly with **Refresh progress** while the run is active; navigation does not interrupt it. For a fresh clone, install the portable `.[demo]` extra as described in the demonstration guide. The CLI remains available for non-UI runs:

```powershell
python -m quant_agent.research.run --mode demo --session-id university-demo-01 --output-dir .local_runs/university-demo-01
python scripts/verify_university_demo.py .local_runs/university-demo-01
```

Add `--verbose` to print canonical ResearchDesign and ExperimentPlan objects, or `--interactive` to pause at graph stages. Each run requires a new, empty output directory. Open its `report.html` locally; inspect `session.json`, `trace.json`, `demo_model_boundary.json`, `runtime_objects.json`, `lifecycle.sqlite`, and `artifacts/` for persisted records and inputs. The CLI resolves the default dataset and output directory relative to the installed app and uses the vendored Project 1 engine. See the [University submission demo guide](docs/UNIVERSITY_SUBMISSION_DEMO.md) for deployment and limitations.
