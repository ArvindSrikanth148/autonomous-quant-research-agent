# Autonomous Quant Research Agent

A Python research application that builds validated experiment plans, runs only trusted registered operations, and records experiment evidence and research state. The repository includes deterministic synthetic-data workflows; those examples verify software behavior and do not establish investment performance or profitability.

## Requirements

- Python 3.11 or newer as declared by the package; CI currently verifies Python 3.11.
- Git, if cloning the repository.
- No provider credentials or Ollama server are needed for the deterministic test suite.

Install the project and development tools in a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On Linux or macOS, activate `.venv` and use `python -m pip install -e '.[dev]'`.

## Architecture

- Pydantic schemas define experiment plans and append-only research records.
- A deterministic validator checks plans against the trusted operation registry.
- `ExperimentExecutor` executes registered handlers; model-generated Python is not executed.
- `ResearchLifecycle` persists experiments, evidence, artifacts, budgets, and versioned session history in SQLite.
- `ResearchRequestService` and the LangGraph adaptive workflow connect planning, validation, trusted execution, interpretation, and recovery.
- `DynamicPlanComposer` discovers only operations already registered as trusted.
- The Project 1 adapter and bridge provide the existing quantitative operations. Configure `QUANT_PROJECT1_ROOT` only when using an external Project 1 checkout; the repository's vendored engine is the default for tests.

## Configuration

The default development and deterministic test paths are local and need no `.env` file. The following variables are optional:

| Variable | Purpose |
|---|---|
| `QUANT_PROJECT1_ROOT` | Root of an external Project 1 engine checkout. Defaults to `vendor/project1_engine`. |
| `RUN_OLLAMA_SMOKE=1` | Opts into live local Ollama smoke tests. Do not set in normal CI. |
| `OLLAMA_HOST` | Ollama server URL used by the opt-in smoke tests; defaults to `http://localhost:11434`. |

`PlanGenerator` receives an already configured model/runnable. Configure the Ollama model name, server URL, and request timeout at the caller/client boundary. No model is downloaded or selected by this package. Never commit credentials, local datasets, SQLite databases, or provider settings.

## Deterministic example

Run the synthetic executor workflow, which constructs a small panel, validates an experiment plan, and checks deterministic results without a provider:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/e2e/test_research_pipeline.py -q
```

This is a software demonstration, not a real-market backtest.

## Tests and quality checks

Tests are organized by application responsibility:

- `tests/unit/` contains schemas, plan generation/validation, registry/executor behavior, lifecycle records, and focused Project 1 numerical tests.
- `tests/integration/` covers service, graph, persistence, and Project 1 bridge/adapter integration.
- `tests/e2e/` contains deterministic multi-component research workflows.
- `tests/conftest.py` holds the shared vendored Project 1 import setup. Other fakes, factories, and temporary resources stay close to the tests that use them.
- `tests/TEST_MIGRATION_MATRIX.csv` maps every pre-consolidation collected case to its current test node.

Run test levels independently:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit -q
.\.venv\Scripts\python.exe -m pytest tests\integration -q
.\.venv\Scripts\python.exe -m pytest tests\e2e -q
.\.venv\Scripts\python.exe -m pytest -q
```

The root-level `tests/test_project1_bridge_catalogue.py` remains at the test root because its repository-relative vendor discovery is part of its setup contract.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check --select F src tests
.\.venv\Scripts\mypy.exe src\quant_agent\schemas\execution.py src\quant_agent\schemas\research_records.py
.\.venv\Scripts\python.exe -m pip check
```

The live Ollama tests are skipped unless `RUN_OLLAMA_SMOKE=1`; they require a running local server and a separately pulled model. CI runs deterministic tests and scoped Ruff/type checks only. A broader `mypy src` diagnostic is available but currently reports existing pandas-stub, vendored-import, LangGraph annotation, and nullable-type issues; see the recovery report.

## Local development versus deployment

The instructions above are for local development. They do not provide a hardened production deployment. The lifecycle database, graph checkpoint database, artifact files, and arbitrary trusted handler side effects do not share a distributed transaction. Interrupted handlers with an unknown outcome are recorded as `uncertain`; automatic redispatch is prohibited. Review [the recovery and evaluation report](docs/PHASE6_RECOVERY_AND_EVALUATION.md), [the research validity audit](docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md), and [the Phase 5 state model](docs/PHASE5_RESEARCH_STATE_MODEL.md) before operating on real data.

This project does not establish market-data provenance, statistical validity on every distribution, tradability, or profitability. External data and execution assumptions remain deployment responsibilities.
