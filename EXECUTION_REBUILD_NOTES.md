# Experiment Execution Rebuild

## What changed

This is a coordinated execution-layer rebuild, not another IC-only handler. Experiment plans are DAGs of registered operation names. The plan schema is intentionally open-ended: the executor does not contain a fixed list of ten experiment types. A new operation is added by registering a trusted handler, not by changing the plan schema.

## Apply to the local repository

Extract this bundle into the root of `autonomous-quant-research-agent`, allowing it to merge/replace matching `src/quant_agent` and `tests` files. Keep the local `.venv`, datasets, `.git`, `.vscode`, and environment-specific configuration. The bundle intentionally excludes those folders.

Then run from the Project 2 root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit -q
.\.venv\Scripts\python.exe -m pytest tests\integration -q
```

For Project 1 integration, set `QUANT_PROJECT1_ROOT` to the Project 1 repository root and run the integration tests in the Project 2 Python 3.11 environment. Project 1 remains isolated behind its own interpreter.

## Execution flow

1. The LLM proposes a structured `ExperimentPlan` consisting of operation steps, input values, output references, dependencies, and optional declarative conditions.
2. Pydantic validates the graph: step IDs, dependencies, references, cycles, output IDs, and condition syntax.
3. `ExperimentExecutor.execute_plan` topologically orders steps, resolves references to earlier outputs, evaluates safe conditions, and invokes only registered operations.
4. Local operations run through the shared `ExecutionContext`. The Project 1 operation calls `Project1Adapter`, which serializes the normalized DataFrame to a temporary Parquet artifact and invokes the bridge using Project 1's Python interpreter.
5. The bridge validates the artifact and feature contract and invokes Project 1's existing IC/Rank IC implementations. It does not execute generated Python.
6. The executor returns per-step summaries and selected output artifacts. The future research-loop orchestrator will interpret the results and propose the next plan.

## Files and function-level responsibilities

### Added

- `src/quant_agent/schemas/execution.py`
  - `OperationStep`: schema for one operation, its inputs, dependencies, and optional condition.
  - `ExperimentPlan`: schema for the full experiment DAG; `validate_graph` checks references and cycles.
  - `_find_references`: finds declarative output references in nested inputs.
  - `_topological_order`: computes execution order and rejects cycles.
- `src/quant_agent/research/operations.py`
  - `signal_evaluate`: evaluates a constrained `SignalExpression`.
  - `cross_sectional_ic`: computes daily IC/Rank IC locally as a reusable diagnostic.
  - `correlation`: compares row-aligned series.
  - `subgroup_ic`: compares IC across predefined subgroup values.
  - `temporal_split`: creates chronological discovery and validation datasets.
  - `permutation_test`: tests IC against within-date shuffled signals.
  - `register_builtin_operations`: installs the built-in operation library.
- `tests/unit/test_experiment_execution_feature.py`
  - Tests multi-step composition, custom registered operations, conditional execution, temporal splitting, permutation reproducibility, invalid graphs, and failure handling.

### Rebuilt or extended

- `src/quant_agent/research/experiment_executor.py`
  - `ExecutionContext`: validates the normalized dataset and column contract for a run.
  - `ExperimentRunResult`: holds status, summaries, artifacts, and timestamps.
  - `ExperimentExecutor.register`: retains the legacy single-handler API.
  - `ExperimentExecutor.register_operation`: registers an operation callable for DAG plans.
  - `ExperimentExecutor.execute`: keeps legacy one-step calls working.
  - `ExperimentExecutor.execute_plan`: runs the complete dependency graph.
  - `_resolve_references`: replaces `{"$ref": "step.output"}` with prior outputs.
  - `_condition_passes`: evaluates safe scalar comparisons; it does not evaluate code.
  - `register_project1_ic_operation`: makes Project 1 IC available as one operation in a plan.
  - `build_default_executor`: registers built-ins and optionally Project 1.
- `src/quant_agent/adapters/project1_adapter.py`
  - Adds `evaluate_signal_metrics` as the execution-facing method name while retaining `evaluate_normalized_dataset_ic` for compatibility.
- `src/quant_agent/adapters/project1_bridge.py`
  - No longer returns the temporary `artifact_path` after the adapter's temporary directory has been deleted.
- `src/quant_agent/research/__init__.py` and `src/quant_agent/schemas/__init__.py`
  - Export the main public execution and schema contracts.
- `README.md`
  - Documents the extensible operation-graph architecture.

## Available built-in operations

- `signal.evaluate`
- `stats.cross_sectional_ic`
- `stats.correlation`
- `stats.subgroup_ic`
- `validation.temporal_split`
- `stats.permutation_test`
- `project1.cross_sectional_ic` (available when a `Project1Adapter` is supplied)

These are reusable primitives, not a fixed experiment catalogue. Custom operations can be registered under a new name without changing `ExperimentPlan`. Only developer-registered trusted handlers execute; the LLM cannot submit executable Python.

## Verification performed in this environment

- `compileall` passed for `src` and `tests`.
- Focused execution-plan/executor tests passed.
- Unit suite excluding `test_load_parquet_dataset`: 130 passed, 1 deselected. The deselected test requires `pyarrow`, which is not installed in this execution environment.
- The new adapter alias test passed.
- Real Project 1 subprocess tests were not run here; they must be run on the user's machine with Project 1 available.
