# Phase A–C implementation package

This package includes the current Project 2 execution rebuild plus the Phase A–C additions and tests. It is intended to be extracted over the Project 2 repository root. The Project 1 repository is not bundled into this ZIP; configure `project1_root`/the existing bridge settings for the local Project 1 checkout.

## Phase A — contracts and research state

- `src/quant_agent/schemas/dataset.py`: validated dataset and target construction contract.
- `src/quant_agent/schemas/hypothesis.py`: testable research hypothesis contract.
- `src/quant_agent/schemas/signal.py`: constrained signal expression AST.
- `src/quant_agent/schemas/experiment.py`: experiment metadata and configuration schemas.
- `src/quant_agent/schemas/execution.py`: DAG plan, step references, conditions, dependency and cycle validation.
- `src/quant_agent/schemas/research_state.py`: added run state, next-action/status enums, finite JSON evidence validation, and iteration/experiment budgets.

## Phase B — dataset and Project 1 boundary

- `adapters/dataset_adapter.py`: CSV/Parquet loading and canonical normalized frame.
- `adapters/project1_adapter.py` and `adapters/project1_bridge.py`: existing subprocess-isolated interface and validated artifact bridge.
- `adapters/project1_capabilities.py`: added source-grounded catalog. `exposed_by_bridge=True` is deliberately narrower than “function exists in Project 1”: other catalog entries still require explicit bridge work before the agent can call them.

The Project 1 source tree was inspected to map actual module/function names. The catalog is descriptive metadata, not a claim that every listed Project 1 function is wired into the bridge. Project 1 remains a separate Python environment and is never imported into the Project 2 process.

## Phase C — safe research operations

- `research/signal_evaluator.py`: safe expression-tree evaluator.
- `research/operations.py`: deterministic signal evaluation, IC/Rank IC, correlation, subgroup IC, chronological split, and within-date permutation operations.
- `research/experiment_executor.py`: existing DAG executor with dependency resolution and registered operation dispatch.
- `research/operation_registry.py`: added explicit operation allowlist and input contracts; can install registered handlers on the current executor.
- `research/plan_validator.py`: added preflight checks for operation allowlisting, declared feature references, dataset shape, and plan step budget.

## Tests

New tests:
- `tests/unit/test_research_state_records.py`
- `tests/unit/test_project1_capabilities.py`
- `tests/unit/test_operation_registry.py`
- `tests/unit/test_plan_generation_and_validation.py`

Existing tests from the execution rebuild are retained. Run from the extracted root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

`pyarrow` is required for Parquet tests and the adapter’s temporary Parquet artifact transfer. The build environment used to package this archive did not have `pyarrow` installed, so Parquet-dependent tests could not be verified there. The existing integration tests also use the Windows Project 1 path recorded in the current test configuration; update that path for your local checkout before running them on another machine.

## Important limitations in this phase

This is the contracts, adapters, and safe operation foundation—not yet the autonomous LLM planning loop. The full Project 1 capability catalog includes several functions that are not exposed by the current bridge. Those should be integrated only after each operation’s exact signature, required columns, return type, and assumptions are verified and covered by bridge integration tests. The next phase implements planner, result interpreter, research loop, lineage, and report generation.
