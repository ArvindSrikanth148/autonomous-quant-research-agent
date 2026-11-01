# Project 1 operation bridge and composable execution

This build adds a trusted-operation bridge from Project 2 into the bundled Project 1 source tree. It intentionally stops before agent planning, orchestration, memory, and autonomous code generation.

## What is included

- `src/quant_agent/adapters/project1_operations.py`: 25 explicit namespaced operation contracts, a signature verification pass against the real Project 1 callables, generic dispatch handlers, output normalization, a machine-readable catalogue, and `build_composable_registry()`.
- `vendor/project1_engine/src/`: the Project 1 source snapshot supplied by the user, so the bridge is reproducible without manually configuring a second checkout.
- `tests/unit/test_project1_operations_composable.py`: signature-contract checks, registry coverage, dispatch smoke tests, and input validation tests.

## Registered operation groups

- Alpha: cross-sectional IC, Rank IC, IC inference.
- Signal decay: multi-horizon IC decay.
- Conditional analysis: state IC, interaction coefficients, state-gated signals.
- Falsification: parameter robustness, placebo/permutation, regime robustness, subperiod stability, universe experiment.
- Validation: chronological OOS split and OOS evaluation.
- Portfolio and costs: equal-weight long-short portfolio construction, transaction-cost calculation, net returns, break-even cost.
- Risk: factor regression, HAC factor inference, volatility, drawdown, Sortino, market beta, factor neutralization.

## Install and run

From this directory:

```bash
python -m pip install -e '.[dev]'
pytest -q tests/unit/test_project1_operations_composable.py
```

Project 1's numerical dependencies must be installed. The bridge uses the bundled `vendor/project1_engine/src` modules as the execution source. `validate_contract_signatures()` fails fast if the contracts no longer match the checked-in Project 1 callable signatures.

## Calling operations

```python
from quant_agent.adapters.project1_operations import build_composable_registry

registry = build_composable_registry()  # Project 2 built-ins + Project 1 operations
handler = registry.get("p1.alpha.cross_sectional_ic").handler
result = handler(None, {
    "panel": research_panel,
    "signal_column": "reversal_signal",
    "return_column": "forward_return_1d",
    "date_column": "Date",
    "min_observations": 5,
})
```

Every operation consumes its data object through the contract's `data_input` key. Other inputs are explicit function parameters. The handler passes the data object as the first positional argument to the Project 1 function, validates keyword names and required contract inputs, then returns a mapping. DataFrames and Series are retained as Python objects so they can be passed to later operations without lossy serialization; tuple outputs are exposed as `result_1`, `result_2`, etc.

## Composability and safety boundary

The existing Project 2 DAG executor and `$ref` dependency system remain the execution substrate. Register the combined registry with the executor using `registry.install_on(executor)`. A plan may then connect operation outputs to downstream inputs, subject to the executor's reference validation and each operation's contract.

The registry is extensible by adding a trusted `OperationContract` and implementing its source function. It does not execute arbitrary LLM-generated Python. This is deliberate: experiment *compositions* are dynamic; computational primitives remain reviewed and registered.

## Important limitations, stated precisely

1. This bridge registers 25 high-level Project 1 workflows, not every helper/utility function in Project 1. Internal validation and private helpers are not separate agent operations.
2. The Project 1 modules have different data assumptions. A `panel` for IC may need `Date`, `Symbol`, signal and forward-return columns; decay needs adjusted prices; factor-neutralization and portfolio workflows have their own richer requirements. See each function's docstring and `CONTRACTS` caveats.
3. Generic tuple normalization preserves each tuple item but does not claim semantic names for those items. Use the operation's Project 1 documentation to interpret them. Future hardening can add per-operation output schemas with stable named fields.
4. Signature validation proves the bridge's declared parameters exist; it does not prove a real financial dataset satisfies assumptions, avoid look-ahead bias, or yields statistically valid research. Those require operation-specific integration tests and data-quality checks.
5. The full repository integration suite may require optional data dependencies and configured datasets. The included unit tests are deterministic and offline.

## Why not add the agent now?

This deliverable completes the deterministic operation and composability layer first. Agent planning, adaptive next-experiment selection, orchestration, research memory, and autonomous stopping decisions remain deliberately out of scope until this layer is verified.
