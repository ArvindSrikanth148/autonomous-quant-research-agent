
from pathlib import Path

import numpy as np
import pandas as pd

from quant_agent.adapters.project1_adapter import Project1Adapter

PROJECT1_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "project1_engine"
adapter = Project1Adapter(project1_root=PROJECT1_ROOT)

rng = np.random.default_rng(42)
n = 60
dates = pd.date_range("2025-01-01", periods=n, freq="B")

benchmark = pd.Series(rng.normal(0.0004, 0.01, n), index=dates)
portfolio = 0.0002 + 1.2 * benchmark + pd.Series(
    rng.normal(0, 0.004, n), index=dates
)
ic_a = pd.Series(rng.normal(0.04, 0.08, n), index=dates)
ic_b = pd.Series(rng.normal(0.01, 0.08, n), index=dates)
turnover = pd.Series(0.2, index=dates)
gross = pd.Series(rng.normal(0.001, 0.01, n), index=dates)

def table(series, name):
    return pd.DataFrame({"date": series.index, name: series.to_numpy()})

def run(operation, inputs=None, params=None):
    response = adapter.execute_operation(
        operation,
        inputs=inputs or {},
        params=params or {},
        load_artifacts=True,
    )
    if response.get("ok") is False:
        raise RuntimeError(response.get("error", response))
    if "result" not in response or response["result"] is None:
        raise AssertionError("Missing result")
    return response["result"]

cases = [
    ("alpha.summarize_ic",
     {"ic_series": table(ic_a, "ic")},
     {}),
    ("conditional.infer_state_difference",
     {"ic_a": table(ic_a, "ic"), "ic_b": table(ic_b, "ic")},
     {}),
    ("costs.break_even_rate",
     {"incremental_returns": table(gross, "returns"),
      "turnover": table(turnover, "turnover")},
     {}),
    ("costs.net_returns",
     {"gross_returns": table(gross, "returns"),
      "turnover": table(turnover, "turnover")},
     {"cost_rate": 0.001}),
    ("costs.summarize",
     {"turnover": table(turnover, "turnover")},
     {"cost_rate": 0.001}),
    ("costs.transaction_costs",
     {"turnover": table(turnover, "turnover")},
     {"cost_rate": 0.001}),
    ("inference.confidence_interval",
     {},
     {"mean_ic": 0.05, "standard_error": 0.01}),
    ("inference.effective_sample_size",
     {"ic_series": table(ic_a, "ic")},
     {"max_lag": 5}),
    ("inference.hac_standard_error",
     {"ic_series": table(ic_a, "ic")},
     {"bandwidth": 5}),
    ("inference.test_ic_significance",
     {"ic_series": table(ic_a, "ic")},
     {"bandwidth": 5}),
    ("risk.annualized_volatility",
     {"returns": table(portfolio, "returns")},
     {}),
    ("risk.factor_hac_inference",
     {"portfolio_returns": table(portfolio, "returns"),
      "factor_returns": pd.DataFrame({
          "date": dates,
          "market": benchmark.to_numpy(),
          "size": rng.normal(0.0001, 0.005, n),
      })},
     {}),
    ("risk.factor_regression",
     {"portfolio_returns": table(portfolio, "returns"),
      "factor_returns": pd.DataFrame({
          "date": dates,
          "market": benchmark.to_numpy(),
          "size": rng.normal(0.0001, 0.005, n),
      })},
     {}),
    ("risk.jensens_alpha",
     {"portfolio_returns": table(portfolio, "returns"),
      "benchmark_returns": table(benchmark, "returns")},
     {}),
    ("risk.market_beta",
     {"portfolio_returns": table(portfolio, "returns"),
      "benchmark_returns": table(benchmark, "returns")},
     {}),
    ("risk.max_drawdown",
     {"returns": table(portfolio, "returns")},
     {}),
    ("risk.sortino_ratio",
     {"returns": table(portfolio, "returns")},
     {}),
]

passed, failed = [], []

for operation, inputs, params in cases:
    try:
        result = run(operation, inputs, params)
        passed.append(operation)
        print(f"PASS {operation}: {type(result).__name__}")
        if isinstance(result, dict):
            print(f"     keys={list(result.keys())}")
    except Exception as exc:
        failed.append((operation, repr(exc)))
        print(f"FAIL {operation}: {exc!r}")

print(f"\nRESULT: {len(passed)}/{len(cases)} passed")
if failed:
    print("\nFAILURES:")
    for operation, error in failed:
        print(f"- {operation}: {error}")
    raise SystemExit(1)

