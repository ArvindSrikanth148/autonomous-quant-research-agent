"""Real-handler integration audit for the 61 Project 1 catalogue operations.

Run from the Project 2 repository root with its virtual environment active:
    $env:PROJECT1_ROOT = 'C:\\ArvindCollege\\SEM 7\\quant project'
    python scripts/verify_project1_operations.py

This script calls Project1Adapter.execute_operation for every operation. It does
not mock the bridge, Series loader, or Project 1 handlers. The generated data is
synthetic smoke-test input, not a substitute for domain-specific correctness tests.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Support running as `python scripts/verify_project1_operations.py` from repo root.
PROJECT2_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT2_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_agent.adapters.project1_adapter import (  # noqa: E402
    Project1Adapter,
    Project1AdapterError,
)

EXPECTED_OPERATION_COUNT = 61
OUTPUT_ROOT = PROJECT2_ROOT / "artifacts" / "step2_operation_audit"


def _make_panel() -> pd.DataFrame:
    """Build a broad, deterministic panel with common research column aliases."""
    rows: list[dict[str, Any]] = []
    start = datetime(2020, 1, 2)
    symbols = [f"SYM{i:02d}" for i in range(40)]
    for day in range(80):
        dt = start + timedelta(days=day)
        for j, symbol in enumerate(symbols):
            close = 100.0 + 0.17 * day + 1.7 * j + np.sin(day / 4 + j) * 2.0
            prev = 100.0 + 0.17 * max(day - 1, 0) + 1.7 * j + np.sin(max(day - 1, 0) / 4 + j) * 2.0
            ret = close / prev - 1.0 if day else 0.001 * (j + 1)
            rows.append({
                "Date": dt, "date": dt, "timestamp": dt,
                "Symbol": symbol, "symbol": symbol, "entity": symbol,
                "Open": close * 0.998, "High": close * 1.012,
                "Low": close * 0.988, "Close": close,
                "Open_adjusted": close * 0.998, "High_adjusted": close * 1.012,
                "Low_adjusted": close * 0.988, "Close_adjusted": close,
                "Adj Close": close, "Volume": 100000 + day * 100 + j * 500 + 20000 * np.sin(day / 3 + j / 6),
                "Turnover": (100000 + day * 100 + j * 500) * close,
                "signal": np.sin(day / 5 + j * 0.7) + 0.03 * j,
                "candidate_signal": np.sin(day / 5 + j * 0.7) + 0.03 * j,
                "interaction_coefficient": 0.01 * np.sin(day / 5 + j * 0.7),
                "forward_return": 0.002 * np.cos(day / 6 + j) + 0.0002 * j,
                "forward_return_1d": 0.002 * np.cos(day / 6 + j) + 0.0002 * j,
                "return": ret, "returns": ret, "return_1d": ret,
                "log_return_1d": float(np.log(close / prev)) if day else 0.001 * (j + 1),
                "Series": "EQ",
                "return_2d": ret * 1.6, "return_3d": ret * 2.0,
                "return_5d": ret * 2.5, "return_10d": ret * 3.0,
                "reversal_1d": -ret, "reversal_2d": -ret * 1.6,
                "reversal_3d": -ret * 2.0, "reversal_5d": -ret * 2.5,
                "reversal_10d": -ret * 3.0,
                "weight": (j - 3.5) / 28.0, "weights": (j - 3.5) / 28.0,
                "state": float(day % 2),
                "state_value": float(day % 2),
                "state_label": "risk_on" if day % 2 else "risk_off",
                "regime": "bull" if day % 3 else "bear",
                # Required by the real regime-robustness implementation.
                "rolling_volatility_20": 0.01 + 0.002 * np.sin(day / 7 + j / 5),
                "average_dollar_volume": 1_000_000 + 20_000 * j + 5_000 * day,
                "volume_zscore": float(np.sin(day / 4 + j / 6)),
                "return_zscore_20": float(np.cos(day / 5 + j / 7)),
                "market_return": 0.001 * np.sin(day / 3),
                "MKT": 0.001 * np.sin(day / 3), "SMB": 0.0005 * np.cos(day / 5),
                "HML": 0.0003 * np.sin(day / 7), "RF": 0.00002,
                "membership": True, "constituent": True,
                "EffectiveFrom": pd.Timestamp("2020-01-02"),
                "EffectiveTo": pd.Timestamp("2025-01-01"),
                "action_type": "dividend", "event_type": "dividend",
                "adjustment_factor": 1.0, "split_ratio": 1.0,
                "dividend": 0.0, "cash_dividend": 0.0,
                "ex_date": dt, "effective_date": dt,
                "date_state": "risk_on" if day % 2 else "risk_off",
                "IC": 0.02 * np.sin(day / 7) + 0.003 * j,
                "RankIC": 0.025 * np.cos(day / 8) + 0.002 * j,
                "ic": 0.02 * np.sin(day / 7) + 0.003 * j,
                "rank_ic": 0.025 * np.cos(day / 8) + 0.002 * j,
                "horizon": 1,
                "factor": 0.001 * np.sin(day / 3),
                "exposure": (j - 3.5) / 3.5,
                "sector": f"sector_{j % 3}",
                "market_cap": 1e9 + j * 1e8,
                "price": close,
                "quantity": 100 + j,
            })
    df = pd.DataFrame(rows)
    return df.sort_values(["Symbol", "Date"], kind="mergesort").reset_index(drop=True)


def _make_series(name: str) -> pd.Series:
    index = pd.RangeIndex(80, name="observation")
    values = 0.01 * np.sin(np.arange(80) / 5.0) + 0.001 * np.cos(np.arange(80) / 3.0)
    return pd.Series(values, index=index, name=name)


def _make_input(name: str, panel: pd.DataFrame) -> pd.DataFrame | pd.Series:
    """Return a plausible shape for a declared bridge input name."""
    if name in {
        "ic_series", "ic_a", "ic_b", "turnover", "gross_returns",
        "incremental_returns", "returns", "portfolio_returns", "benchmark_returns",
    }:
        result = _make_series(name)
        if name == "turnover":
            result = result.abs() + 0.01
        return result

    if name in {"factor_returns"}:
        return panel[["Date", "MKT", "SMB", "HML", "RF"]].drop_duplicates("Date").reset_index(drop=True)
    if name in {"ic_df", "date_state_ic", "daily_results"}:
        cols = ["Date", "IC", "RankIC", "ic", "rank_ic", "horizon", "state", "state_label", "signal", "forward_return", "interaction_coefficient"]
        return panel[cols].drop_duplicates(["Date", "state"]).reset_index(drop=True)
    if name in {"state_summary", "state_summary_df"}:
        return pd.DataFrame({
            "state": ["risk_on", "risk_off"], "mean_ic": [0.02, -0.005],
            "IC": [0.02, -0.005], "count": [40, 40], "observations": [40, 40],
        })
    if name in {"weights"}:
        return panel[["Date", "Symbol", "weight", "weights", "Close", "forward_return"]].copy()
    if name in {"actions"}:
        # One dividend and one split per symbol ensures the real adjustment
        # handler creates adjusted-price columns for every symbol group.
        action_rows: list[dict[str, Any]] = []
        for symbol in sorted(panel["Symbol"].unique()):
            for ex_date, action_type, cash_amount, old_shares, new_shares in [
                (pd.Timestamp("2020-02-01"), "dividend", 0.5, 1.0, 1.0),
                (pd.Timestamp("2020-02-02"), "split", 0.0, 1.0, 2.0),
            ]:
                action_rows.append({
                    "Symbol": symbol, "symbol": symbol,
                    "ex_date": ex_date, "ExDate": ex_date,
                    "effective_date": ex_date,
                    "action_type": action_type, "event_type": action_type,
                    "cash_amount": cash_amount, "cash_dividend": cash_amount,
                    "dividend": cash_amount,
                    "old_shares": old_shares, "new_shares": new_shares,
                    "rights_price": np.nan,
                    "split_ratio": new_shares / old_shares,
                    "adjustment_factor": 1.0,
                    "Source": "synthetic_step2_smoke",
                })
        return pd.DataFrame(action_rows)
    if name in {"membership"}:
        return pd.DataFrame({
            "Symbol": [f"SYM{i:02d}" for i in range(40)],
            "symbol": [f"SYM{i:02d}" for i in range(40)],
            "Date": [pd.Timestamp("2020-01-02")] * 40,
            "start_date": [pd.Timestamp("2020-01-02")] * 40,
            "end_date": [pd.Timestamp("2025-01-01")] * 40,
            "EffectiveFrom": [pd.Timestamp("2020-01-02")] * 40,
            "EffectiveTo": [pd.Timestamp("2025-01-01")] * 40,
            "membership": [True] * 40, "constituent": [True] * 40,
        })
    if name in {"usable_events"}:
        events = _make_input("actions", panel)
        events["ExDate"] = events["ex_date"]
        events["Source"] = "synthetic_step2_smoke"
        return events
    if name in {"development_df", "oos_df"}:
        cutoff = panel["Date"].quantile(0.7)
        subset = panel[panel["Date"] <= cutoff] if name == "development_df" else panel[panel["Date"] > cutoff]
        return subset.reset_index(drop=True)
    if name == "prices":
        return panel.loc[panel["Symbol"].eq("SYM00"), [
            "Date", "Symbol", "Open", "High", "Low", "Close"
        ]].sort_values("Date").reset_index(drop=True)
    if name in {"nse_panel", "canonical_panel", "raw_panel", "panel", "df", "price_panel", "data", "ic_df", "daily_results"}:
        return panel.copy()
    return panel.copy()


def _guess_required_param(name: str, operation: str, panel: pd.DataFrame) -> Any:
    """Best-effort synthetic value for a required non-tabular parameter."""
    low = name.lower()
    exact = {
        "signal_column": "signal", "signal_col": "signal", "signal_name": "smoke_test_signal",
        "return_column": "forward_return", "target_column": "forward_return",
        "date_column": "Date", "timestamp_column": "Date", "entity_column": "Symbol",
        "symbol_column": "Symbol", "price_column": "Close", "close_column": "Close",
        "open_column": "Open", "high_column": "High", "low_column": "Low",
        "volume_column": "Volume", "weight_column": "weight", "weights_column": "weight",
        "state_column": "state", "regime_column": "regime", "factor_columns": ["MKT", "SMB", "HML"],
        "risk_free_column": "RF", "market_column": "MKT", "dataset_id": "synthetic_step2_smoke",
        "cost_rate": 0.001, "transaction_cost_rate": 0.001,
        "state_coefficient": 0.5,
        "minimum_multiplier": 0.0, "maximum_multiplier": 2.0,
        "risk_free_rate": 0.0, "confidence_level": 0.95, "alpha": 0.05,
        "estimate": 0.02, "mean": 0.02, "mean_ic": 0.02,
        "standard_error": 0.01, "se": 0.01, "degrees_of_freedom": 79,
        "df_resid": 79, "n": 80, "sample_size": 80,
        "subperiods": {
            "early": ("2020-01-02", "2020-01-28"),
            "middle": ("2020-01-29", "2020-02-24"),
            "late": ("2020-02-25", "2020-03-21"),
        },
        "random_state": 7, "seed": 7, "n_permutations": 5, "n_bootstrap": 5,
        "n_splits": 3, "test_size": 0.2, "train_fraction": 0.7,
        "periods_per_year": 252, "max_lag": 3, "bandwidth": 3,
        "window": 5, "window_size": 5, "lookback_period": 5,
        "quantile": 0.05, "lower_quantile": 0.05, "upper_quantile": 0.95,
        "min_observations": 5, "top_n": 2, "bottom_n": 2,
    }
    if name in exact:
        return exact[name]
    if "column" in low and low.endswith("s"):
        return ["MKT", "SMB", "HML"]
    if "state" in low and ("column" in low or low.endswith("_col")):
        return "state"
    if "column" in low or low.endswith("_col"):
        if "date" in low or "time" in low:
            return "Date"
        if "entity" in low or "symbol" in low:
            return "Symbol"
        if "price" in low or "close" in low:
            return "Close"
        if "volume" in low:
            return "Volume"
        if "weight" in low:
            return "weight"
        if "state" in low:
            return "state"
        if "return" in low or "target" in low:
            return "forward_return"
        return "signal"
    if any(token in low for token in ("window", "period", "horizon", "lag", "step", "fold", "split", "permutation", "bootstrap", "iteration", "sample_size", "n_jobs")):
        return 3
    if any(token in low for token in ("rate", "threshold", "quantile", "fraction", "percentile", "cost", "alpha", "level", "tolerance")):
        return 0.05
    if any(token in low for token in ("seed", "random_state")):
        return 7
    if "method" in low or "metric" in low:
        return "spearman"
    if "name" in low or "label" in low or "regime" in low or "state" in low:
        return "signal"
    if "path" in low or "dir" in low:
        return str(OUTPUT_ROOT)
    if "config" in low or "param_grid" in low or "parameter_grid" in low:
        return {"lookback_period": [3, 5]}
    if "column" in low:
        return "signal"
    # Unknown required parameter: provide a conspicuous placeholder. The report
    # retains the exact failure so this cannot be mistaken for validated output.
    return "__STEP2_SMOKE_PLACEHOLDER__"


def _validate_result(value: Any) -> tuple[bool, str]:
    """Check result structure and recursively confirm materialized tabular outputs."""
    if isinstance(value, pd.DataFrame):
        return (not value.empty, f"DataFrame rows={len(value)} columns={len(value.columns)}")
    if isinstance(value, pd.Series):
        return (not value.empty, f"Series rows={len(value)} index={type(value.index).__name__}")
    if isinstance(value, dict):
        if not value:
            return False, "empty result dictionary"
        return True, f"dict keys={list(value)[:12]}"
    if isinstance(value, list):
        return (len(value) > 0, f"list length={len(value)}")
    if value is None:
        return False, "handler returned None"
    return True, f"scalar type={type(value).__name__} value={str(value)[:120]}"


def main() -> int:
    project1_root_value = os.environ.get("PROJECT1_ROOT")
    if not project1_root_value:
        print("ERROR: Set PROJECT1_ROOT to your canonical Project 1 repository root.")
        print(r"Example: $env:PROJECT1_ROOT = 'C:\ArvindCollege\SEM 7\quant project'")
        return 2

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    adapter = Project1Adapter(
        project1_root=project1_root_value,
        timeout_seconds=300,
        output_dir=OUTPUT_ROOT / "outputs",
    )
    catalogue_response = adapter.get_operation_catalogue()
    operations = catalogue_response["operations"]
    if len(operations) != EXPECTED_OPERATION_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_OPERATION_COUNT} operations, found {len(operations)}")

    panel = _make_panel()
    results: list[dict[str, Any]] = []
    total = len(operations)
    for position, meta in enumerate(operations, start=1):
        operation = meta["operation"]
        inputs: dict[str, Any] = {}
        for name in meta.get("inputs", []):
            inputs[name] = _make_input(name, panel)
        for name in meta.get("series_inputs", []):
            # Reuse the name-aware factory so turnover stays non-negative.
            inputs[name] = _make_input(name, panel)

        # Keep fixtures faithful to each handler's input contract. These
        # columns belong to the output/joined side, not both merge inputs.
        if operation == "data.build_adjusted_research_panel" and "panel" in inputs:
            inputs["panel"] = inputs["panel"].drop(
                columns=[
                    "Open_adjusted", "High_adjusted", "Low_adjusted",
                    "Close_adjusted", "adjustment_factor",
                ],
                errors="ignore",
            )
        if operation == "data.build_research_panel" and "nse_panel" in inputs:
            inputs["nse_panel"] = inputs["nse_panel"].drop(
                columns=["EffectiveFrom", "EffectiveTo"], errors="ignore"
            )

        params: dict[str, Any] = {}
        required_names = [p["name"] for p in meta.get("parameters", []) if p.get("required")]
        for name in required_names:
            params[name] = _guess_required_param(name, operation, panel)

        # The smoke panel contains 80 observations per symbol, shorter than
        # the canonical 252-day momentum lookback (231-day shift). Disable
        # this optional factor for the smoke test rather than feeding an
        # all-NaN momentum factor into the complete-case regression alignment.
        if operation == "risk.factor_neutralization":
            params["include_momentum"] = False

        record: dict[str, Any] = {
            "operation": operation,
            "implementation": meta.get("implementation"),
            "description": meta.get("description"),
            "input_names": ";".join(inputs),
            "required_params": ";".join(required_names),
            "status": "NOT_RUN",
            "result_summary": "",
            "error_type": "",
            "error": "",
            "fixture_note": "synthetic smoke-test data; schema-aligned fixtures for numeric states, corporate actions, date subperiods, and regime features; not a numerical correctness test",
        }
        try:
            response = adapter.execute_operation(
                operation,
                inputs=inputs,
                params=params,
                output_dir=OUTPUT_ROOT / "outputs",
                load_artifacts=True,
            )
            result_value = response.get("result")
            ok, summary = _validate_result(result_value)
            # Explicitly verify the real Series -> Parquet -> bridge -> Series
            # round trip through an operation whose result should retain the index.
            if operation == "costs.net_returns":
                expected_index = inputs["gross_returns"].index
                if not isinstance(result_value, pd.Series):
                    ok = False
                    summary += "; expected a Series result for index round-trip check"
                elif not result_value.index.equals(expected_index):
                    ok = False
                    summary += "; Series index did not survive the adapter/bridge round trip"
                else:
                    summary += "; Series index round-trip verified"
            record["status"] = "PASS" if ok else "OUTPUT_VALIDATION_FAILED"
            record["result_summary"] = summary
        except Exception as exc:  # record every outcome and continue through all 61
            record["status"] = "NEEDS_REVIEW"
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc)[:2000]
        results.append(record)
        print(f"[{position:02d}/{total}] {operation}: {record['status']}")
        if record["error"]:
            print(f"    {record['error_type']}: {record['error'][:240]}")

    report = pd.DataFrame(results)
    csv_path = OUTPUT_ROOT / "operation_execution_report.csv"
    json_path = OUTPUT_ROOT / "operation_execution_report.json"
    report.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    counts = report["status"].value_counts().to_dict()
    summary = {
        "expected_operations": EXPECTED_OPERATION_COUNT,
        "operations_attempted": len(results),
        "status_counts": counts,
        "csv_report": str(csv_path.resolve()),
        "json_report": str(json_path.resolve()),
        "outputs_directory": str((OUTPUT_ROOT / "outputs").resolve()),
        "note": "PASS means the real handler ran on synthetic smoke-test input and returned a non-empty result; it does not establish numerical correctness.",
    }
    summary_path = OUTPUT_ROOT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 2 REAL-EXECUTION AUDIT ===")
    print(json.dumps(summary, indent=2))
    print("\nReview NEEDS_REVIEW and OUTPUT_VALIDATION_FAILED rows before concluding Step 2.")
    return 0 if len(results) == EXPECTED_OPERATION_COUNT else 1


if __name__ == "__main__":
    raise SystemExit(main())
