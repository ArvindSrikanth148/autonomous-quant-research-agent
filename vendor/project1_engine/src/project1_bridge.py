"""Restricted JSON bridge for approved Project 1 signal evaluations.

This script runs under Project 1's Python environment. Project 2 supplies
normalized Parquet artifacts for configurable datasets. The bridge does not
load or normalize those datasets from their original source files.

Generated Python code is never executed.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import sys
import tempfile
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

LEGACY_OPERATION = "evaluate_reversal_ic"
SIGNAL_OPERATION = "evaluate_signal_ic"
NORMALIZED_OPERATION = "evaluate_normalized_dataset_ic"

LEGACY_DATASET_ID = "nifty100_research_panel"
LEGACY_TARGET_COLUMN = "forward_return_1d"
SIGNAL_COLUMN = "candidate_signal"

LEGACY_FEATURES = frozenset(
    {
        "return_1d",
        "return_2d",
        "return_3d",
        "return_5d",
        "return_10d",
        "reversal_1d",
        "reversal_2d",
        "reversal_3d",
        "reversal_5d",
        "reversal_10d",
        "Open_adjusted",
        "High_adjusted",
        "Low_adjusted",
        "Close_adjusted",
        "Volume",
        "Turnover",
    }
)
ALLOWED_FEATURES = LEGACY_FEATURES


def _json_safe_number(value: Any) -> float | None:
    """Convert a scalar to a finite JSON-safe float or None."""
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _load_research_panel(project_root: Path) -> pd.DataFrame:
    """Load Project 1's legacy panel and construct its canonical features."""
    from src.data.features.returns import add_return_features
    from src.signals.reversal import add_reversal_signals

    panel_path = project_root / "data" / "processed" / f"{LEGACY_DATASET_ID}.parquet"
    if not panel_path.is_file():
        raise FileNotFoundError(f"Research panel not found: {panel_path}")

    with pd.option_context("future.infer_string", False):
        df = pd.read_parquet(panel_path)

    required_columns = {"Date", "Symbol", "Close_adjusted"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Research panel is missing columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    df = add_return_features(
        df,
        price_column="Close_adjusted",
        periods=(1, 2, 3, 5, 10),
    )
    df = add_reversal_signals(
        df,
        lookback_periods=(1, 2, 3, 5, 10),
    )
    df[LEGACY_TARGET_COLUMN] = (
        df.groupby("Symbol")["Close_adjusted"].shift(-1) / df["Close_adjusted"] - 1.0
    )

    missing_features = LEGACY_FEATURES.difference(df.columns)
    if missing_features:
        raise ValueError(f"Project 1 did not produce required features: {sorted(missing_features)}")
    return df


def _validate_expression_node(
    expression: dict[str, Any],
    *,
    allowed_features: frozenset[str],
    depth: int = 0,
) -> None:
    """Validate expression structure, operators, features, and complexity."""
    if depth > 20:
        raise ValueError("Expression exceeds the maximum depth of 20.")
    if not isinstance(expression, dict):
        raise ValueError("Each expression node must be a JSON object.")

    kind = expression.get("kind")
    children = expression.get("children", [])
    if not isinstance(children, list):
        raise ValueError("Expression children must be a list.")

    if kind == "feature":
        feature = expression.get("feature")
        if not isinstance(feature, str) or feature not in allowed_features:
            raise ValueError(f"Feature is not allowlisted: {feature!r}")
        if children:
            raise ValueError("Feature nodes cannot have children.")
        return

    if kind == "constant":
        value = expression.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Constant nodes require a numeric value.")
        if not math.isfinite(float(value)):
            raise ValueError("Constant values must be finite.")
        if children:
            raise ValueError("Constant nodes cannot have children.")
        return

    arity = {"unary": 1, "binary": 2, "rolling": 1}.get(kind)
    if arity is None:
        raise ValueError(f"Unsupported expression kind: {kind!r}")
    if len(children) != arity:
        raise ValueError(f"{kind.capitalize()} nodes require {arity} child(ren).")

    allowed_operators = {
        "unary": {"negate", "absolute", "rank", "zscore"},
        "binary": {"add", "subtract", "multiply", "divide"},
        "rolling": {"mean", "std", "sum", "min", "max"},
    }
    operator = expression.get("operator")
    if operator not in allowed_operators[kind]:
        raise ValueError(f"Unsupported {kind} operator: {operator!r}")

    if kind == "rolling":
        window = expression.get("window")
        if isinstance(window, bool) or not isinstance(window, int):
            raise ValueError("Rolling window must be an integer.")
        if not 2 <= window <= 252:
            raise ValueError("Rolling window must be between 2 and 252.")

    for child in children:
        _validate_expression_node(
            child,
            allowed_features=allowed_features,
            depth=depth + 1,
        )


def _evaluate_expression(
    expression: dict[str, Any],
    df: pd.DataFrame,
    *,
    allowed_features: frozenset[str] = ALLOWED_FEATURES,
    timestamp_column: str = "Date",
    entity_column: str | None = "Symbol",
    depth: int = 0,
) -> pd.Series:
    """Evaluate a constrained signal expression into one value per row."""
    if depth == 0:
        _validate_expression_node(
            expression,
            allowed_features=allowed_features,
        )

    kind = expression["kind"]
    children = expression.get("children", [])

    if kind == "feature":
        feature = expression["feature"]
        if feature not in df.columns:
            raise ValueError(f"Feature is missing from data: {feature!r}")
        return pd.to_numeric(df[feature], errors="raise").astype(float)

    if kind == "constant":
        return pd.Series(
            float(expression["value"]),
            index=df.index,
            dtype=float,
        )

    if kind == "unary":
        values = _evaluate_expression(
            children[0],
            df,
            allowed_features=allowed_features,
            timestamp_column=timestamp_column,
            entity_column=entity_column,
            depth=depth + 1,
        )
        operator = expression["operator"]

        if operator == "negate":
            return -values
        if operator == "absolute":
            return values.abs()
        if operator == "rank":
            return values.groupby(df[timestamp_column], sort=False).rank(method="average", pct=True)
        if operator == "zscore":
            groups = values.groupby(df[timestamp_column], sort=False)
            means = groups.transform("mean")
            stds = groups.transform(lambda group: group.std(ddof=0))
            return (values - means) / stds.mask(stds == 0)

    if kind == "binary":
        left = _evaluate_expression(
            children[0],
            df,
            allowed_features=allowed_features,
            timestamp_column=timestamp_column,
            entity_column=entity_column,
            depth=depth + 1,
        )
        right = _evaluate_expression(
            children[1],
            df,
            allowed_features=allowed_features,
            timestamp_column=timestamp_column,
            entity_column=entity_column,
            depth=depth + 1,
        )
        operator = expression["operator"]

        if operator == "add":
            return left + right
        if operator == "subtract":
            return left - right
        if operator == "multiply":
            return left * right
        if operator == "divide":
            return left / right.mask(right == 0)

    if kind == "rolling":
        if entity_column is None:
            raise ValueError("Rolling expressions require an entity column.")

        values = _evaluate_expression(
            children[0],
            df,
            allowed_features=allowed_features,
            timestamp_column=timestamp_column,
            entity_column=entity_column,
            depth=depth + 1,
        )
        window = expression["window"]
        operator = expression["operator"]

        def calculate(group: pd.Series) -> pd.Series:
            rolling = group.rolling(window=window, min_periods=window)
            if operator == "mean":
                return rolling.mean()
            if operator == "std":
                return rolling.std()
            if operator == "sum":
                return rolling.sum()
            if operator == "min":
                return rolling.min()
            if operator == "max":
                return rolling.max()
            raise ValueError(f"Unsupported rolling operator: {operator!r}")

        return values.groupby(df[entity_column], sort=False).transform(calculate)

    raise ValueError(f"Unsupported expression kind: {kind!r}")


def _evaluate_ic(
    df: pd.DataFrame,
    expression: dict[str, Any],
    *,
    signal_name: str,
    operation: str,
    dataset_id: str,
    target_column: str,
    timestamp_column: str,
    entity_column: str | None,
    allowed_features: frozenset[str],
    rows_loaded: int,
) -> dict[str, Any]:
    """Evaluate a signal using Project 1's IC and Rank IC implementations."""
    from src.alpha_evaluation.ic import (
        calculate_cross_sectional_ic,
        calculate_rank_ic,
    )

    df = df.copy()
    df[SIGNAL_COLUMN] = _evaluate_expression(
        expression,
        df,
        allowed_features=allowed_features,
        timestamp_column=timestamp_column,
        entity_column=entity_column,
    )

    analysis = df.dropna(subset=[SIGNAL_COLUMN, target_column]).copy()
    if analysis.empty:
        raise ValueError("No usable rows remain after signal/target alignment.")

    ic = calculate_cross_sectional_ic(
        analysis,
        signal_column=SIGNAL_COLUMN,
        return_column=target_column,
        date_column=timestamp_column,
    )
    rank_ic = calculate_rank_ic(
        analysis,
        signal_column=SIGNAL_COLUMN,
        return_column=target_column,
        date_column=timestamp_column,
    )
    if ic.empty or rank_ic.empty:
        raise ValueError("Project 1 returned an empty IC evaluation.")

    entity_count = int(analysis[entity_column].nunique()) if entity_column is not None else 1

    return {
        "ok": True,
        "operation": operation,
        "dataset_id": dataset_id,
        "signal": signal_name,
        "target": target_column,
        "rows_loaded": int(rows_loaded),
        "rows_evaluated": int(len(analysis)),
        "symbols": entity_count,
        "date_start": pd.to_datetime(analysis[timestamp_column]).min().date().isoformat(),
        "date_end": pd.to_datetime(analysis[timestamp_column]).max().date().isoformat(),
        "ic_observations": int(ic["IC"].notna().sum()),
        "rank_ic_observations": int(rank_ic["RankIC"].notna().sum()),
        "mean_ic": _json_safe_number(ic["IC"].mean()),
        "mean_rank_ic": _json_safe_number(rank_ic["RankIC"].mean()),
    }


def evaluate_reversal_ic(
    project_root: Path,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Preserve the fixed NIFTY 100 reversal evaluation."""
    if request.get("operation") != LEGACY_OPERATION:
        raise ValueError(f"Unsupported operation: {request.get('operation')!r}")
    if request.get("dataset_id", LEGACY_DATASET_ID) != LEGACY_DATASET_ID:
        raise ValueError(f"Unsupported dataset_id: {request.get('dataset_id')!r}")

    df = _load_research_panel(project_root)
    return _evaluate_ic(
        df,
        {"kind": "feature", "feature": "reversal_5d"},
        signal_name="reversal_5d",
        operation=LEGACY_OPERATION,
        dataset_id=LEGACY_DATASET_ID,
        target_column=LEGACY_TARGET_COLUMN,
        timestamp_column="Date",
        entity_column="Symbol",
        allowed_features=LEGACY_FEATURES,
        rows_loaded=len(df),
    )


def evaluate_signal_ic(
    project_root: Path,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a candidate expression on the legacy NIFTY 100 panel."""
    if request.get("operation") != SIGNAL_OPERATION:
        raise ValueError(f"Unsupported operation: {request.get('operation')!r}")
    if request.get("dataset_id", LEGACY_DATASET_ID) != LEGACY_DATASET_ID:
        raise ValueError(f"Unsupported dataset_id: {request.get('dataset_id')!r}")

    expression = request.get("expression")
    if not isinstance(expression, dict):
        raise ValueError("The request must include an expression object.")

    signal_name = request.get("signal_name", "unnamed_candidate")
    if not isinstance(signal_name, str) or not signal_name.strip():
        raise ValueError("signal_name must be a non-empty string.")

    df = _load_research_panel(project_root)
    return _evaluate_ic(
        df,
        expression,
        signal_name=signal_name.strip(),
        operation=SIGNAL_OPERATION,
        dataset_id=LEGACY_DATASET_ID,
        target_column=LEGACY_TARGET_COLUMN,
        timestamp_column="Date",
        entity_column="Symbol",
        allowed_features=LEGACY_FEATURES,
        rows_loaded=len(df),
    )


def _load_normalized_artifact(
    request: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], frozenset[str]]:
    """Read and validate a normalized artifact created by Project 2."""
    required = {
        "artifact_path",
        "dataset_id",
        "timestamp_column",
        "entity_column",
        "target_column",
        "feature_columns",
    }
    missing = required.difference(request)
    if missing:
        raise ValueError(f"Normalized-dataset request is missing: {sorted(missing)}")

    artifact_value = request["artifact_path"]
    dataset_id = request["dataset_id"]
    timestamp_column = request["timestamp_column"]
    entity_column = request["entity_column"]
    target_column = request["target_column"]
    features = request["feature_columns"]

    if not isinstance(artifact_value, str) or not artifact_value.strip():
        raise ValueError("artifact_path must be a non-empty string.")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string.")
    if not isinstance(timestamp_column, str) or not timestamp_column:
        raise ValueError("timestamp_column must be a non-empty string.")
    if entity_column is not None and (not isinstance(entity_column, str) or not entity_column):
        raise ValueError("entity_column must be null or a non-empty string.")
    if not isinstance(target_column, str) or not target_column:
        raise ValueError("target_column must be a non-empty string.")
    if not isinstance(features, list) or not features:
        raise ValueError("feature_columns must be a non-empty list.")
    if any(not isinstance(name, str) or not name for name in features):
        raise ValueError("feature_columns must contain non-empty strings.")
    if len(features) != len(set(features)):
        raise ValueError("feature_columns must not contain duplicates.")

    reserved = {timestamp_column, target_column}
    if entity_column is not None:
        reserved.add(entity_column)
    overlap = set(features).intersection(reserved)
    if overlap:
        raise ValueError(
            f"Features cannot include timestamp, entity, or target columns: {sorted(overlap)}"
        )

    artifact_path = Path(artifact_value).expanduser().resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Normalized dataset artifact not found: {artifact_path}")

    with pd.option_context("future.infer_string", False):
        df = pd.read_parquet(artifact_path)
    if df.empty:
        raise ValueError("Normalized dataset artifact is empty.")
    if not df.columns.is_unique:
        raise ValueError("Normalized dataset has duplicate column names.")

    required_columns = set(features) | {timestamp_column, target_column}
    if entity_column is not None:
        required_columns.add(entity_column)
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Normalized artifact is missing columns: {sorted(missing_columns)}")

    df[timestamp_column] = pd.to_datetime(
        df[timestamp_column],
        errors="raise",
    )
    if df[timestamp_column].isna().any():
        raise ValueError("Normalized timestamp column contains missing values.")

    if entity_column is not None and df[entity_column].isna().any():
        raise ValueError("Normalized entity column contains missing values.")

    for feature in features:
        if not pd.api.types.is_numeric_dtype(df[feature].dtype):
            raise ValueError(f"Feature must be numeric: {feature!r}")
        if pd.api.types.is_bool_dtype(df[feature].dtype):
            raise ValueError(f"Boolean features are not supported: {feature!r}")

    if not pd.api.types.is_numeric_dtype(df[target_column].dtype):
        raise ValueError("Normalized target column must be numeric.")

    sort_columns = (
        [entity_column, timestamp_column] if entity_column is not None else [timestamp_column]
    )
    if not df.equals(df.sort_values(sort_columns).reset_index(drop=True)):
        # Sorting here would change the positional alignment between rows and
        # any upstream row-level metadata. Require the adapter to sort instead.
        raise ValueError(
            "Normalized artifact must already be sorted by timestamp within each entity."
        )

    return (
        df,
        {
            "dataset_id": dataset_id,
            "timestamp_column": timestamp_column,
            "entity_column": entity_column,
            "target_column": target_column,
        },
        frozenset(features),
    )


def evaluate_normalized_dataset_ic(
    project_root: Path,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a signal on normalized data supplied by Project 2."""
    if request.get("operation") != NORMALIZED_OPERATION:
        raise ValueError(f"Unsupported operation: {request.get('operation')!r}")

    expression = request.get("expression")
    if not isinstance(expression, dict):
        raise ValueError("The request must include an expression object.")

    signal_name = request.get("signal_name")
    if not isinstance(signal_name, str) or not signal_name.strip():
        raise ValueError("signal_name must be a non-empty string.")

    df, metadata, features = _load_normalized_artifact(request)
    result = _evaluate_ic(
        df,
        expression,
        signal_name=signal_name.strip(),
        operation=NORMALIZED_OPERATION,
        dataset_id=metadata["dataset_id"],
        target_column=metadata["target_column"],
        timestamp_column=metadata["timestamp_column"],
        entity_column=metadata["entity_column"],
        allowed_features=features,
        rows_loaded=len(df),
    )
    return result


# ---------------------------------------------------------------------------
# Extensible, allowlisted Project 1 operation catalogue
# ---------------------------------------------------------------------------

CATALOGUE_OPERATION = "catalogue"


@dataclass(frozen=True)
class OperationRoute:
    """Trusted mapping from a stable bridge ID to a Project 1 function."""

    module: str
    function: str
    description: str
    dataframe_inputs: tuple[str, ...] = ()
    series_inputs: tuple[str, ...] = ()
    side_effect: bool = False


# Only research-level, deterministic operations are exposed here. Low-level
# validators/private helpers and network/download operations remain internal.
# Function names below are taken from the Project 1 source tree.
OPERATION_CATALOGUE: dict[str, OperationRoute] = {
    # Alpha evaluation and inference
    "alpha.cross_sectional_ic": OperationRoute(
        "src.alpha_evaluation.ic",
        "calculate_cross_sectional_ic",
        "Calculate daily cross-sectional IC.",
        ("df",),
    ),
    "alpha.rank_ic": OperationRoute(
        "src.alpha_evaluation.ic",
        "calculate_rank_ic",
        "Calculate daily cross-sectional Rank IC.",
        ("df",),
    ),
    "alpha.future_returns": OperationRoute(
        "src.alpha_evaluation.ic",
        "calculate_future_returns",
        "Construct forward returns from a price panel.",
        ("df",),
    ),
    "alpha.summarize_ic": OperationRoute(
        "src.alpha_evaluation.ic",
        "summarize_ic",
        "Summarize an IC series.",
        series_inputs=("ic_series",),
    ),
    "alpha.ic_statistics": OperationRoute(
        "src.alpha_evaluation.ic",
        "calculate_ic_statistics",
        "Calculate summary statistics for an IC DataFrame.",
        ("ic_df",),
    ),
    "inference.test_ic_significance": OperationRoute(
        "src.alpha_evaluation.inference",
        "test_ic_significance",
        "Run Project 1's IC significance inference.",
        series_inputs=("ic_series",),
    ),
    "inference.confidence_interval": OperationRoute(
        "src.alpha_evaluation.inference",
        "calculate_confidence_interval",
        "Calculate a confidence interval for an estimate.",
    ),
    "inference.hac_standard_error": OperationRoute(
        "src.alpha_evaluation.inference",
        "calculate_hac_standard_error",
        "Calculate a HAC standard error for mean IC.",
        series_inputs=("ic_series",),
    ),
    "inference.effective_sample_size": OperationRoute(
        "src.alpha_evaluation.inference",
        "estimate_effective_sample_size",
        "Estimate effective sample size from an IC series.",
        series_inputs=("ic_series",),
    ),
    # Signal generation and conditional analysis
    "signals.reversal": OperationRoute(
        "src.signals.reversal", "calculate_reversal_signal", "Calculate a reversal signal.", ("df",)
    ),
    "signals.add_reversal_features": OperationRoute(
        "src.signals.reversal",
        "add_reversal_signals",
        "Add reversal signal columns to a panel.",
        ("df",),
    ),
    "conditional.apply_state_gate": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "apply_state_gate",
        "Gate a signal by a categorical state.",
        ("df",),
    ),
    "conditional.scale_binary_state": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "apply_binary_state_scaling",
        "Scale a signal by binary state multipliers.",
        ("df",),
    ),
    "conditional.scale_continuous_state": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "apply_continuous_state_scaling",
        "Scale a signal using a continuous state.",
        ("df",),
    ),
    "conditional.scale_clipped_state": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "apply_clipped_state_scaling",
        "Scale a signal with clipped state multipliers.",
        ("df",),
    ),
    "conditional.winsorize_state": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "winsorize_state",
        "Winsorize a state variable.",
        ("df",),
    ),
    "conditional.standardize_state": OperationRoute(
        "src.conditional_analysis.conditional_signal",
        "standardize_state_cross_sectionally",
        "Cross-sectionally standardize a state variable.",
        ("df",),
    ),
    "conditional.state_ic": OperationRoute(
        "src.conditional_analysis.state_analysis",
        "calculate_state_ic",
        "Calculate IC conditional on state.",
        ("df",),
    ),
    "conditional.date_state_ic": OperationRoute(
        "src.conditional_analysis.state_analysis",
        "calculate_date_state_ic",
        "Calculate daily IC by state.",
        ("df",),
    ),
    "conditional.summarize_states": OperationRoute(
        "src.conditional_analysis.state_analysis",
        "calculate_state_summary",
        "Summarize state-level IC results.",
        ("date_state_ic",),
    ),
    "conditional.compare_states": OperationRoute(
        "src.conditional_analysis.state_analysis",
        "compare_states",
        "Compare state-level performance.",
        ("state_summary",),
    ),
    "conditional.interaction_coefficients": OperationRoute(
        "src.conditional_analysis.interaction_analysis",
        "calculate_daily_interaction_coefficients",
        "Calculate daily signal-state interaction coefficients.",
        ("df",),
    ),
    "conditional.infer_state_difference": OperationRoute(
        "src.conditional_analysis.conditional_inference",
        "infer_state_difference",
        "Infer the difference between two state IC series.",
        series_inputs=("ic_a", "ic_b"),
    ),
    "conditional.infer_interaction": OperationRoute(
        "src.conditional_analysis.conditional_inference",
        "infer_interaction_coefficient_series",
        "Infer a series of interaction coefficients.",
        ("daily_results",),
    ),
    # Signal decay
    "decay.forward_returns": OperationRoute(
        "src.signal_decay.decay",
        "calculate_forward_returns",
        "Construct forward returns for multiple horizons.",
        ("df",),
    ),
    "decay.ic": OperationRoute(
        "src.signal_decay.decay",
        "calculate_ic_decay",
        "Calculate signal IC decay over forward horizons.",
        ("df",),
    ),
    "decay.cumulative_forward_returns": OperationRoute(
        "src.signal_decay.decay",
        "calculate_cumulative_forward_returns",
        "Calculate cumulative forward returns by horizon.",
        ("df",),
    ),
    "decay.infer_ic_decay": OperationRoute(
        "src.signal_decay.decay_inference",
        "infer_ic_decay",
        "Infer IC decay by horizon.",
        ("ic_df",),
    ),
    "decay.infer_non_overlapping_ic_decay": OperationRoute(
        "src.signal_decay.decay_inference",
        "infer_non_overlapping_ic_decay",
        "Infer IC decay using non-overlapping observations.",
        ("ic_df",),
    ),
    # Falsification and robustness
    "falsification.parameter_robustness": OperationRoute(
        "src.falsification.parameter_robustness",
        "run_parameter_robustness",
        "Evaluate parameter sensitivity and robustness.",
        ("df",),
    ),
    "falsification.placebo_permutation": OperationRoute(
        "src.falsification.placebo_permutation",
        "run_placebo_permutation_test",
        "Run the Project 1 placebo permutation test.",
        ("panel",),
    ),
    "falsification.regime_robustness": OperationRoute(
        "src.falsification.regime_robustness",
        "run_regime_robustness",
        "Evaluate signal robustness across regimes.",
        ("raw_panel",),
    ),
    "falsification.subperiod_stability": OperationRoute(
        "src.falsification.subperiod_stability",
        "run_subperiod_stability_analysis",
        "Evaluate signal stability across subperiods.",
        ("df",),
    ),
    "falsification.universe_robustness": OperationRoute(
        "src.falsification.universe_robustness",
        "run_universe_experiment",
        "Run the Project 1 universe robustness experiment.",
        ("df",),
    ),
    # Validation and portfolio construction
    "validation.chronological_split": OperationRoute(
        "src.validation.oos",
        "chronological_oos_split",
        "Split a panel chronologically into development and OOS samples.",
        ("df",),
    ),
    "validation.evaluate_oos": OperationRoute(
        "src.validation.oos_engine",
        "run_oos_evaluation",
        "Evaluate a signal out of sample.",
        ("development_df", "oos_df"),
    ),
    "portfolio.construct_long_short": OperationRoute(
        "src.portfolio.construction",
        "build_equal_weight_long_short_portfolio",
        "Construct an equal-weight long-short portfolio.",
        ("df",),
    ),
    "portfolio.returns": OperationRoute(
        "src.portfolio.construction",
        "calculate_portfolio_returns",
        "Calculate portfolio returns from weights.",
        ("df",),
    ),
    "portfolio.turnover": OperationRoute(
        "src.portfolio.construction",
        "calculate_turnover",
        "Calculate portfolio turnover from weights.",
        ("weights",),
    ),
    "portfolio.exposure_statistics": OperationRoute(
        "src.portfolio.construction",
        "calculate_exposure_statistics",
        "Calculate portfolio exposure statistics.",
        ("weights",),
    ),
    # Costs and risk
    "costs.transaction_costs": OperationRoute(
        "src.costs.transaction_costs",
        "calculate_transaction_costs",
        "Calculate transaction costs from turnover and cost rate.",
        series_inputs=("turnover",),
    ),
    "costs.net_returns": OperationRoute(
        "src.costs.transaction_costs",
        "calculate_net_portfolio_returns",
        "Calculate net portfolio returns after transaction costs.",
        series_inputs=("gross_returns", "turnover"),
    ),
    "costs.break_even_rate": OperationRoute(
        "src.costs.transaction_costs",
        "calculate_break_even_cost_rate",
        "Calculate the break-even transaction cost rate.",
        series_inputs=("incremental_returns", "turnover"),
    ),
    "costs.summarize": OperationRoute(
        "src.costs.transaction_costs",
        "summarize_transaction_costs",
        "Summarize transaction costs.",
        series_inputs=("turnover",),
    ),
    "risk.factor_regression": OperationRoute(
        "src.risk.factor_analysis",
        "calculate_factor_regression",
        "Run factor regression on portfolio returns.",
        ("factor_returns",),
        ("portfolio_returns",),
    ),
    "risk.factor_hac_inference": OperationRoute(
        "src.risk.factor_inference",
        "calculate_factor_hac_inference",
        "Run HAC inference for factor regression.",
        ("factor_returns",),
        ("portfolio_returns",),
    ),
    "risk.factor_neutralization": OperationRoute(
        "src.risk.factor_neutralization",
        "run_factor_neutralization",
        "Evaluate factor-neutralized portfolio performance.",
        ("panel",),
    ),
    "risk.annualized_volatility": OperationRoute(
        "src.risk.portfolio_risk",
        "calculate_annualized_volatility",
        "Calculate annualized portfolio volatility.",
        series_inputs=("returns",),
    ),
    "risk.max_drawdown": OperationRoute(
        "src.risk.portfolio_risk",
        "calculate_max_drawdown",
        "Calculate maximum drawdown.",
        series_inputs=("returns",),
    ),
    "risk.sortino_ratio": OperationRoute(
        "src.risk.portfolio_risk",
        "calculate_sortino_ratio",
        "Calculate the Sortino ratio.",
        series_inputs=("returns",),
    ),
    "risk.market_beta": OperationRoute(
        "src.risk.portfolio_risk",
        "calculate_market_beta",
        "Calculate portfolio market beta.",
        series_inputs=("portfolio_returns", "benchmark_returns"),
    ),
    "risk.jensens_alpha": OperationRoute(
        "src.risk.portfolio_risk",
        "calculate_jensens_alpha",
        "Calculate Jensen's alpha.",
        series_inputs=("portfolio_returns", "benchmark_returns"),
    ),
    # Data preparation and features (deterministic transformations only)
    "data.clean_market_data": OperationRoute(
        "src.data.cleaner", "clean_market_data", "Clean a market-data DataFrame.", ("df",)
    ),
    "data.build_research_panel": OperationRoute(
        "src.data.panel",
        "build_research_panel",
        "Build the canonical research panel.",
        ("nse_panel", "membership"),
    ),
    "data.apply_corporate_actions": OperationRoute(
        "src.data.corporate_actions",
        "apply_adjustments",
        "Apply parsed corporate-action adjustments to price data.",
        ("prices", "actions"),
    ),
    "data.build_adjusted_research_panel": OperationRoute(
        "src.data.corporate_actions",
        "build_adjusted_research_panel",
        "Build an adjusted research panel.",
        ("panel", "usable_events"),
    ),
    "features.returns": OperationRoute(
        "src.data.features.returns",
        "add_return_features",
        "Add return features to a panel.",
        ("df",),
    ),
    "features.volatility": OperationRoute(
        "src.data.features.volatility",
        "add_volatility_features",
        "Add volatility features to a panel.",
        ("df",),
    ),
    "features.liquidity": OperationRoute(
        "src.data.features.liquidity",
        "add_liquidity_features",
        "Add liquidity features to a panel.",
        ("df",),
    ),
    "features.volume": OperationRoute(
        "src.data.features.volume",
        "add_volume_features",
        "Add volume features to a panel.",
        ("df",),
    ),
    "data.build_nifty50_panel": OperationRoute(
        "src.data.nifty50_research",
        "build_nifty50_research_panel",
        "Build a NIFTY 50 research panel from canonical panel and membership data.",
        ("canonical_panel", "membership"),
    ),
}


def _catalogue_payload() -> dict[str, Any]:
    """Return discoverable operation metadata without exposing Python code."""
    operations = []
    for operation_id, route in sorted(OPERATION_CATALOGUE.items()):
        module = importlib.import_module(route.module)
        function = getattr(module, route.function)
        signature = inspect.signature(function)
        parameters = []
        for name, parameter in signature.parameters.items():
            if (
                name in route.dataframe_inputs
                or name in route.series_inputs
                or name in {"project_root", "self", "cls"}
            ):
                continue
            # Variadic parameters are not caller-supplied named parameters.
            # Advertising **kwargs as a required parameter breaks clients that
            # derive request parameters from this catalogue.
            if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
                continue
            required = parameter.default is inspect.Parameter.empty
            parameters.append({"name": name, "required": required})
        operations.append(
            {
                "operation": operation_id,
                "implementation": f"{route.module}.{route.function}",
                "description": route.description,
                "inputs": list(route.dataframe_inputs),
                "series_inputs": list(route.series_inputs),
                "parameters": parameters,
                "side_effect": route.side_effect,
            }
        )
    return {
        "ok": True,
        "operation": CATALOGUE_OPERATION,
        "count": len(operations),
        "operations": operations,
    }


def _load_artifact(path_value: Any, project_root: Path) -> Any:
    """Load an explicitly referenced data artifact; no code is executed."""
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError("DataFrame inputs must be supplied as artifact paths.")
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input artifact not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        # Preserve the historical object-string DataFrame contract under pandas 3,
        # whose default future string inference otherwise changes dtype on load.
        with pd.option_context("future.infer_string", False):
            return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".json"}:
        return pd.read_json(path)
    raise ValueError(f"Unsupported artifact format: {suffix!r}; use Parquet, CSV, or JSON.")


def _load_series_artifact(path_value: Any, input_name: str) -> pd.Series:
    """Reconstruct a Series from the adapter's index-preserving Parquet format."""
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError(f"Series input {input_name!r} must be supplied as an artifact path.")
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Series input artifact not found: {path}")
    if path.suffix.lower() != ".parquet":
        raise ValueError("Series inputs must use the index-preserving Parquet format.")
    with pd.option_context("future.infer_string", False):
        frame = pd.read_parquet(path)
    value_column = "__qa_series_value__"
    index_names_column = "__qa_series_meta_index_names__"
    index_columns = [
        column for column in frame.columns if str(column).startswith("__qa_series_index_")
    ]
    if value_column not in frame.columns or not index_columns:
        raise ValueError(
            f"Series input {input_name!r} is not in the adapter's index-preserving format."
        )
    index_names: list[Any] | None = None
    if index_names_column in frame.columns:
        encoded_names = frame[index_names_column].drop_duplicates().tolist()
        if len(encoded_names) != 1 or not isinstance(encoded_names[0], str):
            raise ValueError(f"Series input {input_name!r} has invalid index-name metadata.")
        decoded_names = json.loads(encoded_names[0])
        if not isinstance(decoded_names, list) or len(decoded_names) != len(index_columns):
            raise ValueError(f"Series input {input_name!r} has invalid index-name metadata.")
        if any(
            name is not None and not isinstance(name, (str, int, float, bool))
            for name in decoded_names
        ):
            raise ValueError(f"Series input {input_name!r} has invalid index-name metadata.")
        index_names = decoded_names
    index_columns = sorted(
        index_columns, key=lambda name: int(str(name).removesuffix("__").rsplit("_", 1)[1])
    )
    if len(index_columns) == 1:
        index = pd.Index(
            frame[index_columns[0]],
            name=index_names[0] if index_names is not None else None,
        )
    else:
        index = pd.MultiIndex.from_frame(frame[index_columns])
        if index_names is not None:
            index = index.set_names(index_names)
    values = frame[value_column].copy()
    values.index = index
    values.name = input_name
    return values


def _json_safe(value: Any, output_dir: Path, key: str = "result") -> Any:
    """Convert results to JSON values; persist pandas objects as Parquet artifacts."""
    if isinstance(value, pd.DataFrame):
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / f"{key}_{uuid.uuid4().hex[:12]}.parquet"
        value.to_parquet(target, index=False)
        return {
            "artifact_path": str(target.resolve()),
            "format": "parquet",
            "rows": int(len(value)),
            "columns": list(value.columns),
        }
    if isinstance(value, pd.Series):
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / f"{key}_{uuid.uuid4().hex[:12]}.parquet"
        index_frame = value.index.to_frame(index=False)
        index_columns = [f"__qa_series_index_{i}__" for i in range(index_frame.shape[1])]
        index_frame.columns = index_columns
        index_frame["__qa_series_value__"] = value.reset_index(drop=True).array
        index_frame.to_parquet(target, index=False)
        index_names = [
            name if name is None or isinstance(name, (str, int, float, bool)) else str(name)
            for name in value.index.names
        ]
        series_name = (
            value.name
            if value.name is None or isinstance(value.name, (str, int, float, bool))
            else str(value.name)
        )
        return {
            "artifact_path": str(target.resolve()),
            "format": "series-parquet",
            "rows": int(len(value)),
            "index_columns": index_columns,
            "index_names": index_names,
            "series_name": series_name,
        }
    if isinstance(value, dict):
        return {str(k): _json_safe(v, output_dir, f"{key}_{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, output_dir, f"{key}_{i}") for i, v in enumerate(value)]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def execute_catalogued_operation(project_root: Path, request: dict[str, Any]) -> dict[str, Any]:
    """Execute one allowlisted Project 1 operation with validated arguments.

    Request shape:
      {"operation":"alpha.cross_sectional_ic",
       "inputs":{"df":"/path/panel.parquet"},
       "params":{"signal_column":"signal", ...},
       "output_dir":"/path/outputs"}

    DataFrame inputs are artifact references, not arbitrary serialized Python
    objects. All non-data inputs must be JSON-compatible values.
    """
    operation_id = request.get("operation")
    route = OPERATION_CATALOGUE.get(operation_id)
    if route is None:
        raise ValueError(f"Unsupported operation: {operation_id!r}")
    raw_inputs = request.get("inputs", {})
    params = request.get("params", {})
    if not isinstance(raw_inputs, dict) or not isinstance(params, dict):
        raise ValueError("inputs and params must be JSON objects.")
    overlap = set(raw_inputs).intersection(params)
    if overlap:
        raise ValueError(f"Input names cannot appear in both inputs and params: {sorted(overlap)}")

    module = importlib.import_module(route.module)
    function = getattr(module, route.function)
    signature = inspect.signature(function)
    kwargs: dict[str, Any] = {}
    supplied = {**raw_inputs, **params}
    for name in route.dataframe_inputs:
        if name not in raw_inputs:
            raise ValueError(f"Missing DataFrame input artifact: inputs.{name}")
        loaded = _load_artifact(raw_inputs[name], project_root)
        # Project 1's corporate-action adjustment API consumes action objects
        # (accessed as action.ex_date), not a DataFrame's column-name iterator.
        # Keep the transport format tabular, then convert each row at this
        # trusted boundary into attribute-accessible records.
        if operation_id == "data.apply_corporate_actions" and name == "actions":
            if not isinstance(loaded, pd.DataFrame):
                raise TypeError("Corporate actions input must be a DataFrame artifact")
            action_records = []
            for row in loaded.to_dict(orient="records"):
                attributes = dict(row)
                for key, value in list(row.items()):
                    if isinstance(key, str):
                        attributes.setdefault(key.lower(), value)
                action_records.append(SimpleNamespace(**attributes))
            kwargs[name] = action_records
        else:
            kwargs[name] = loaded
    for name in route.series_inputs:
        if name not in raw_inputs:
            raise ValueError(f"Missing Series input artifact: inputs.{name}")
        kwargs[name] = _load_series_artifact(raw_inputs[name], name)
    for name, value in supplied.items():
        if name in route.dataframe_inputs or name in route.series_inputs:
            if name in params:
                kind = "Series" if name in route.series_inputs else "DataFrame"
                raise ValueError(f"{kind} input {name!r} must be under inputs, not params.")
            continue
        if name not in signature.parameters:
            raise ValueError(f"Unknown input/parameter for {operation_id}: {name!r}")
        kwargs[name] = value

    missing = []
    for name, parameter in signature.parameters.items():
        if (
            name in route.dataframe_inputs
            or name in route.series_inputs
            or name in {"project_root", "self", "cls"}
        ):
            continue
        # *args and **kwargs are implementation extension points, not required
        # caller-supplied parameters. Do not report them as missing inputs.
        if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            continue
        if parameter.default is inspect.Parameter.empty and name not in kwargs:
            missing.append(name)
    if missing:
        raise ValueError(f"Missing required parameters for {operation_id}: {missing}")

    # Project-root arguments are injected only where a registered implementation
    # explicitly requires them; callers cannot override this value.
    if "project_root" in signature.parameters:
        kwargs["project_root"] = project_root

    result = function(**kwargs)
    output_dir_value = request.get("output_dir")
    output_dir = (
        Path(output_dir_value).expanduser().resolve()
        if isinstance(output_dir_value, str) and output_dir_value.strip()
        else Path(tempfile.gettempdir()) / "project1_bridge_outputs"
    )
    return {
        "ok": True,
        "operation": operation_id,
        "implementation": f"{route.module}.{route.function}",
        "result": _json_safe(result, output_dir, operation_id.replace(".", "_")),
    }


def main() -> int:
    """Read one JSON request and emit one machine-readable JSON response."""
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("The request must be a JSON object.")

        project_root = Path.cwd().resolve()
        operation = request.get("operation")
        if operation == LEGACY_OPERATION:
            response = evaluate_reversal_ic(project_root, request)
        elif operation == SIGNAL_OPERATION:
            response = evaluate_signal_ic(project_root, request)
        elif operation == NORMALIZED_OPERATION:
            response = evaluate_normalized_dataset_ic(project_root, request)
        elif operation == CATALOGUE_OPERATION:
            response = _catalogue_payload()
        elif operation in OPERATION_CATALOGUE:
            response = execute_catalogued_operation(project_root, request)
        else:
            raise ValueError(f"Unsupported operation: {operation!r}")

        print(json.dumps(response, allow_nan=False))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, allow_nan=False
            )
        )
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
