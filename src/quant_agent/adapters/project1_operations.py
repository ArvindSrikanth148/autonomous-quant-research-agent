"""Typed, composable operation bridge into the bundled Project 1 research engine.

Project 1 remains the source of truth for financial calculations. This module only
validates inputs, dispatches to its public functions, and normalizes results into
named output mappings suitable for DAG references. No LLM or orchestration logic lives here.
"""
from __future__ import annotations

import importlib
import inspect
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd


def _ensure_project1_importable() -> None:
    """Add the bundled Project 1 source root to sys.path once."""
    root = Path(__file__).resolve().parents[3] / "vendor" / "project1_engine"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


@dataclass(frozen=True)
class OperationContract:
    name: str
    module: str
    function: str
    data_input: str
    required_parameters: tuple[str, ...]
    optional_parameters: tuple[str, ...]
    description: str
    output_kind: str
    caveats: tuple[str, ...] = ()
    output_keys: tuple[str, ...] = ()
    runtime_validator: Callable[[Any, Mapping[str, Any]], None] | None = None
    result_adapter: Callable[[Any], Mapping[str, Any]] | None = None


_PANEL_OUTPUT_KEYS = (
    "operation", "project1_function", "data", "row_count", "columns",
)


def _validate_panel(panel: Any, params: Mapping[str, Any]) -> None:
    """Require a unique date/security panel before time-series transforms."""
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a pandas DataFrame")
    if panel.empty:
        raise ValueError("panel must not be empty")
    if not panel.columns.is_unique:
        raise ValueError("panel must not contain duplicate column names")

    date_column = params.get("date_column", "Date")
    group_column = params.get("group_column", "Symbol")
    missing = {date_column, group_column} - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing key columns: {sorted(missing)}")

    dates = pd.to_datetime(panel[date_column], errors="raise")
    if dates.isna().any() or panel[group_column].isna().any():
        raise ValueError("panel date and security keys must not be missing")
    keys = pd.DataFrame({date_column: dates, group_column: panel[group_column]})
    if keys.duplicated().any():
        raise ValueError(
            f"panel must contain at most one row per ({date_column}, {group_column})"
        )


def _positive_integer(value: Any, name: str, *, minimum: int = 1) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")


def _validate_future_return(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    _positive_integer(params.get("horizon", 1), "horizon")


def _validate_forward_returns(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    horizons = params.get("horizons", (1, 2, 3, 5, 10))
    if not isinstance(horizons, (tuple, list)) or not horizons:
        raise ValueError("horizons must be a non-empty sequence of positive integers")
    for horizon in horizons:
        _positive_integer(horizon, "horizon")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must not contain duplicates")


def _validate_return_features(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    periods = params.get("periods", (1, 2, 3, 5, 10))
    if not isinstance(periods, (tuple, list)) or not periods:
        raise ValueError("periods must be a non-empty sequence of positive integers")
    for period in periods:
        _positive_integer(period, "period")


def _validate_volatility_features(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    windows = params.get("windows", (20,))
    if not isinstance(windows, (tuple, list)) or not windows:
        raise ValueError("windows must be a non-empty sequence of integers")
    for window in windows:
        _positive_integer(window, "window", minimum=2)
    if len(set(windows)) != len(windows):
        raise ValueError("windows must not contain duplicates")
    _positive_integer(params.get("periods_per_year", 252), "periods_per_year")
    for name in ("annualize", "lag_state"):
        if not isinstance(params.get(name, name == "annualize"), bool):
            raise ValueError(f"{name} must be a boolean")


def _validate_liquidity_features(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    _positive_integer(params.get("window", 20), "window")
    if not isinstance(params.get("exclude_current_from_average", False), bool):
        raise ValueError("exclude_current_from_average must be a boolean")


def _validate_volume_features(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    _positive_integer(params.get("window", 20), "window")
    threshold = params.get("volume_threshold", 1.5)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or threshold <= 0
    ):
        raise ValueError("volume_threshold must be a finite positive number")
    if not isinstance(params.get("exclude_current_from_average", False), bool):
        raise ValueError("exclude_current_from_average must be a boolean")


def _validate_portfolio_weights(
    weights: Any, params: Mapping[str, Any], *, require_returns: bool
) -> None:
    if not isinstance(weights, pd.DataFrame):
        raise TypeError("weights must be a pandas DataFrame")
    if weights.empty:
        raise ValueError("weights must not be empty")
    if not weights.columns.is_unique:
        raise ValueError("weights must not contain duplicate column names")
    date_column = params.get("date_column", "Date")
    weight_column = params.get("weight_column", "weight")
    required = {date_column, weight_column}
    if require_returns:
        required.add(params.get("return_column", "forward_return_1d"))
    missing = required - set(weights.columns)
    if missing:
        raise ValueError(f"weights missing columns: {sorted(missing)}")
    dates = pd.to_datetime(weights[date_column], errors="raise")
    if dates.isna().any():
        raise ValueError("weights date column must not contain missing values")
    if not pd.api.types.is_numeric_dtype(weights[weight_column].dtype):
        raise TypeError(f"{weight_column} must contain numeric values")
    numeric_weights = weights[weight_column]
    if not np.isfinite(numeric_weights.dropna().to_numpy(dtype=float)).all():
        raise ValueError("weights must be finite")
    if not require_returns and numeric_weights.isna().any():
        raise ValueError("weights must not contain missing values")
    if require_returns:
        return_column = params.get("return_column", "forward_return_1d")
        if not pd.api.types.is_numeric_dtype(weights[return_column].dtype):
            raise TypeError(f"{return_column} must contain numeric values")
        returns = weights[return_column]
        valid_returns = returns.dropna().to_numpy(dtype=float)
        if not np.isfinite(valid_returns).all():
            raise ValueError("portfolio returns input values must be finite when present")


def _validate_portfolio_returns(weights: Any, params: Mapping[str, Any]) -> None:
    _validate_portfolio_weights(weights, params, require_returns=True)


def _validate_portfolio_exposure(weights: Any, params: Mapping[str, Any]) -> None:
    _validate_portfolio_weights(weights, params, require_returns=False)


def _validate_inference_parameters(params: Mapping[str, Any]) -> None:
    max_lag = params.get("max_lag", params.get("bandwidth", 5))
    lag_name = "max_lag" if "max_lag" in params else "bandwidth"
    minimum_lag = 0 if lag_name == "max_lag" else 1
    if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < minimum_lag:
        requirement = "non-negative" if minimum_lag == 0 else "positive"
        raise ValueError(f"{lag_name} must be a {requirement} integer")
    confidence = params.get("confidence_level", 0.95)
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float, np.integer, np.floating))
        or not math.isfinite(float(confidence))
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence_level must be finite and between 0 and 1")


def _validate_state_difference(ic_a: Any, params: Mapping[str, Any]) -> None:
    if not isinstance(ic_a, pd.Series) or not isinstance(params.get("ic_b"), pd.Series):
        raise TypeError("ic_a and ic_b must be pandas Series")
    _validate_inference_parameters(params)


def _validate_interaction_inference(daily_results: Any, params: Mapping[str, Any]) -> None:
    if not isinstance(daily_results, pd.DataFrame) or daily_results.empty:
        raise TypeError("daily_results must be a non-empty pandas DataFrame")
    if not daily_results.columns.is_unique:
        raise ValueError("daily_results must not contain duplicate column names")
    column = params.get("coefficient_column", "interaction_coefficient")
    if column not in daily_results.columns:
        raise ValueError(f"daily_results is missing coefficient column: {column}")
    _validate_inference_parameters(params)


def _validate_decay_inference(ic_df: Any, params: Mapping[str, Any]) -> None:
    if not isinstance(ic_df, pd.DataFrame) or ic_df.empty:
        raise TypeError("ic_df must be a non-empty pandas DataFrame")
    horizon_column = params.get("horizon_column", "horizon")
    ic_column = params.get("ic_column", "IC")
    missing = {horizon_column, ic_column} - set(ic_df.columns)
    if missing:
        raise ValueError(f"ic_df is missing required columns: {sorted(missing)}")
    if not pd.api.types.is_numeric_dtype(ic_df[horizon_column]):
        raise TypeError(f"{horizon_column} must be numeric")
    if not pd.api.types.is_numeric_dtype(ic_df[ic_column]):
        raise TypeError(f"{ic_column} must be numeric")
    _validate_inference_parameters(params)
    min_observations = params.get("min_observations", 30)
    _positive_integer(min_observations, "min_observations", minimum=2)
    horizons = params.get("horizons")
    if horizons is not None:
        if not isinstance(horizons, (tuple, list)) or not horizons:
            raise ValueError("horizons must be a non-empty sequence of positive integers")
        for horizon in horizons:
            _positive_integer(horizon, "horizon")
        if len(set(horizons)) != len(horizons):
            raise ValueError("horizons must not contain duplicates")


def _validate_date_state_ic(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    state_column = params.get("state_column", "state")
    numeric_columns = {
        params.get("signal_column", "signal"),
        params.get("future_return_column", "future_return_1d"),
    }
    missing = (numeric_columns | {state_column}) - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing columns: {sorted(missing)}")
    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(panel[column]):
            raise TypeError(f"{column} must be numeric")


def _validate_state_difference_from_daily_ic(
    daily_state_ic: Any, params: Mapping[str, Any]
) -> None:
    if not isinstance(daily_state_ic, pd.DataFrame) or daily_state_ic.empty:
        raise TypeError("daily_state_ic must be a non-empty pandas DataFrame")
    if not daily_state_ic.columns.is_unique:
        raise ValueError("daily_state_ic must not contain duplicate columns")
    date_column = params.get("date_column", "Date")
    state_column = params.get("state_column", "state")
    ic_column = params.get("ic_column", "ic")
    missing = {date_column, state_column, ic_column} - set(daily_state_ic.columns)
    if missing:
        raise ValueError(f"daily_state_ic is missing columns: {sorted(missing)}")
    dates = pd.to_datetime(daily_state_ic[date_column], errors="raise")
    if dates.isna().any():
        raise ValueError("daily_state_ic dates must not be missing")
    if not pd.api.types.is_numeric_dtype(daily_state_ic[ic_column]):
        raise TypeError(f"{ic_column} must be numeric")
    for name in ("state_a", "state_b"):
        if name not in params:
            raise ValueError(f"{name} is required")
    if params["state_a"] == params["state_b"]:
        raise ValueError("state_a and state_b must identify different states")
    keys = pd.DataFrame({date_column: dates, state_column: daily_state_ic[state_column]})
    if keys.duplicated().any():
        raise ValueError("daily_state_ic must contain at most one IC per date and state")
    _validate_inference_parameters(params)


def _validate_decay_observations(panel: Any, params: Mapping[str, Any]) -> None:
    _validate_panel(panel, params)
    signal_column = params.get("signal_column", "signal")
    price_column = params.get("price_column", "Close_adjusted")
    missing = {signal_column, price_column} - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing columns: {sorted(missing)}")
    for column in (signal_column, price_column):
        if not pd.api.types.is_numeric_dtype(panel[column]):
            raise TypeError(f"{column} must be numeric")
    horizons = params.get("horizons", (1, 2, 3, 5, 10))
    if not isinstance(horizons, (tuple, list)) or not horizons:
        raise ValueError("horizons must be a non-empty sequence of positive integers")
    for horizon in horizons:
        _positive_integer(horizon, "horizon")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must not contain duplicates")
    _positive_integer(params.get("min_observations", 3), "min_observations", minimum=2)


def _infer_state_difference_from_daily_ic(
    daily_state_ic: pd.DataFrame,
    state_a: Any,
    state_b: Any,
    date_column: str = "Date",
    state_column: str = "state",
    ic_column: str = "ic",
    max_lag: int = 5,
    confidence_level: float = 0.95,
) -> Mapping[str, Any]:
    data = daily_state_ic.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise")
    data = data.sort_values(date_column)
    ic_a = data.loc[data[state_column].eq(state_a)].set_index(date_column)[ic_column]
    ic_b = data.loc[data[state_column].eq(state_b)].set_index(date_column)[ic_column]
    _ensure_project1_importable()
    inference = importlib.import_module("src.conditional_analysis.conditional_inference")
    return inference.infer_state_difference(
        ic_a=ic_a, ic_b=ic_b, max_lag=max_lag, confidence_level=confidence_level
    )


def _build_daily_decay_ic_observations(
    panel: pd.DataFrame,
    signal_column: str,
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    price_column: str = "Close_adjusted",
    date_column: str = "Date",
    group_column: str = "Symbol",
    min_observations: int = 3,
) -> pd.DataFrame:
    _ensure_project1_importable()
    decay = importlib.import_module("src.signal_decay.decay")
    forward = decay.calculate_forward_returns(
        df=panel,
        price_column=price_column,
        horizons=horizons,
        date_column=date_column,
        group_column=group_column,
    )
    outputs = []
    for horizon in horizons:
        daily = decay.calculate_horizon_ic(
            df=forward,
            signal_column=signal_column,
            forward_return_column=f"forward_return_{horizon}d",
            date_column=date_column,
            min_observations=min_observations,
        )
        daily["horizon"] = int(horizon)
        outputs.append(daily[[date_column, "horizon", "IC"]])
    if not outputs:
        return pd.DataFrame(columns=[date_column, "horizon", "IC"])
    return pd.concat(outputs, ignore_index=True).sort_values(
        ["horizon", date_column]
    ).reset_index(drop=True)


def _apply_corporate_action_records(
    prices: pd.DataFrame,
    actions: list[Mapping[str, Any]],
    price_columns: list[str] | None = None,
) -> pd.DataFrame:
    _ensure_project1_importable()
    corporate_actions = importlib.import_module("src.data.corporate_actions")
    parsed = []
    allowed = {
        "symbol", "ex_date", "action_type", "old_shares", "new_shares",
        "cash_amount", "rights_price", "source",
    }
    for index, item in enumerate(actions):
        if not isinstance(item, Mapping):
            raise TypeError(f"actions[{index}] must be a mapping")
        unknown = set(item) - allowed
        required = {"symbol", "ex_date", "action_type"}
        missing = required - set(item)
        if unknown or missing:
            raise ValueError(
                f"actions[{index}] has missing keys {sorted(missing)} or unsupported keys {sorted(unknown)}"
            )
        action_type = corporate_actions.CorporateActionType(
            str(item["action_type"]).strip().lower()
        )
        parsed.append(corporate_actions.CorporateAction(
            symbol=str(item["symbol"]),
            ex_date=pd.Timestamp(item["ex_date"]),
            action_type=action_type,
            old_shares=item.get("old_shares"),
            new_shares=item.get("new_shares"),
            cash_amount=item.get("cash_amount"),
            rights_price=item.get("rights_price"),
            source=str(item.get("source", "NSE")),
        ))
    return corporate_actions.apply_adjustments(
        prices=prices, actions=parsed, price_columns=price_columns
    )


def _portfolio_return_outputs(result: Any) -> Mapping[str, Any]:
    normalized = _normalize(result)
    frame = normalized.get("data")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Project 1 portfolio returns must be a DataFrame")
    date_column = next((column for column in frame.columns if column != "portfolio_return"), None)
    if date_column is None or "portfolio_return" not in frame.columns:
        raise ValueError("Project 1 portfolio returns output has an unexpected schema")
    normalized["portfolio_returns"] = frame.set_index(date_column)["portfolio_return"]
    return normalized


# Contracts are explicit and checked against actual callable signatures on registry build.
CONTRACTS: tuple[OperationContract, ...] = (
 OperationContract("p1.alpha.cross_sectional_ic", "alpha_evaluation.ic", "calculate_cross_sectional_ic", "panel", ("signal_column", "return_column"), ("date_column", "min_observations"), "Daily cross-sectional Pearson IC using Project 1.", "dataframe", ("Panel must contain date, entity, signal and forward-return columns.",)),
 OperationContract("p1.alpha.rank_ic", "alpha_evaluation.ic", "calculate_rank_ic", "panel", ("signal_column", "return_column"), ("date_column", "min_observations"), "Daily cross-sectional Spearman Rank IC using Project 1.", "dataframe"),
 OperationContract("p1.alpha.ic_inference", "alpha_evaluation.inference", "test_ic_significance", "daily_ic", ("bandwidth",), ("confidence_level",), "IID/HAC inference for an already-computed daily IC series.", "mapping", ("Input is a Series, not a panel.",)),
 OperationContract("p1.alpha.summarize_ic", "alpha_evaluation.ic", "summarize_ic", "ic_series", (), (), "Summarize a daily IC Series with mean, sample standard deviation, standard error and t-statistic.", "mapping", ("The t-statistic uses the source function's independent-observation approximation.",), ("operation", "project1_function", "mean_ic", "std_ic", "n_observations", "standard_error", "t_statistic")),
 OperationContract("p1.alpha.ic_statistics", "alpha_evaluation.ic", "calculate_ic_statistics", "ic_df", (), ("ic_column",), "Calculate summary statistics for an IC DataFrame column.", "mapping", (), ("operation", "project1_function", "mean_ic", "std_ic", "n_observations", "standard_error", "t_statistic")),
 OperationContract("p1.decay.ic", "signal_decay.decay", "calculate_ic_decay", "panel", ("signal_column",), ("horizons", "price_column", "date_column", "group_column", "min_observations"), "IC and Rank IC across forward horizons.", "dataframe", ("Requires adjusted prices and date/entity identifiers; horizons are trading observations within entity.",)),
 OperationContract("p1.conditional.state_ic", "conditional_analysis.state_analysis", "calculate_state_ic", "panel", ("signal_column", "future_return_column", "state_column"), ("method", "date_column", "min_observations"), "Cross-sectional IC by state.", "dataframe"),
 OperationContract("p1.conditional.interaction", "conditional_analysis.interaction_analysis", "calculate_daily_interaction_coefficients", "panel", ("signal_column", "state_column", "future_return_column"), ("date_column", "standardize_state", "min_observations"), "Daily conditional interaction coefficients.", "dataframe"),
 OperationContract("p1.conditional.state_difference_inference", "conditional_analysis.conditional_inference", "infer_state_difference", "ic_a", ("ic_b",), ("max_lag", "confidence_level"), "Paired HAC inference for the difference between two date-indexed state IC series.", "mapping", ("Inference uses dates common to both Series and applies HAC to paired daily differences.",), ("operation", "project1_function", "mean_ic_a", "mean_ic_b", "mean_ic_difference", "iid_se", "hac_se", "t_statistic", "p_value_two_sided", "ci_lower", "ci_upper", "n_common_dates", "max_lag"), _validate_state_difference),
 OperationContract("p1.conditional.interaction_inference", "conditional_analysis.conditional_inference", "infer_interaction_coefficient_series", "daily_results", (), ("coefficient_column", "max_lag", "confidence_level"), "HAC inference for daily conditional interaction coefficients.", "mapping", (), ("operation", "project1_function", "mean_interaction", "iid_standard_error", "hac_standard_error", "t_statistic", "p_value_two_sided", "confidence_interval_lower", "confidence_interval_upper", "n_dates", "max_lag", "confidence_level"), _validate_interaction_inference),
 OperationContract("p1.conditional.date_state_ic", "conditional_analysis.state_analysis", "calculate_date_state_ic", "panel", ("signal_column", "future_return_column", "state_column"), ("date_column", "method", "min_observations"), "Calculate date-level cross-sectional IC separately within each state.", "dataframe", ("Produces one row per date/state pair and is the input to state-difference inference.",), _PANEL_OUTPUT_KEYS, _validate_date_state_ic),
 OperationContract("p1.conditional.state_difference_from_daily_ic", "quant_agent.adapters.project1_operations", "_infer_state_difference_from_daily_ic", "daily_state_ic", ("state_a", "state_b"), ("date_column", "state_column", "ic_column", "max_lag", "confidence_level"), "Select two states from date-level conditional IC data and run paired HAC inference.", "mapping", ("The wrapper sorts dates, extracts one IC per state/date, then delegates paired HAC calculations to Project 1 infer_state_difference.",), ("operation", "project1_function", "mean_ic_a", "mean_ic_b", "mean_ic_difference", "iid_se", "hac_se", "t_statistic", "p_value_two_sided", "ci_lower", "ci_upper", "n_common_dates", "max_lag"), _validate_state_difference_from_daily_ic),
 OperationContract("p1.conditional.signal_gate", "conditional_analysis.conditional_signal", "apply_state_gate", "panel", ("signal_column", "state_column", "active_state"), ("output_column",), "Create a state-gated signal while preserving original panel columns.", "dataframe"),
 OperationContract("p1.conditional.scale_binary_state", "conditional_analysis.conditional_signal", "apply_binary_state_scaling", "panel", ("signal_column", "state_column"), ("low_state_multiplier", "high_state_multiplier", "output_column"), "Scale a signal with distinct binary-state multipliers.", "dataframe", ("The Project 1 function validates binary state values.",), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.scale_continuous_state", "conditional_analysis.conditional_signal", "apply_continuous_state_scaling", "panel", ("signal_column", "state_column", "state_coefficient"), ("output_column",), "Scale a signal continuously by a state variable.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.scale_clipped_state", "conditional_analysis.conditional_signal", "apply_clipped_state_scaling", "panel", ("signal_column", "state_column", "state_coefficient"), ("minimum_multiplier", "maximum_multiplier", "output_column"), "Scale a signal by a clipped state multiplier.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.winsorize_state", "conditional_analysis.conditional_signal", "winsorize_state", "panel", ("state_column",), ("lower_quantile", "upper_quantile", "output_column", "date_column", "cross_sectional"), "Winsorize a state column globally or within each date.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.standardize_state", "conditional_analysis.conditional_signal", "standardize_state_cross_sectionally", "panel", ("state_column",), ("date_column", "output_column"), "Standardize a state variable cross-sectionally by date.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.summarize_states", "conditional_analysis.state_analysis", "calculate_state_summary", "date_state_ic", (), ("state_column", "ic_column"), "Summarize date-level state IC means, dispersion, counts and positive frequency.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.conditional.compare_states", "conditional_analysis.state_analysis", "compare_states", "state_summary", (), ("state_column", "ic_column"), "Calculate descriptive pairwise differences in state mean IC.", "dataframe", ("This is descriptive comparison; use paired state-difference inference for statistical testing.",), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.falsification.parameter_robustness", "falsification.parameter_robustness", "run_parameter_robustness", "panel", (), ("lookbacks", "holding_horizons", "baseline_lookback", "baseline_horizon", "n_quantiles", "gross_exposure", "price_column", "group_column", "date_column", "market_factor", "cost_rates_bps", "periods_per_year", "hac_bandwidth"), "Run Project 1 lookback and holding-period robustness.", "tuple", ("Uses Project 1's price/signal feature assumptions; verify all kwargs against the installed version." ,)),
 OperationContract("p1.falsification.placebo_permutation", "falsification.placebo_permutation", "run_placebo_permutation_test", "panel", (), ("portfolio_types", "n_permutations", "random_seed", "n_quantiles", "gross_exposure", "hac_max_lag"), "Project 1 placebo/permutation test.", "mapping_or_tuple", ("Statistical assumptions and required panel columns are defined by Project 1.",)),
 OperationContract("p1.falsification.regime_robustness", "falsification.regime_robustness", "run_regime_robustness", "panel", ("universe_name",), ("spec",), "Project 1 regime robustness workflow.", "mapping_or_tuple", ("Pass only parameters accepted by the installed function signature.",)),
 OperationContract("p1.falsification.subperiod_stability", "falsification.subperiod_stability", "run_subperiod_stability_analysis", "panel", ("signal_column", "return_column", "subperiods"), ("date_column", "group_column", "n_quantiles", "gross_exposure", "periods_per_year"), "Project 1 chronological subperiod stability analysis.", "mapping_or_tuple"),
 OperationContract("p1.falsification.universe_robustness", "falsification.universe_robustness", "run_universe_experiment", "panel", ("universe_name",), ("spec",), "Project 1 investment-universe robustness experiment.", "mapping_or_tuple"),
 OperationContract("p1.signals.reversal", "signals.reversal", "calculate_reversal_signal", "panel", ("return_column",), ("signal_column", "date_column", "symbol_column"), "Calculate a reversal signal from an existing return column.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.signals.add_reversal_features", "signals.reversal", "add_reversal_signals", "panel", (), ("lookback_periods", "date_column", "symbol_column"), "Add reversal signals for configured trailing lookbacks.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.validation.oos_split", "validation.oos", "chronological_oos_split", "panel", ("split_date",), ("date_column",), "Chronological discovery/OOS split.", "mapping"),
 OperationContract("p1.validation.oos_evaluation", "validation.oos_engine", "run_oos_evaluation", "development_df", ("oos_df",), ("signal_column", "return_column", "date_column", "symbol_column", "n_quantiles", "gross_exposure"), "Project 1 OOS evaluation engine.", "mapping_or_tuple"),
 OperationContract(
     "p1.portfolio.build_equal_weight_long_short",
     "portfolio.construction",
     "build_equal_weight_long_short_portfolio",
     "panel",
     ("signal_column", "return_column"),
     ("date_column", "group_column", "n_quantiles", "gross_exposure"),
     "Construct equal-weighted long-short portfolio from a signal.",
     "mapping_or_tuple",
 ),
 OperationContract(
     "p1.portfolio.calculate_turnover",
     "portfolio.construction",
     "calculate_turnover",
     "weights",
     (),
     ("weight_column", "date_column", "group_column"),
     "Calculate portfolio turnover from security-level portfolio weights.",
     "dataframe",
 ),
 OperationContract(
     "p1.costs.transaction_costs",
     "costs.transaction_costs",
     "calculate_transaction_costs",
     "turnover",
     ("cost_rate",),
     (),
     "Calculate transaction costs from portfolio turnover and a cost rate.",
     "series",
 ),
 OperationContract(
     "p1.costs.net_returns",
     "costs.transaction_costs",
     "calculate_net_portfolio_returns",
     "gross_returns",
     ("turnover", "cost_rate"),
     (),
     "Calculate net portfolio returns after transaction costs.",
     "series",
 ),
 OperationContract("p1.costs.break_even_cost", "costs.transaction_costs", "calculate_break_even_cost_rate", "incremental_returns", ("turnover",), (), "Estimate break-even transaction cost rate.", "mapping_or_tuple"),
 OperationContract("p1.costs.summarize", "costs.transaction_costs", "summarize_transaction_costs", "turnover", ("cost_rate",), ("periods_per_year",), "Summarize turnover-based transaction costs.", "mapping", (), ("operation", "project1_function", "cost_rate", "mean_daily_cost", "median_daily_cost", "p95_daily_cost", "annualized_cost", "mean_daily_turnover", "n_periods")),
 OperationContract("p1.risk.factor_regression", "risk.factor_analysis", "calculate_factor_regression", "portfolio_returns", ("factor_returns",), ("risk_free_rate",), "Regress portfolio returns on supplied factor data.", "mapping_or_tuple"),
 OperationContract("p1.risk.factor_hac_inference", "risk.factor_inference", "calculate_factor_hac_inference", "portfolio_returns", ("factor_returns",), ("risk_free_rate", "bandwidth", "confidence_level"), "HAC inference for factor regression coefficients.", "mapping_or_tuple"),
 OperationContract("p1.risk.portfolio_volatility", "risk.portfolio_risk", "calculate_annualized_volatility", "returns", (), ("periods_per_year",), "Annualized portfolio volatility.", "scalar_or_mapping"),
 OperationContract("p1.risk.max_drawdown", "risk.portfolio_risk", "calculate_max_drawdown", "returns", (), (), "Portfolio maximum drawdown.", "scalar_or_mapping"),
 OperationContract("p1.risk.sortino", "risk.portfolio_risk", "calculate_sortino_ratio", "returns", (), ("periods_per_year", "target_return"), "Portfolio Sortino ratio.", "scalar_or_mapping"),
 OperationContract("p1.risk.market_beta", "risk.portfolio_risk", "calculate_market_beta", "portfolio_returns", ("benchmark_returns",), (), "Portfolio market beta.", "scalar_or_mapping"),
 OperationContract("p1.risk.jensens_alpha", "risk.portfolio_risk", "calculate_jensens_alpha", "portfolio_returns", ("benchmark_returns",), ("risk_free_rate", "periods_per_year"), "Calculate annualized Jensen's alpha from aligned portfolio and benchmark returns.", "scalar_or_mapping"),
 OperationContract("p1.risk.factor_neutralization", "risk.factor_neutralization", "run_factor_neutralization", "panel", (), ("**kwargs",), "Project 1 factor-neutralized alpha workflow.", "mapping_or_tuple"),
 OperationContract("p1.alpha.future_returns", "alpha_evaluation.ic", "calculate_future_returns", "panel", (), ("price_column", "horizon", "date_column", "group_column"), "Construct a single-horizon future return panel within each security; horizon counts observed rows, not exchange-calendar sessions.", "dataframe", ("Rows are sorted by security/date and the index is reset. Date/security keys must be unique; observed prices must be finite and positive. Future return values are outcomes; do not use them as same-period signal inputs. Calendar alignment and point-in-time price provenance are caller/data responsibilities.",), _PANEL_OUTPUT_KEYS, _validate_future_return),
 OperationContract("p1.decay.forward_returns", "signal_decay.decay", "calculate_forward_returns", "panel", (), ("price_column", "horizons", "date_column", "group_column"), "Construct forward return outcomes for multiple horizons within each security.", "dataframe", ("Horizon values count security-level observations. Forward return columns contain future outcomes and must not be used as contemporaneous features.",), _PANEL_OUTPUT_KEYS, _validate_forward_returns),
 OperationContract("p1.decay.ic_inference", "signal_decay.decay_inference", "infer_ic_decay", "ic_df", (), ("horizons", "bandwidth", "horizon_column", "ic_column", "confidence_level", "min_observations"), "HAC inference by forecast horizon from date-level IC observations.", "dataframe", ("Input must contain one IC observation per date and horizon; this operation does not create date-level IC data.",), _PANEL_OUTPUT_KEYS, _validate_decay_inference),
 OperationContract("p1.decay.non_overlapping_ic_inference", "signal_decay.decay_inference", "infer_non_overlapping_ic_decay", "ic_df", (), ("horizons", "bandwidth", "horizon_column", "date_column", "ic_column", "confidence_level", "min_observations"), "Non-overlapping HAC robustness inference by forecast horizon.", "dataframe", ("Input must contain date-level IC observations; Project 1 selects observations at the horizon spacing.",), _PANEL_OUTPUT_KEYS, _validate_decay_inference),
 OperationContract("p1.decay.ic_observations", "quant_agent.adapters.project1_operations", "_build_daily_decay_ic_observations", "panel", ("signal_column",), ("horizons", "price_column", "date_column", "group_column", "min_observations"), "Build date-level IC observations for each forward-return horizon using Project 1 decay functions.", "dataframe", ("Returns rows with date, horizon and IC. It reuses Project 1 forward-return and horizon-IC calculations; it does not use future outcomes as features.",), ("operation", "project1_function", "data", "row_count", "columns"), _validate_decay_observations),
 OperationContract("p1.features.returns", "data.features.returns", "add_return_features", "panel", (), ("price_column", "periods", "date_column", "group_column"), "Add security-level simple, log, and trailing returns.", "dataframe", ("Returns are computed independently per security; rows are returned in date/security order.",), _PANEL_OUTPUT_KEYS, _validate_return_features),
 OperationContract("p1.features.volatility", "data.features.volatility", "add_volatility_features", "panel", (), ("return_column", "windows", "annualize", "periods_per_year", "date_column", "group_column", "lag_state"), "Add rolling volatility, variance, and return-shock features.", "dataframe", ("Rolling calculations are per security. lag_state defaults to false and includes the current observation; set true when a lagged state is required.",), _PANEL_OUTPUT_KEYS, _validate_volatility_features),
 OperationContract("p1.features.liquidity", "data.features.liquidity", "add_liquidity_features", "panel", (), ("price_column", "volume_column", "return_column", "turnover_column", "shares_outstanding_column", "window", "date_column", "group_column", "exclude_current_from_average"), "Add traded-value, average-dollar-volume, Amihud, and optional share-turnover features.", "dataframe", ("Rolling measures are per security. exclude_current_from_average defaults to false; set true to exclude the current observation from the average.",), _PANEL_OUTPUT_KEYS, _validate_liquidity_features),
 OperationContract("p1.features.volume", "data.features.volume", "add_volume_features", "panel", (), ("volume_column", "window", "date_column", "group_column", "volume_threshold", "exclude_current_from_average"), "Add average-volume, volume-ratio, log-volume, z-score, and regime features.", "dataframe", ("Rolling measures are per security. exclude_current_from_average defaults to false for the average-volume feature; the z-score uses prior observations.",), _PANEL_OUTPUT_KEYS, _validate_volume_features),
 OperationContract("p1.data.clean_market_data", "data.cleaner", "clean_market_data", "panel", (), ("require_series_eq",), "Validate and clean canonical NSE market data, identifiers and duplicate observations.", "dataframe", ("The Project 1 cleaner rejects duplicate Date/Symbol keys and drops missing/invalid market rows according to its documented policy.",), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.data.build_research_panel", "data.panel", "build_research_panel", "nse_panel", ("membership",), ("start_date", "end_date"), "Build a point-in-time Nifty 100 panel from market data and membership intervals.", "dataframe", ("Membership intervals are inclusive and validated for overlap.",), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.data.apply_corporate_actions", "quant_agent.adapters.project1_operations", "_apply_corporate_action_records", "prices", ("actions",), ("price_columns",), "Apply typed split, bonus, dividend and rights adjustments from validated action records.", "dataframe", ("Accepts mappings converted to Project 1 CorporateAction instances; dividend/rights adjustments require prior closing prices.",), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.data.build_adjusted_research_panel", "data.corporate_actions", "build_adjusted_research_panel", "panel", ("usable_events",), (), "Build adjusted market data and an audit table from parsed corporate-action events.", "tuple", (), ("operation", "project1_function", "result_1", "result_2")),
 OperationContract("p1.data.build_nifty50_panel", "data.nifty50_research", "build_nifty50_research_panel", "canonical_panel", ("membership",), (), "Build a Nifty 50 point-in-time panel from canonical data and membership intervals.", "dataframe", (), _PANEL_OUTPUT_KEYS),
 OperationContract("p1.portfolio.returns", "portfolio.construction", "calculate_portfolio_returns", "weights", (), ("weight_column", "return_column", "date_column"), "Calculate daily portfolio returns from security-level weights and forward returns.", "dataframe", ("Project 1 drops rows with missing weights or returns. Date-t weights are assumed to be decided before and paired with the subsequent holding-interval return supplied in return_column; the operation cannot verify that temporal provenance. Duplicate Date/Symbol positions are rejected. This calculation does not model execution or trading frictions.",), ("operation", "project1_function", "data", "row_count", "columns", "portfolio_returns"), _validate_portfolio_returns, _portfolio_return_outputs),
 OperationContract("p1.portfolio.exposure_statistics", "portfolio.construction", "calculate_exposure_statistics", "weights", (), ("weight_column", "date_column"), "Calculate daily net, gross, long, and short exposure from security-level weights.", "dataframe", ("Missing or non-finite weights are rejected by the executor boundary.",), _PANEL_OUTPUT_KEYS, _validate_portfolio_exposure),
)




def _normalize(value: Any) -> dict[str, Any]:
    """Expose named outputs while preserving original DataFrames and Series."""
    if isinstance(value, Mapping):
        return dict(value)

    if isinstance(value, tuple):
        result: dict[str, Any] = {}

        for index, item in enumerate(value, start=1):
            result_key = f"result_{index}"
            result[result_key] = item

            # Expose DataFrame columns as flat output keys, e.g.
            # result_2_portfolio_return, without replacing the original frame.
            if isinstance(item, pd.DataFrame):
                for column in item.columns:
                    result[f"{result_key}_{column}"] = item[column]

        return result

    if isinstance(value, pd.DataFrame):
        result = {
            "data": value,
            "row_count": int(len(value)),
            "columns": list(value.columns),
        }

        for column in value.columns:
            result[str(column)] = value[column]

        return result

    if isinstance(value, pd.Series):
        return {
            "series": value,
            "count": int(value.notna().sum()),
            "name": value.name,
        }

    return {"value": value}




def _resolve(contract: OperationContract) -> Callable[..., Any]:
    _ensure_project1_importable()
    module_name = (
        contract.module
        if contract.module.startswith("quant_agent.")
        else f"src.{contract.module}"
    )
    module = importlib.import_module(module_name)
    fn = getattr(module, contract.function)
    if not callable(fn):
        raise TypeError(f"Project 1 target is not callable: {contract.module}.{contract.function}")
    return fn


def validate_contract_signatures() -> dict[str, str]:
    """Verify each declared Project 1 target exists and contract params are real parameters."""
    report: dict[str, str] = {}
    for contract in CONTRACTS:
        fn = _resolve(contract)
        sig = inspect.signature(fn)
        params = sig.parameters
        first_positional = next(iter(params), None)
        missing_required = [
            parameter.name
            for parameter in params.values()
            if parameter.name != first_positional
            and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and parameter.default is inspect.Parameter.empty
            and parameter.name not in contract.required_parameters
        ]
        if missing_required:
            raise ValueError(
                f"{contract.name} omits required callable parameters from its contract: "
                f"{missing_required}"
            )
        missing = [p for p in (*contract.required_parameters, *contract.optional_parameters)
                   if p != "**kwargs" and p not in params]
        # Some Project 1 routines intentionally accept **kwargs; explicitly record that fact.
        has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        missing = [p for p in missing if not (has_varkw and p in contract.optional_parameters)]
        if missing:
            raise TypeError(f"Contract {contract.name} disagrees with Project 1 signature {sig}; missing {missing}")
        positional = next(iter(params), None)
        undeclared_required = [p.name for p in params.values()
            if p.name != positional and p.default is inspect.Parameter.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and p.name not in contract.required_parameters and p.name not in contract.optional_parameters]
        if undeclared_required:
            raise TypeError(f"Contract {contract.name} omits required Project 1 inputs {undeclared_required}; signature={sig}")
        report[contract.name] = str(sig)
    return report


def make_handler(contract: OperationContract) -> Callable[[Any, Mapping[str, Any]], Mapping[str, Any]]:
    """Create a generic handler; inputs are the data object plus explicit function kwargs."""
    def handler(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        if contract.data_input not in inputs:
            raise ValueError(f"{contract.name} requires data input {contract.data_input!r}")
        data = inputs[contract.data_input]
        fn = _resolve(contract)
        sig = inspect.signature(fn)
        kwargs = {k: v for k, v in inputs.items() if k != contract.data_input}
        unknown = set(kwargs) - set(sig.parameters)
        accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if unknown and not accepts_kwargs:
            raise ValueError(f"Unsupported parameters for {contract.name}: {sorted(unknown)}; signature={sig}")
        missing = [p for p in contract.required_parameters if p not in kwargs]
        if missing:
            raise ValueError(f"{contract.name} missing required parameters: {missing}")
        if contract.runtime_validator is not None:
            contract.runtime_validator(data, kwargs)
        # Most Project 1 routines use a dataframe/series as the first positional argument.
        result = fn(data, **kwargs)
        normalized = (
            dict(contract.result_adapter(result))
            if contract.result_adapter is not None
            else _normalize(result)
        )
        normalized.setdefault("operation", contract.name)
        normalized.setdefault("project1_function", f"src.{contract.module}.{contract.function}")
        if contract.output_keys:
            normalized = {key: normalized[key] for key in contract.output_keys if key in normalized}
        return normalized
    handler.__name__ = "handle_" + contract.name.replace(".", "_")
    return handler


def register_project1_operations(registry: Any, *, verify_signatures: bool = True) -> Any:
    """Register every declared Project 1 operation in a Project 2 OperationRegistry."""
    from quant_agent.research.operation_registry import OperationDefinition
    if verify_signatures:
        validate_contract_signatures()
    for contract in CONTRACTS:
        fn = _resolve(contract)
        params = inspect.signature(fn).parameters
        first_positional = next(iter(params), None)
        optional = {p for p in params if p != first_positional and p not in contract.required_parameters}
        optional.discard("self")
        optional.discard("kwargs")
        optional.update(
            parameter
            for parameter in contract.optional_parameters
            if parameter not in {"**kwargs", "kwargs", "self"}
        )
        # The data object is a required input; other required args are part of the contract.
        required = {contract.data_input, *contract.required_parameters}
        optional -= required
        # Inputs not represented by the signature are rejected by handler too.
        output_keys = _contract_output_keys(contract)
        declared_inputs = required | optional
        dataframe_inputs = {
            "panel", "weights", "ic_df", "date_state_ic", "state_summary",
            "development_df", "oos_df", "nse_panel", "prices", "canonical_panel",
            "daily_results", "daily_state_ic",
        }
        series_inputs = {
            "ic_series", "daily_ic", "ic_a", "turnover", "gross_returns", "returns",
            "benchmark_returns", "factor_returns",
        }
        input_types = {
            name: ("dataframe" if name in dataframe_inputs else "series")
            for name in declared_inputs
            if name in dataframe_inputs or name in series_inputs
        }
        output_types: dict[str, str] = {}
        if contract.output_kind == "dataframe" and "data" in output_keys:
            output_types["data"] = "dataframe"
        if contract.name == "p1.validation.oos_split":
            output_types.update(result_1="dataframe", result_2="dataframe")
        if contract.name == "p1.portfolio.returns":
            output_types["portfolio_returns"] = "series"
        registry.register(OperationDefinition(
            name=contract.name,
            handler=make_handler(contract),
            required_inputs=frozenset(required),
            optional_inputs=frozenset(optional),
            description=contract.description,
            output_keys=frozenset(output_keys),
            input_types=input_types,
            output_types=output_types,
            allow_dynamic_output_keys=(
                contract.output_kind == "dataframe"
                or contract.name == "p1.portfolio.build_equal_weight_long_short"
            ),
        ))
    return registry


def project1_operation_catalog() -> list[dict[str, Any]]:
    """Machine-readable operation inventory, including data inputs and caveats."""
    catalog = []
    for contract in CONTRACTS:
        fn = _resolve(contract)
        params = inspect.signature(fn).parameters
        first_positional = next(iter(params), None)
        required_inputs = {contract.data_input, *contract.required_parameters}
        optional_inputs = {p for p in params if p != first_positional}
        optional_inputs.discard("self")
        optional_inputs.discard("kwargs")
        optional_inputs -= required_inputs
        item = {
            "name": contract.name,
            "target": (
                f"{contract.module}.{contract.function}"
                if contract.module.startswith("quant_agent.")
                else f"src.{contract.module}.{contract.function}"
            ),
            "data_input": contract.data_input,
            "required_inputs": sorted(required_inputs),
            "optional_inputs": sorted(optional_inputs),
            "required_parameters": list(contract.required_parameters),
            "optional_parameters": list(contract.optional_parameters),
            "output_kind": contract.output_kind,
            "output_keys": list(_contract_output_keys(contract)),
            "description": contract.description,
            "caveats": list(contract.caveats),
        }
        catalog.append(item)
    return catalog


def _contract_output_keys(contract: OperationContract) -> tuple[str, ...]:
    return contract.output_keys or (
        "operation", "project1_function", "data", "row_count", "columns", "value",
        "series", "count", "name", "result_1", "result_2", "result_3", "summary", "results",
    )


def build_composable_registry(include_builtin: bool = True) -> Any:
    """Build Project 2's built-ins plus all Project 1 operations in one registry."""
    from quant_agent.research.operation_registry import OperationRegistry, build_builtin_registry
    registry = build_builtin_registry() if include_builtin else OperationRegistry()
    return register_project1_operations(registry)
