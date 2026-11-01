"""
Conditional state analysis for short-term reversal research.

Evaluates whether reversal-signal IC changes across predefined
states such as high/low volatility, liquidity, volume, or shocks.

The module preserves date-level IC observations so that later
time-series inference can account for serial dependence.
"""
from __future__ import annotations

import pandas as pd


def validate_state_inputs(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    date_column: str = "Date",
) -> None:
    """Validate inputs required for conditional IC analysis."""
    required = {
        signal_column, future_return_column, state_column, date_column
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for column in (
        signal_column,
        future_return_column,
        state_column,
    ):
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} must be numeric.")


def _validate_method(method: str) -> None:
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'.")


def _cross_sectional_ic(
    group: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    method: str,
    min_observations: int,
) -> float:
    subset = group[[signal_column, future_return_column]].dropna()
    if len(subset) < min_observations:
        return float("nan")
    if subset[signal_column].nunique() < 2:
        return float("nan")
    if subset[future_return_column].nunique() < 2:
        return float("nan")
    return float(
        subset[signal_column].corr(
            subset[future_return_column],
            method=method,
        )
    )


def calculate_state_ic(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    method: str = "spearman",
    date_column: str = "Date",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate pooled state-level descriptive IC.

    This is descriptive only. For inference, use
    calculate_date_state_ic() and conditional_inference.py.
    """
    validate_state_inputs(
        df, signal_column, future_return_column, state_column, date_column
    )
    _validate_method(method)

    records = []
    for state, group in df.groupby(state_column, dropna=True):
        subset = group[[signal_column, future_return_column]].dropna()
        ic = _cross_sectional_ic(
            group, signal_column, future_return_column,
            method, min_observations
        )
        records.append({
            "state": state,
            "n_observations": len(subset),
            "ic": ic,
        })
    return pd.DataFrame(records)


def calculate_date_state_ic(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    date_column: str = "Date",
    method: str = "spearman",
    min_observations: int = 3,
) -> pd.DataFrame:
    """Calculate one cross-sectional IC observation per date-state pair."""
    validate_state_inputs(
        df, signal_column, future_return_column, state_column, date_column
    )
    _validate_method(method)

    result = []
    for (date, state), group in df.groupby(
        [date_column, state_column], dropna=True
    ):
        subset = group[[signal_column, future_return_column]].dropna()
        ic = _cross_sectional_ic(
            group, signal_column, future_return_column,
            method, min_observations
        )
        result.append({
            date_column: date,
            "state": state,
            "n_observations": len(subset),
            "ic": ic,
        })

    return (
        pd.DataFrame(result)
        .sort_values([date_column, "state"])
        .reset_index(drop=True)
    )


def calculate_state_summary(
    date_state_ic: pd.DataFrame,
    state_column: str = "state",
    ic_column: str = "ic",
) -> pd.DataFrame:
    """Summarize the distribution of daily IC observations by state."""
    required = {state_column, ic_column}
    missing = required - set(date_state_ic.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    summary = (
        date_state_ic
        .groupby(state_column)[ic_column]
        .agg(mean_ic="mean", std_ic="std", n_dates="count")
        .reset_index()
    )

    positive_frequency = (
        date_state_ic.assign(
            positive_ic=date_state_ic[ic_column] > 0
        )
        .groupby(state_column)["positive_ic"]
        .mean()
        .reset_index(name="positive_ic_frequency")
    )

    return summary.merge(
        positive_frequency,
        on=state_column,
        how="left",
    )


def compare_states(
    state_summary: pd.DataFrame,
    state_column: str = "state",
    ic_column: str = "mean_ic",
) -> pd.DataFrame:
    """Calculate descriptive pairwise differences in state mean IC."""
    required = {state_column, ic_column}
    missing = required - set(state_summary.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    states = state_summary[state_column].dropna().unique()
    records = []

    for i, state_a in enumerate(states):
        for state_b in states[i + 1:]:
            ic_a = state_summary.loc[
                state_summary[state_column] == state_a, ic_column
            ]
            ic_b = state_summary.loc[
                state_summary[state_column] == state_b, ic_column
            ]
            if len(ic_a) == 0 or len(ic_b) == 0:
                continue
            records.append({
                "state_a": state_a,
                "state_b": state_b,
                "mean_ic_difference": float(ic_a.iloc[0] - ic_b.iloc[0]),
            })

    return pd.DataFrame(records)
