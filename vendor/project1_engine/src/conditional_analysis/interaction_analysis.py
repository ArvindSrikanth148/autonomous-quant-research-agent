"""
Interaction analysis for conditional alpha research.

For each date, estimate:

    R_(i,t+h) = alpha_t
              + beta_t S_(i,t)
              + gamma_t Z_(i,t)
              + delta_t S_(i,t)Z_(i,t)
              + epsilon_(i,t+h)

The daily interaction coefficient delta_t is retained for
subsequent HAC time-series inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_interaction_inputs(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    date_column: str = "Date",
) -> None:
    """Validate inputs required for interaction regressions."""
    required = {
        signal_column, future_return_column, state_column, date_column
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for column in (
        signal_column, future_return_column, state_column
    ):
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} must be numeric.")


def prepare_interaction_data(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    date_column: str = "Date",
    standardize_state: bool = False,
) -> pd.DataFrame:
    """Prepare daily cross-sectional interaction-regression data."""
    validate_interaction_inputs(
        df, signal_column, future_return_column, state_column, date_column
    )

    result = df[
        [date_column, signal_column, future_return_column, state_column]
    ].copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = result.dropna(
        subset=[signal_column, future_return_column, state_column]
    )

    if standardize_state:
        def zscore(x: pd.Series) -> pd.Series:
            std = x.std(ddof=1)
            if pd.isna(std) or std == 0:
                return pd.Series(np.nan, index=x.index)
            return (x - x.mean()) / std

        result[state_column] = (
            result.groupby(date_column)[state_column]
            .transform(zscore)
        )
        result = result.dropna(subset=[state_column])

    result["interaction"] = (
        result[signal_column] * result[state_column]
    )
    return result


def calculate_cross_sectional_interaction(
    group: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    min_observations: int = 20,
) -> dict:
    """
    Estimate one daily OLS cross-sectional regression.

    Returns NaN coefficients if there are insufficient observations
    or the design matrix is rank deficient.
    """
    data = group[
        [signal_column, future_return_column, state_column]
    ].dropna()

    n = len(data)
    empty = {
        "alpha": np.nan,
        "signal_coefficient": np.nan,
        "state_coefficient": np.nan,
        "interaction_coefficient": np.nan,
        "n_observations": n,
        "r_squared": np.nan,
    }

    if n < min_observations:
        return empty

    y = data[future_return_column].to_numpy(dtype=float)
    signal = data[signal_column].to_numpy(dtype=float)
    state = data[state_column].to_numpy(dtype=float)
    interaction = signal * state

    X = np.column_stack([
        np.ones(n),
        signal,
        state,
        interaction,
    ])

    if np.linalg.matrix_rank(X) < X.shape[1]:
        return empty

    beta_hat = np.linalg.lstsq(
        X, y, rcond=None
    )[0]

    predictions = X @ beta_hat
    residuals = y - predictions
    ss_res = np.sum(residuals ** 2)
    ss_total = np.sum((y - y.mean()) ** 2)

    r_squared = (
        1.0 - ss_res / ss_total
        if ss_total > 0
        else np.nan
    )

    return {
        "alpha": float(beta_hat[0]),
        "signal_coefficient": float(beta_hat[1]),
        "state_coefficient": float(beta_hat[2]),
        "interaction_coefficient": float(beta_hat[3]),
        "n_observations": n,
        "r_squared": float(r_squared),
    }


def calculate_daily_interaction_coefficients(
    df: pd.DataFrame,
    signal_column: str,
    future_return_column: str,
    state_column: str,
    date_column: str = "Date",
    standardize_state: bool = False,
    min_observations: int = 20,
) -> pd.DataFrame:
    """Estimate the interaction regression separately by date."""
    data = prepare_interaction_data(
        df,
        signal_column,
        future_return_column,
        state_column,
        date_column,
        standardize_state,
    )

    records = []
    for date, group in data.groupby(date_column):
        result = calculate_cross_sectional_interaction(
            group,
            signal_column,
            future_return_column,
            state_column,
            min_observations,
        )
        result[date_column] = date
        records.append(result)

    if not records:
        raise ValueError(
            "No valid daily cross-sectional regressions could be estimated."
        )

    return (
        pd.DataFrame(records)
        .sort_values(date_column)
        .reset_index(drop=True)
    )


def summarize_interaction_coefficients(
    daily_results: pd.DataFrame,
) -> pd.DataFrame:
    """Produce descriptive summary statistics for daily interaction effects."""
    required = {
        "interaction_coefficient",
        "signal_coefficient",
        "state_coefficient",
    }
    missing = required - set(daily_results.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    interaction = daily_results["interaction_coefficient"]

    summary = {
        "mean_interaction": interaction.mean(),
        "mean_signal_coefficient": (
            daily_results["signal_coefficient"].mean()
        ),
        "mean_state_coefficient": (
            daily_results["state_coefficient"].mean()
        ),
        "n_dates": interaction.count(),
        "positive_interaction_frequency": (
            (interaction > 0).mean()
        ),
    }

    return pd.DataFrame([summary])
