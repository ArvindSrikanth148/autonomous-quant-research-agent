"""
Volatility features for conditional alpha research.

This module constructs historical volatility measures that can be
used to investigate whether the short-term reversal effect depends
on the volatility state of a security or the broader market.

All volatility features are backward-looking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_return_column(
    df: pd.DataFrame,
    return_column: str,
) -> None:
    """Validate that the requested return column exists and is numeric."""

    if return_column not in df.columns:
        raise ValueError(f"Missing return column: {return_column}")

    if not pd.api.types.is_numeric_dtype(df[return_column]):
        raise TypeError(f"{return_column} must be numeric.")


def calculate_rolling_volatility(
    df: pd.DataFrame,
    return_column: str = "log_return_1d",
    window: int = 20,
    annualize: bool = True,
    periods_per_year: int = 252,
    date_column: str = "Date",
    group_column: str = "Symbol",
    volatility_column: str = "rolling_volatility",
) -> pd.DataFrame:
    """Calculate rolling historical volatility for each security."""

    validate_return_column(df, return_column)

    if date_column not in df.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if group_column not in df.columns:
        raise ValueError(f"Missing group column: {group_column}")

    if window < 2:
        raise ValueError("window must be at least 2.")

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = (
        result
        .sort_values([group_column, date_column])
        .reset_index(drop=True)
    )

    rolling_std = (
        result.groupby(group_column)[return_column]
        .transform(
            lambda x: x.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=1)
        )
    )

    if annualize:
        rolling_std = rolling_std * np.sqrt(periods_per_year)

    result[volatility_column] = rolling_std
    return result


def calculate_rolling_variance(
    df: pd.DataFrame,
    return_column: str = "log_return_1d",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    variance_column: str = "rolling_variance",
) -> pd.DataFrame:
    """Calculate rolling historical variance for each security."""

    validate_return_column(df, return_column)

    if date_column not in df.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if group_column not in df.columns:
        raise ValueError(f"Missing group column: {group_column}")

    if window < 2:
        raise ValueError("window must be at least 2.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = (
        result
        .sort_values([group_column, date_column])
        .reset_index(drop=True)
    )

    result[variance_column] = (
        result.groupby(group_column)[return_column]
        .transform(
            lambda x: x.rolling(
                window=window,
                min_periods=window,
            ).var(ddof=1)
        )
    )

    return result


def calculate_return_zscore(
    df: pd.DataFrame,
    return_column: str = "log_return_1d",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    zscore_column: str = "return_zscore",
    lag_current_observation: bool = False,
) -> pd.DataFrame:
    """Calculate a rolling standardized return."""

    validate_return_column(df, return_column)

    if date_column not in df.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if group_column not in df.columns:
        raise ValueError(f"Missing group column: {group_column}")

    if window < 2:
        raise ValueError("window must be at least 2.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = (
        result
        .sort_values([group_column, date_column])
        .reset_index(drop=True)
    )

    grouped_returns = result.groupby(group_column)[return_column]

    rolling_mean = grouped_returns.transform(
        lambda x: x.rolling(
            window=window,
            min_periods=window,
        ).mean()
    )

    rolling_std = grouped_returns.transform(
        lambda x: x.rolling(
            window=window,
            min_periods=window,
        ).std(ddof=1)
    )

    if lag_current_observation:
        rolling_mean = rolling_mean.groupby(result[group_column]).shift(1)
        rolling_std = rolling_std.groupby(result[group_column]).shift(1)

    result[zscore_column] = (
        result[return_column] - rolling_mean
    ) / rolling_std

    return result


def add_volatility_features(
    df: pd.DataFrame,
    return_column: str = "log_return_1d",
    windows: tuple[int, ...] = (20,),
    annualize: bool = True,
    periods_per_year: int = 252,
    date_column: str = "Date",
    group_column: str = "Symbol",
    lag_state: bool = False,
) -> pd.DataFrame:
    """Add rolling volatility, variance, and return-shock features."""

    if not windows:
        raise ValueError("windows must contain at least one window.")

    windows = tuple(int(window) for window in windows)

    if any(window < 2 for window in windows):
        raise ValueError("Every volatility window must be at least 2.")

    if len(set(windows)) != len(windows):
        raise ValueError("windows must not contain duplicate values.")

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")

    validate_return_column(df, return_column)

    # These checks are written directly here intentionally so that
    # there is no unresolved validate_panel_keys reference.
    if date_column not in df.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if group_column not in df.columns:
        raise ValueError(f"Missing group column: {group_column}")

    result = df.copy()

    for window in windows:
        result = calculate_rolling_volatility(
            result,
            return_column=return_column,
            window=window,
            annualize=annualize,
            periods_per_year=periods_per_year,
            date_column=date_column,
            group_column=group_column,
            volatility_column=f"rolling_volatility_{window}",
        )

        result = calculate_rolling_variance(
            result,
            return_column=return_column,
            window=window,
            date_column=date_column,
            group_column=group_column,
            variance_column=f"rolling_variance_{window}",
        )

        result = calculate_return_zscore(
            result,
            return_column=return_column,
            window=window,
            date_column=date_column,
            group_column=group_column,
            zscore_column=f"return_zscore_{window}",
            lag_current_observation=lag_state,
        )

    return result
