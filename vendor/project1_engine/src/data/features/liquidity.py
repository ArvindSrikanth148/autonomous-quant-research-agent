"""
Liquidity features for the point-in-time Nifty 100 research panel.

The NSE panel already contains Turnover, i.e. traded value. Where available,
this is preferred to Close * Volume because corporate-action-adjusted prices
should not be mixed with unadjusted share volume when measuring historical
trading activity.

Amihud illiquidity is:

    |return_t| / dollar_volume_t

where dollar_volume is the traded value in currency units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_liquidity_inputs(
    df: pd.DataFrame,
    price_column: str,
    volume_column: str,
    return_column: str,
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> None:
    """Validate the columns needed for liquidity features."""
    required = {
        price_column, volume_column, return_column,
        date_column, group_column
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for column in [price_column, volume_column, return_column]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} must be numeric.")


def calculate_dollar_volume(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    volume_column: str = "Volume",
    turnover_column: str | None = "Turnover",
    dollar_volume_column: str = "dollar_volume",
) -> pd.DataFrame:
    """
    Calculate traded value.

    If NSE Turnover is available, it is used directly. Otherwise the
    fallback is price * volume.
    """
    result = df.copy()

    if turnover_column is not None and turnover_column in result.columns:
        if not pd.api.types.is_numeric_dtype(result[turnover_column]):
            raise TypeError(f"{turnover_column} must be numeric.")
        if (result[turnover_column] < 0).any():
            raise ValueError("Turnover cannot be negative.")

        result[dollar_volume_column] = result[turnover_column]
        return result

    if price_column not in result.columns:
        raise ValueError(
            f"Missing price column: {price_column}; no usable Turnover column found."
        )
    if volume_column not in result.columns:
        raise ValueError(f"Missing volume column: {volume_column}")

    if (result[price_column] <= 0).any():
        raise ValueError("Price must be positive.")
    if (result[volume_column] < 0).any():
        raise ValueError("Volume cannot be negative.")

    result[dollar_volume_column] = (
        result[price_column] * result[volume_column]
    )
    return result


def calculate_average_dollar_volume(
    df: pd.DataFrame,
    dollar_volume_column: str = "dollar_volume",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    adv_column: str = "average_dollar_volume",
    exclude_current: bool = False,
) -> pd.DataFrame:
    """Calculate rolling average traded value separately by Symbol."""
    required = {dollar_volume_column, date_column, group_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if window <= 0:
        raise ValueError("window must be positive.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = result.sort_values([group_column, date_column]).reset_index(drop=True)

    grouped = result.groupby(group_column, sort=False)[dollar_volume_column]

    if exclude_current:
        result[adv_column] = grouped.transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean()
        )
    else:
        result[adv_column] = grouped.transform(
            lambda x: x.rolling(window, min_periods=window).mean()
        )

    return result


def calculate_amihud_illiquidity(
    df: pd.DataFrame,
    return_column: str = "log_return_1d",
    dollar_volume_column: str = "dollar_volume",
    illiquidity_column: str = "amihud_illiquidity",
) -> pd.DataFrame:
    """Calculate daily Amihud absolute-return-per-unit-traded-value."""
    required = {return_column, dollar_volume_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    invalid = result[dollar_volume_column] <= 0

    result[illiquidity_column] = np.where(
        invalid,
        np.nan,
        result[return_column].abs() / result[dollar_volume_column],
    )
    return result


def calculate_rolling_amihud(
    df: pd.DataFrame,
    illiquidity_column: str = "amihud_illiquidity",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    rolling_column: str = "rolling_amihud",
) -> pd.DataFrame:
    """Calculate rolling mean Amihud illiquidity by Symbol."""
    required = {illiquidity_column, date_column, group_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if window <= 0:
        raise ValueError("window must be positive.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = result.sort_values([group_column, date_column]).reset_index(drop=True)

    result[rolling_column] = (
        result.groupby(group_column, sort=False)[illiquidity_column]
        .transform(lambda x: x.rolling(window, min_periods=window).mean())
    )
    return result


def calculate_turnover_ratio(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    shares_outstanding_column: str = "SharesOutstanding",
    turnover_column: str = "turnover_ratio",
) -> pd.DataFrame:
    """Calculate share turnover if shares outstanding data is available."""
    required = {volume_column, shares_outstanding_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    invalid = result[shares_outstanding_column] <= 0

    result[turnover_column] = np.where(
        invalid,
        np.nan,
        result[volume_column] / result[shares_outstanding_column],
    )
    return result


def add_liquidity_features(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    volume_column: str = "Volume",
    return_column: str = "log_return_1d",
    turnover_column: str | None = "Turnover",
    shares_outstanding_column: str | None = None,
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    exclude_current_from_average: bool = False,
) -> pd.DataFrame:
    """Add traded-value, ADV, Amihud, and optional share-turnover features."""

    validate_liquidity_inputs(
        df,
        price_column=price_column,
        volume_column=volume_column,
        return_column=return_column,
        date_column=date_column,
        group_column=group_column,
    )

    result = calculate_dollar_volume(
        df,
        price_column=price_column,
        volume_column=volume_column,
        turnover_column=turnover_column,
    )

    result = calculate_average_dollar_volume(
        result,
        window=window,
        date_column=date_column,
        group_column=group_column,
        exclude_current=exclude_current_from_average,
    )

    result = calculate_amihud_illiquidity(
        result,
        return_column=return_column,
    )

    result = calculate_rolling_amihud(
        result,
        window=window,
        date_column=date_column,
        group_column=group_column,
    )

    if shares_outstanding_column is not None:
        result = calculate_turnover_ratio(
            result,
            shares_outstanding_column=shares_outstanding_column,
        )

    return result
