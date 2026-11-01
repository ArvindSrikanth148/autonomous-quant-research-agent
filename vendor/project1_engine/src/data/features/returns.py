"""
Return calculations for the point-in-time Nifty 100 research panel.

This module converts corporate-action-adjusted prices into security-level
returns. All calculations are performed independently for each Symbol.

Expected input columns:
    Date, Symbol, Close_adjusted

The functions do not apply corporate-action adjustments themselves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_price_data(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> None:
    """Validate the panel structure required for return calculation."""

    required = {price_column, date_column, group_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not pd.api.types.is_numeric_dtype(df[price_column]):
        raise TypeError(f"{price_column} must be numeric.")

    if df[price_column].isna().any():
        raise ValueError(f"{price_column} contains missing values.")

    if not np.isfinite(df[price_column]).all():
        raise ValueError(f"{price_column} contains non-finite values.")

    if (df[price_column] <= 0).any():
        raise ValueError(f"{price_column} must be strictly positive.")


def validate_price_series(prices: pd.Series) -> None:
    """Validate an individual positive, finite price series."""

    if prices.empty:
        raise ValueError("Price series cannot be empty.")

    if not np.isfinite(prices).all():
        raise ValueError("Price series contains non-finite values.")

    if (prices <= 0).any():
        raise ValueError("All prices must be strictly positive.")


def calculate_simple_returns(prices: pd.Series) -> pd.Series:
    """
    Calculate one-period simple returns.

        R_t = P_t / P_(t-1) - 1
    """
    validate_price_series(prices)
    return prices.pct_change()


def calculate_log_returns(prices: pd.Series) -> pd.Series:
    """
    Calculate one-period logarithmic returns.

        r_t = ln(P_t / P_(t-1))
    """
    validate_price_series(prices)
    return np.log(prices / prices.shift(1))


def calculate_compounded_return(
    prices: pd.Series,
    periods: int,
) -> pd.Series:
    """
    Calculate a trailing multi-period simple return.

        R_(t-k:t) = P_t / P_(t-k) - 1

    `periods` is measured in observations for the same security.
    """
    validate_price_series(prices)

    if not isinstance(periods, (int, np.integer)) or periods <= 0:
        raise ValueError("periods must be a positive integer.")

    return prices / prices.shift(periods) - 1


def add_return_features(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    periods: tuple[int, ...] = (1, 2, 3, 5, 10),
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Add security-level simple, log, and trailing returns.

    Unlike the original implementation, returns are calculated separately
    within each Symbol. This prevents the final observation of one stock
    from being divided by the first observation of another stock.

    The output is restored to Date-Symbol order.
    """

    validate_price_data(
        df,
        price_column=price_column,
        date_column=date_column,
        group_column=group_column,
    )

    if len(periods) == 0:
        raise ValueError("periods cannot be empty.")

    if any(not isinstance(p, (int, np.integer)) or p <= 0 for p in periods):
        raise ValueError("All periods must be positive integers.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])

    result = (
        result
        .sort_values([group_column, date_column])
        .reset_index(drop=True)
    )

    grouped_prices = result.groupby(group_column, sort=False)[price_column]

    result["return_1d"] = grouped_prices.pct_change()

    result["log_return_1d"] = grouped_prices.transform(
        lambda x: np.log(x / x.shift(1))
    )

    for period in sorted(set(periods)):
        if period == 1:
            continue

        result[f"return_{period}d"] = grouped_prices.transform(
            lambda x, p=period: x / x.shift(p) - 1
        )

    return result.sort_values([date_column, group_column]).reset_index(drop=True)
