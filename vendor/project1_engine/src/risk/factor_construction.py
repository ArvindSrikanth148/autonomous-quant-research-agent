from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_panel(
    df: pd.DataFrame,
    required_columns: list[str],
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> None:
    """
    Validate the research panel before constructing factor signals.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("df must not be empty.")

    if df[[date_column, group_column]].duplicated().any():
        raise ValueError(
            "Research panel contains duplicate "
            "(Date, Symbol) observations."
        )


def _cross_sectional_quantile_portfolios(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str,
    lower_quantile: float,
    upper_quantile: float,
) -> pd.Series:
    """
    Construct a long-short factor return series.

    On each date:
        long  = stocks in the upper signal quantile
        short = stocks in the lower signal quantile

    The factor return is:

        R_long - R_short

    Returns a Series indexed by Date.
    """

    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError(
            "Require 0 < lower_quantile < upper_quantile < 1."
        )

    rows = []

    for date, cross_section in df.groupby(date_column):
        data = cross_section[
            [signal_column, return_column]
        ].dropna()

        if data.empty:
            continue

        lower_cutoff = data[signal_column].quantile(
            lower_quantile
        )

        upper_cutoff = data[signal_column].quantile(
            upper_quantile
        )

        long_returns = data.loc[
            data[signal_column] >= upper_cutoff,
            return_column,
        ]

        short_returns = data.loc[
            data[signal_column] <= lower_cutoff,
            return_column,
        ]

        if long_returns.empty or short_returns.empty:
            continue

        factor_return = (
            long_returns.mean()
            - short_returns.mean()
        )

        rows.append(
            {
                date_column: date,
                "factor_return": factor_return,
            }
        )

    if not rows:
        return pd.Series(
            dtype=float,
            name="factor_return",
        )

    result = pd.DataFrame(rows)

    result[date_column] = pd.to_datetime(
        result[date_column]
    )

    return (
        result
        .set_index(date_column)["factor_return"]
        .sort_index()
        .rename("factor_return")
    )


def calculate_momentum_signal(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    lookback_days: int = 252,
    skip_recent_days: int = 21,
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Calculate a medium/long-horizon momentum signal.

    Momentum is measured using the return from
    t-lookback_days to t-skip_recent_days.

    Example:
        lookback_days = 252
        skip_recent_days = 21

    approximately represents 12-month momentum while
    excluding the most recent month.
    """

    _validate_panel(
        df,
        required_columns=[
            price_column,
            date_column,
            group_column,
        ],
        date_column=date_column,
        group_column=group_column,
    )

    result = df.copy()

    prices = result.groupby(group_column)[
        price_column
    ]

    past_price = prices.shift(
        lookback_days
        - skip_recent_days
    )

    recent_cutoff_price = prices.shift(
        skip_recent_days
    )

    result["momentum_signal"] = (
        recent_cutoff_price / past_price
    ) - 1.0

    return result


def construct_momentum_factor(
    df: pd.DataFrame,
    signal_column: str = "momentum_signal",
    forward_return_column: str = "forward_return_1d",
    date_column: str = "Date",
    lower_quantile: float = 0.30,
    upper_quantile: float = 0.70,
) -> pd.Series:
    """
    Construct a momentum factor as:

        Winners - Losers

    using cross-sectional momentum rankings.
    """

    _validate_panel(
        df,
        required_columns=[
            signal_column,
            forward_return_column,
            date_column,
            "Symbol",
        ],
        date_column=date_column,
        group_column="Symbol",
    )

    factor = _cross_sectional_quantile_portfolios(
        df=df,
        signal_column=signal_column,
        return_column=forward_return_column,
        date_column=date_column,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
    )

    return factor.rename("momentum_factor")


def construct_size_factor(
    df: pd.DataFrame,
    market_cap_column: str = "market_cap",
    forward_return_column: str = "forward_return_1d",
    date_column: str = "Date",
    lower_quantile: float = 0.30,
    upper_quantile: float = 0.70,
) -> pd.Series:
    """
    Construct a size factor as:

        Small - Large

    using point-in-time market capitalization.
    """

    _validate_panel(
        df,
        required_columns=[
            market_cap_column,
            forward_return_column,
            date_column,
            "Symbol",
        ],
        date_column=date_column,
        group_column="Symbol",
    )

    result = df.copy()

    # Smaller market capitalization receives the
    # stronger long-side ranking.
    result["_size_signal"] = -np.log(
        result[market_cap_column]
    )

    factor = _cross_sectional_quantile_portfolios(
        df=result,
        signal_column="_size_signal",
        return_column=forward_return_column,
        date_column=date_column,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
    )

    return factor.rename("size_factor")


def construct_value_factor(
    df: pd.DataFrame,
    value_signal_column: str = "book_to_market",
    forward_return_column: str = "forward_return_1d",
    date_column: str = "Date",
    lower_quantile: float = 0.30,
    upper_quantile: float = 0.70,
) -> pd.Series:
    """
    Construct a value factor as:

        High Value - Low Value

    using a point-in-time valuation signal such as
    book-to-market.

    The caller is responsible for ensuring that the
    fundamental data are point-in-time valid.
    """

    _validate_panel(
        df,
        required_columns=[
            value_signal_column,
            forward_return_column,
            date_column,
            "Symbol",
        ],
        date_column=date_column,
        group_column="Symbol",
    )

    factor = _cross_sectional_quantile_portfolios(
        df=df,
        signal_column=value_signal_column,
        return_column=forward_return_column,
        date_column=date_column,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
    )

    return factor.rename("value_factor")


def construct_factor_returns(
    df: pd.DataFrame,
    include_momentum: bool = True,
    include_size: bool = False,
    include_value: bool = False,
) -> pd.DataFrame:
    """
    Construct all requested factor-return series.

    Market factor is constructed as the equal-weighted
    research-universe return.

    Momentum, size and value are constructed as
    long-short factor-mimicking portfolios.
    """

    _validate_panel(
        df,
        required_columns=[
            "Date",
            "Symbol",
            "forward_return_1d",
        ],
    )

    factors = {}

    factors["market_factor"] = (
        df.groupby("Date")["forward_return_1d"]
        .mean()
        .rename("market_factor")
    )

    if include_momentum:
        momentum_df = calculate_momentum_signal(df)

        factors["momentum_factor"] = (
            construct_momentum_factor(momentum_df)
        )

    if include_size:
        factors["size_factor"] = (
            construct_size_factor(df)
        )

    if include_value:
        factors["value_factor"] = (
            construct_value_factor(df)
        )

    return pd.concat(
        factors.values(),
        axis=1,
    ).sort_index()