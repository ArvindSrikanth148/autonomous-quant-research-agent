"""
Information Coefficient (IC) analysis for quantitative equity research.

This module evaluates whether a signal contains predictive information
about subsequent cross-sectional returns.

For each date t:

    IC_t = Corr_i(S_(i,t), R_(i,t+h))

where:

    S_(i,t) = signal for stock i at date t
    R_(i,t+h) = future return for stock i over forecast horizon h

The correlation is calculated across stocks for each date.

The resulting IC time series is then summarized and statistically tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_ic_inputs(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
) -> None:
    """
    Validate the columns required for IC calculation.

    Parameters
    ----------
    df:
        DataFrame containing signals and future returns.

    signal_column:
        Column containing the predictive signal.

    return_column:
        Column containing future returns.

    date_column:
        Column identifying the observation date.
    """

    required_columns = {
        date_column,
        signal_column,
        return_column,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_numeric_dtype(
        df[signal_column]
    ):
        raise TypeError(
            f"{signal_column} must be numeric."
        )

    if not pd.api.types.is_numeric_dtype(
        df[return_column]
    ):
        raise TypeError(
            f"{return_column} must be numeric."
        )

    if df[date_column].isna().any():
        raise ValueError(f"{date_column} cannot contain missing values.")
    if "Symbol" in df.columns:
        if df["Symbol"].isna().any():
            raise ValueError("Symbol cannot contain missing values.")
        keys = df[[date_column, "Symbol"]].copy()
        keys[date_column] = pd.to_datetime(keys[date_column], errors="raise")
        if keys.duplicated().any():
            raise ValueError("Input must contain at most one row per date and security.")


def calculate_future_returns(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    horizon: int = 1,
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Calculate future simple returns for each security.

    For forecast horizon h:

        R_(i,t+h) = P_(i,t+h) / P_i,t - 1

    The calculation is performed separately for each security.

    Parameters
    ----------
    df:
        Market-data DataFrame.

    price_column:
        Adjusted price column.

    horizon:
        Number of periods ahead to forecast.

    date_column:
        Observation date column.

    group_column:
        Security identifier column.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the future-return column.
    """

    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_)) or horizon <= 0:
        raise ValueError("horizon must be a positive integer.")

    if price_column not in df.columns:
        raise ValueError(
            f"Missing price column: {price_column}"
        )
    if group_column not in df.columns:
        raise ValueError(f"Missing security column: {group_column}")
    if date_column not in df.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if df[[date_column, group_column]].isna().any().any():
        raise ValueError("Date and security keys cannot be missing.")
    keys = df[[date_column, group_column]].copy()
    keys[date_column] = pd.to_datetime(keys[date_column], errors="raise")
    if keys.duplicated().any():
        raise ValueError("Input must contain at most one row per date and security.")
    prices = pd.to_numeric(df[price_column], errors="raise")
    observed_prices = prices.dropna().to_numpy(dtype=float)
    if not np.isfinite(observed_prices).all() or (observed_prices <= 0).any():
        raise ValueError("Observed prices must be finite and strictly positive.")

    result = df.copy()

    result[date_column] = pd.to_datetime(result[date_column], errors="raise")
    result[price_column] = prices

    result = result.sort_values(
        [group_column, date_column]
    ).reset_index(drop=True)

    result[
        f"future_return_{horizon}d"
    ] = (
        result.groupby(group_column)[price_column]
        .shift(-horizon)
        / result[price_column]
        - 1
    )

    return result


def calculate_cross_sectional_ic(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate Pearson IC separately for every date.

    For each date t:

        IC_t = Corr_i(S_(i,t), R_(i,t+h))

    The correlation is therefore calculated across securities
    within each cross-section.

    Parameters
    ----------
    df:
        DataFrame containing signals and future returns.

    signal_column:
        Signal column.

    return_column:
        Future-return column.

    date_column:
        Date column.

    min_observations:
        Minimum number of valid stock observations required
        to calculate a cross-sectional correlation.

    Returns
    -------
    pd.DataFrame
        One row per date containing the cross-sectional IC.
    """

    validate_ic_inputs(
        df,
        signal_column,
        return_column,
        date_column,
    )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    data = df[
        [
            date_column,
            signal_column,
            return_column,
        ]
    ].copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise")

    data = data.dropna(
        subset=[
            signal_column,
            return_column,
        ]
    )

    def calculate_date_ic(
        group: pd.DataFrame,
    ) -> float:

        if len(group) < min_observations:
            return np.nan

        signal = group[signal_column]
        future_return = group[return_column]

        if signal.nunique() < 2:
            return np.nan

        if future_return.nunique() < 2:
            return np.nan

        return signal.corr(
            future_return,
            method="pearson",
        )

    ic = (
        data.groupby(date_column)
        .apply(
            calculate_date_ic,
            include_groups=False,
        )
        .rename("IC")
        .reset_index()
    )

    return ic


def calculate_rank_ic(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate Rank IC separately for every date.

    Rank IC is the Spearman correlation between the
    cross-sectional ranks of the signal and future returns.

        RankIC_t =
        Corr_i(rank(S_(i,t)), rank(R_(i,t+h)))

    Parameters
    ----------
    df:
        DataFrame containing signals and future returns.

    signal_column:
        Signal column.

    return_column:
        Future-return column.

    date_column:
        Date column.

    min_observations:
        Minimum number of valid stock observations.

    Returns
    -------
    pd.DataFrame
        One row per date containing Rank IC.
    """

    validate_ic_inputs(
        df,
        signal_column,
        return_column,
        date_column,
    )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    data = df[
        [
            date_column,
            signal_column,
            return_column,
        ]
    ].copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise")

    data = data.dropna(
        subset=[
            signal_column,
            return_column,
        ]
    )

    def calculate_date_rank_ic(
        group: pd.DataFrame,
    ) -> float:

        if len(group) < min_observations:
            return np.nan

        signal = group[signal_column]
        future_return = group[return_column]

        if signal.nunique() < 2:
            return np.nan

        if future_return.nunique() < 2:
            return np.nan

        return signal.corr(
            future_return,
            method="spearman",
        )

    rank_ic = (
        data.groupby(date_column)
        .apply(
            calculate_date_rank_ic,
            include_groups=False,
        )
        .rename("RankIC")
        .reset_index()
    )

    return rank_ic


def summarize_ic(
    ic_series: pd.Series,
) -> dict[str, float]:
    """
    Summarize an IC time series.

    Returns
    -------
    dict
        Mean IC, standard deviation, observation count,
        standard error, and t-statistic.

    The t-statistic tests whether the mean IC differs
    from zero under the conventional independent-observation
    approximation.
    """

    values = pd.Series(ic_series).dropna()

    if values.empty:
        raise ValueError(
            "IC series contains no valid observations."
        )

    n = len(values)

    mean_ic = values.mean()

    if n < 2:
        raise ValueError(
            "At least two IC observations are required."
        )

    std_ic = values.std(
        ddof=1
    )

    standard_error = (
        std_ic / np.sqrt(n)
    )

    t_statistic = (
        mean_ic / standard_error
        if standard_error > 0 and values.nunique() > 1
        else np.nan
    )

    return {
        "mean_ic": float(mean_ic),
        "std_ic": float(std_ic),
        "n_observations": float(n),
        "standard_error": float(
            standard_error
        ),
        "t_statistic": float(
            t_statistic
        ),
    }


def calculate_ic_statistics(
    ic_df: pd.DataFrame,
    ic_column: str = "IC",
) -> dict[str, float]:
    """
    Calculate summary statistics for a cross-sectional
    IC time series.

    Parameters
    ----------
    ic_df:
        DataFrame containing one IC observation per date.

    ic_column:
        IC column name.

    Returns
    -------
    dict
        Summary statistics for the IC series.
    """

    if ic_column not in ic_df.columns:
        raise ValueError(
            f"Missing IC column: {ic_column}"
        )

    return summarize_ic(
        ic_df[ic_column]
    )
