"""
Signal decay analysis for quantitative equity research.

The signal lookback and forecast horizon are treated as separate
dimensions.

Signal:
    S_(i,t,k) = -R_(i,t-k:t)

Forward return:
    R_(i,t,h) = P_(i,t+h) / P_(i,t) - 1

Horizon-specific cross-sectional IC:
    IC_t(k,h) = Corr_i(S_(i,t,k), R_(i,t,h))

This module constructs forward returns and daily cross-sectional
Pearson/Spearman IC observations. Statistical inference is handled
by signal_decay.decay_inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_decay_inputs(
    df: pd.DataFrame,
    price_column: str,
    signal_column: str,
    date_column: str,
    group_column: str,
) -> None:
    """Validate the multi-security panel required for decay analysis."""

    required = {
        price_column,
        signal_column,
        date_column,
        group_column,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    if not pd.api.types.is_numeric_dtype(df[price_column]):
        raise TypeError(f"{price_column} must be numeric.")

    if not pd.api.types.is_numeric_dtype(df[signal_column]):
        raise TypeError(f"{signal_column} must be numeric.")

    if df[date_column].isna().any():
        raise ValueError(f"{date_column} contains missing values.")

    if df[group_column].isna().any():
        raise ValueError(f"{group_column} contains missing values.")

    keys = df[[date_column, group_column]].copy()
    if keys.duplicated().any():
        raise ValueError(
            f"Duplicate ({date_column}, {group_column}) observations found."
        )


def validate_horizons(
    horizons: tuple[int, ...],
) -> None:
    """Validate positive, unique forecast horizons."""

    if not horizons:
        raise ValueError("horizons cannot be empty.")

    if any(
        not isinstance(horizon, (int, np.integer))
        or isinstance(horizon, bool)
        or horizon <= 0
        for horizon in horizons
    ):
        raise ValueError(
            "All horizons must be positive integers."
        )

    if len(set(horizons)) != len(horizons):
        raise ValueError(
            "horizons must not contain duplicates."
        )


def calculate_forward_returns(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Calculate close-to-close forward cumulative returns.

    For each security i, date t, and horizon h:

        R_(i,t,h) = P_(i,t+h) / P_(i,t) - 1

    Horizon h is measured in trading observations for that security.
    No forward information is used in the signal itself; these columns
    are outcomes used only for subsequent evaluation.
    """

    validate_horizons(horizons)

    validate_decay_inputs(
        df,
        price_column=price_column,
        signal_column=(
            # Validation of signal is not needed for this function;
            # use a temporary numeric column only if the caller has one.
            price_column
        ),
        date_column=date_column,
        group_column=group_column,
    )

    result = (
        df.copy()
        .assign(**{
            date_column: pd.to_datetime(df[date_column])
        })
        .sort_values([group_column, date_column])
        .reset_index(drop=True)
    )

    grouped_prices = result.groupby(
        group_column,
        sort=False
    )[price_column]

    for horizon in horizons:
        future_price = grouped_prices.shift(-horizon)

        result[f"forward_return_{horizon}d"] = (
            future_price / result[price_column] - 1.0
        )

    return result


def _validate_ic_inputs(
    df: pd.DataFrame,
    signal_column: str,
    forward_return_column: str,
    date_column: str,
    group_column: str = "Symbol",
) -> None:
    """Validate columns and panel uniqueness for IC calculation."""

    required = {
        signal_column,
        forward_return_column,
        date_column,
        group_column,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_numeric_dtype(df[signal_column]):
        raise TypeError(f"{signal_column} must be numeric.")

    if not pd.api.types.is_numeric_dtype(
        df[forward_return_column]
    ):
        raise TypeError(
            f"{forward_return_column} must be numeric."
        )

    if df[[date_column, group_column]].duplicated().any():
        raise ValueError(
            f"Duplicate ({date_column}, {group_column}) observations found."
        )


def _calculate_cross_sectional_correlation(
    df: pd.DataFrame,
    signal_column: str,
    forward_return_column: str,
    date_column: str,
    method: str,
    min_observations: int,
) -> pd.DataFrame:
    """Calculate one cross-sectional correlation per date."""

    _validate_ic_inputs(
        df,
        signal_column,
        forward_return_column,
        date_column,
    )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    data = df[
        [date_column, signal_column, forward_return_column]
    ].dropna()

    def date_correlation(group: pd.DataFrame) -> float:
        if len(group) < min_observations:
            return np.nan

        signal = group[signal_column]
        forward_return = group[forward_return_column]

        if signal.nunique() < 2:
            return np.nan

        if forward_return.nunique() < 2:
            return np.nan

        return float(
            signal.corr(
                forward_return,
                method=method,
            )
        )

    result = (
        data.groupby(date_column, sort=True)
        .apply(
            date_correlation,
            include_groups=False,
        )
        .rename("IC" if method == "pearson" else "RankIC")
        .reset_index()
    )

    return result


def calculate_horizon_ic(
    df: pd.DataFrame,
    signal_column: str,
    forward_return_column: str,
    date_column: str = "Date",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate daily cross-sectional Pearson IC.

        IC_t = Corr_i(S_(i,t), R_(i,t,h))
    """

    return _calculate_cross_sectional_correlation(
        df=df,
        signal_column=signal_column,
        forward_return_column=forward_return_column,
        date_column=date_column,
        method="pearson",
        min_observations=min_observations,
    )


def calculate_horizon_rank_ic(
    df: pd.DataFrame,
    signal_column: str,
    forward_return_column: str,
    date_column: str = "Date",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate daily cross-sectional Spearman Rank IC.

        RankIC_t =
        Corr_i(rank(S_(i,t)), rank(R_(i,t,h)))
    """

    return _calculate_cross_sectional_correlation(
        df=df,
        signal_column=signal_column,
        forward_return_column=forward_return_column,
        date_column=date_column,
        method="spearman",
        min_observations=min_observations,
    ).rename(columns={"RankIC": "RankIC"})


def calculate_ic_decay(
    df: pd.DataFrame,
    signal_column: str,
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    price_column: str = "Close_adjusted",
    date_column: str = "Date",
    group_column: str = "Symbol",
    min_observations: int = 3,
) -> pd.DataFrame:
    """
    Calculate mean Pearson IC and mean Rank IC for each horizon.

    The signal is fixed; only the forward-return horizon changes.
    """

    validate_horizons(horizons)

    validate_decay_inputs(
        df,
        price_column=price_column,
        signal_column=signal_column,
        date_column=date_column,
        group_column=group_column,
    )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    data = calculate_forward_returns(
        df=df,
        price_column=price_column,
        horizons=horizons,
        date_column=date_column,
        group_column=group_column,
    )

    results = []

    for horizon in horizons:
        forward_column = f"forward_return_{horizon}d"

        ic_df = calculate_horizon_ic(
            data,
            signal_column=signal_column,
            forward_return_column=forward_column,
            date_column=date_column,
            min_observations=min_observations,
        )

        rank_ic_df = calculate_horizon_rank_ic(
            data,
            signal_column=signal_column,
            forward_return_column=forward_column,
            date_column=date_column,
            min_observations=min_observations,
        )

        ic_values = ic_df["IC"].dropna()
        rank_values = rank_ic_df["RankIC"].dropna()

        results.append(
            {
                "horizon": int(horizon),
                "mean_ic": (
                    float(ic_values.mean())
                    if not ic_values.empty
                    else np.nan
                ),
                "std_ic": (
                    float(ic_values.std(ddof=1))
                    if len(ic_values) > 1
                    else np.nan
                ),
                "mean_rank_ic": (
                    float(rank_values.mean())
                    if not rank_values.empty
                    else np.nan
                ),
                "std_rank_ic": (
                    float(rank_values.std(ddof=1))
                    if len(rank_values) > 1
                    else np.nan
                ),
                "ic_observations": int(len(ic_values)),
                "rank_ic_observations": int(len(rank_values)),
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("horizon")
        .reset_index(drop=True)
    )


def calculate_cumulative_forward_returns(
    df: pd.DataFrame,
    price_column: str = "Close_adjusted",
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10),
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Explicit alias for cumulative close-to-close forward returns.
    """

    return calculate_forward_returns(
        df=df,
        price_column=price_column,
        horizons=horizons,
        date_column=date_column,
        group_column=group_column,
    )
