"""
Portfolio construction for systematic equity alpha research.

This module converts a cross-sectional signal into portfolio weights
and realized portfolio returns.

Research transition:

    Signal S_(i,t)
        -> cross-sectional ranking
        -> quantile assignment
        -> portfolio weights
        -> portfolio return

The module intentionally does NOT model transaction costs.
Turnover is calculated so that the later transaction-cost module can
apply realistic execution assumptions.

Primary portfolio constructions:

1. Equal-weighted long-short portfolio.
2. Equal-weighted long-only portfolio.
3. Signal-weighted long-short portfolio.

For the long-short portfolio:

    sum_i w_(i,t) = 0

and:

    sum_i |w_(i,t)| = gross_exposure

By default:

    gross_exposure = 1

which gives approximately:

    +50% long exposure
    -50% short exposure
"""


from __future__ import annotations

import numpy as np
import pandas as pd


def validate_portfolio_inputs(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> None:
    """Validate the columns and data types required for portfolio construction."""

    required = {
        signal_column,
        return_column,
        date_column,
        group_column,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_numeric_dtype(df[signal_column]):
        raise TypeError(
            f"{signal_column} must be numeric."
        )

    if not pd.api.types.is_numeric_dtype(df[return_column]):
        raise TypeError(
            f"{return_column} must be numeric."
        )


def assign_signal_ranks(
    df: pd.DataFrame,
    signal_column: str,
    date_column: str = "Date",
    rank_column: str = "signal_rank",
) -> pd.DataFrame:
    """
    Rank securities cross-sectionally within each date.

    The smallest signal receives rank 0 and the largest receives
    rank 1 after percentile normalization.

    Higher reversal signals therefore correspond to higher ranks.
    """

    if signal_column not in df.columns:
        raise ValueError(
            f"Missing signal column: {signal_column}"
        )

    if date_column not in df.columns:
        raise ValueError(
            f"Missing date column: {date_column}"
        )

    result = df.copy()
    result[date_column] = pd.to_datetime(
        result[date_column]
    )

    result[rank_column] = (
        result.groupby(date_column)[signal_column]
        .rank(method="average", pct=True)
    )

    return result


def assign_signal_quantiles(
    df: pd.DataFrame,
    signal_column: str,
    n_quantiles: int = 10,
    date_column: str = "Date",
    quantile_column: str = "signal_quantile",
) -> pd.DataFrame:
    """
    Assign securities to cross-sectional signal quantiles.

    Quantile 1 contains relatively low-signal securities.
    Quantile n_quantiles contains relatively high-signal securities.

    Quantiles are assigned independently on each date.
    """

    if signal_column not in df.columns:
        raise ValueError(
            f"Missing signal column: {signal_column}"
        )

    if date_column not in df.columns:
        raise ValueError(
            f"Missing date column: {date_column}"
        )

    if n_quantiles < 2:
        raise ValueError(
            "n_quantiles must be at least 2."
        )

    result = df.copy()
    result[date_column] = pd.to_datetime(
        result[date_column]
    )

    def assign_group(values: pd.Series) -> pd.Series:
        # Use deterministic rank buckets rather than qcut. With qcut,
        # duplicate bin edges can silently reduce the number of quantiles;
        # then the highest bucket may be below n_quantiles and the long
        # leg can disappear while the short leg remains invested.
        ranks = values.rank(method="first", ascending=True)
        n = int(ranks.notna().sum())
        if n == 0:
            return pd.Series(index=values.index, dtype="float64")
        buckets = ((ranks - 1) * n_quantiles / n).apply(__import__("math").floor) + 1
        return buckets.where(ranks.notna()).astype("Int64")

    result[quantile_column] = (
        result.groupby(date_column)[signal_column]
        .transform(assign_group)
    )

    return result


def equal_weight_long_short_weights(
    df: pd.DataFrame,
    quantile_column: str = "signal_quantile",
    date_column: str = "Date",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    weight_column: str = "weight",
) -> pd.DataFrame:
    """
    Construct an equal-weighted long-short portfolio.

    The highest signal quantile is long.
    The lowest signal quantile is short.

    The portfolio is dollar neutral:

        sum_i w_i = 0

    and has the requested gross exposure:

        sum_i |w_i| = gross_exposure

    With gross_exposure=1:

        total long exposure  = +0.5
        total short exposure = -0.5
    """

    if quantile_column not in df.columns:
        raise ValueError(
            f"Missing quantile column: {quantile_column}"
        )

    if date_column not in df.columns:
        raise ValueError(
            f"Missing date column: {date_column}"
        )

    if n_quantiles < 2:
        raise ValueError(
            "n_quantiles must be at least 2."
        )

    if gross_exposure <= 0:
        raise ValueError(
            "gross_exposure must be positive."
        )

    result = df.copy()
    result[weight_column] = 0.0

    for date, group in result.groupby(date_column):

        long_mask = (
            group[quantile_column] == n_quantiles
        )

        short_mask = (
            group[quantile_column] == 1
        )

        n_long = int(long_mask.sum())
        n_short = int(short_mask.sum())

        if n_long == 0 or n_short == 0:
            continue

        long_total = gross_exposure / 2.0
        short_total = -gross_exposure / 2.0

        long_weight = long_total / n_long
        short_weight = short_total / n_short

        result.loc[
            group.index[long_mask],
            weight_column,
        ] = long_weight

        result.loc[
            group.index[short_mask],
            weight_column,
        ] = short_weight

    return result


def equal_weight_long_only_weights(
    df: pd.DataFrame,
    quantile_column: str = "signal_quantile",
    date_column: str = "Date",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    weight_column: str = "weight",
) -> pd.DataFrame:
    """
    Construct an equal-weighted long-only portfolio from the
    highest signal quantile.

    The weights sum to gross_exposure on each date.
    """

    if quantile_column not in df.columns:
        raise ValueError(
            f"Missing quantile column: {quantile_column}"
        )

    if n_quantiles < 2:
        raise ValueError(
            "n_quantiles must be at least 2."
        )

    if gross_exposure <= 0:
        raise ValueError(
            "gross_exposure must be positive."
        )

    result = df.copy()
    result[weight_column] = 0.0

    for date, group in result.groupby(date_column):

        long_mask = (
            group[quantile_column] == n_quantiles
        )

        n_long = int(long_mask.sum())

        if n_long == 0:
            continue

        weight = gross_exposure / n_long

        result.loc[
            group.index[long_mask],
            weight_column,
        ] = weight

    return result




def signal_weighted_long_short_weights(
    df: pd.DataFrame,
    signal_column: str = "signal",
    quantile_column: str = "signal_quantile",
    date_column: str = "Date",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    weight_column: str = "weight",
) -> pd.DataFrame:
    """
    Construct a signal-magnitude-weighted, dollar-neutral
    long-short portfolio.

    Q1 is short; Qn is long. Each side receives half the
    requested gross exposure. Other quantiles receive zero.
    """

    required = {signal_column, quantile_column, date_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2.")
    if gross_exposure <= 0:
        raise ValueError("gross_exposure must be positive.")

    # Work on a unique positional index so pandas index alignment
    # cannot silently misassign weights.
    original_index = df.index.copy()
    result = df.copy().reset_index(drop=True)
    result[weight_column] = 0.0

    target_side_exposure = gross_exposure / 2.0

    for _, group in result.groupby(date_column, sort=False):
        long_idx = group.index[
            group[quantile_column].eq(n_quantiles)
        ]
        short_idx = group.index[
            group[quantile_column].eq(1)
        ]

        if len(long_idx) == 0 or len(short_idx) == 0:
            raise ValueError(
                "Cannot construct a dollar-neutral portfolio: "
                f"missing long or short quantile on "
                f"{group[date_column].iloc[0]!r}."
            )

        for idx, sign in (
            (long_idx, 1.0),
            (short_idx, -1.0),
        ):
            magnitudes = result.loc[idx, signal_column].abs()
            magnitude_sum = magnitudes.sum()

            if not magnitudes.notna().all():
                raise ValueError("Signal magnitudes contain missing values.")
            if not magnitude_sum > 0:
                # Equal-weight fallback when all side signals are zero.
                side_weights = pd.Series(
                    target_side_exposure / len(idx),
                    index=idx,
                )
            else:
                side_weights = (
                    target_side_exposure * magnitudes / magnitude_sum
                )

            result.loc[idx, weight_column] = (
                sign * side_weights.to_numpy()
            )

    result.index = original_index
    return result



def calculate_portfolio_returns(
    df: pd.DataFrame,
    weight_column: str = "weight",
    return_column: str = "forward_return_1d",
    date_column: str = "Date",
) -> pd.DataFrame:
    """
    Calculate the realized portfolio return for each date.

        R_p,t = sum_i w_i,t R_i,t+1

    Weights are assumed to be determined before the return in
    return_column is realized.
    """

    required = {
        weight_column,
        return_column,
        date_column,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = df[
        [date_column, weight_column, return_column]
    ].copy()

    if "Symbol" in df.columns and df.duplicated([date_column, "Symbol"]).any():
        raise ValueError(
            "Portfolio positions must contain at most one row per date and security."
        )

    data = data.dropna(
        subset=[weight_column, return_column]
    )

    data["weighted_return"] = (
        data[weight_column]
        * data[return_column]
    )

    portfolio_returns = (
        data.groupby(date_column)["weighted_return"]
        .sum()
        .rename("portfolio_return")
        .reset_index()
    )

    return portfolio_returns




def calculate_turnover(
    weights: pd.DataFrame,
    weight_column: str = "weight",
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Calculate daily one-way portfolio turnover.

    Turnover_t = 0.5 * sum_i |w_i,t - w_i,t-1|

    Missing securities are treated as zero-weight positions.
    The first date has NaN turnover because no prior portfolio
    is available for comparison.
    """
    required = {date_column, group_column, weight_column}
    missing = required - set(weights.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = weights[
        [date_column, group_column, weight_column]
    ].copy()

    data[date_column] = pd.to_datetime(data[date_column])

    if data.duplicated([date_column, group_column]).any():
        raise ValueError(
            "Weights must contain at most one row per date and security."
        )

    pivot = data.pivot(
        index=date_column,
        columns=group_column,
        values=weight_column,
    ).fillna(0.0).sort_index()

    turnover = pivot.diff().abs().sum(axis=1) * 0.5

    if not turnover.empty:
        turnover.iloc[0] = float("nan")

    return pd.DataFrame({
        date_column: turnover.index,
        "turnover": turnover.to_numpy(),
    }).reset_index(drop=True)



def calculate_exposure_statistics(
    weights: pd.DataFrame,
    weight_column: str = "weight",
    date_column: str = "Date",
) -> pd.DataFrame:
    """
    Calculate daily portfolio exposure diagnostics.

    Outputs:

        net_exposure   = sum_i w_i
        gross_exposure = sum_i |w_i|
        long_exposure  = sum_i max(w_i, 0)
        short_exposure = -sum_i min(w_i, 0)
    """

    required = {
        weight_column,
        date_column,
    }

    missing = required - set(weights.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = weights[
        [date_column, weight_column]
    ].copy()

    data["long_component"] = (
        data[weight_column].clip(lower=0.0)
    )

    data["short_component"] = (
        data[weight_column].clip(upper=0.0)
    )

    exposure = (
        data.groupby(date_column)
        .agg(
            net_exposure=(
                weight_column,
                "sum",
            ),
            gross_exposure=(
                weight_column,
                lambda x: np.abs(x).sum(),
            ),
            long_exposure=(
                "long_component",
                "sum",
            ),
            short_exposure=(
                "short_component",
                lambda x: -x.sum(),
            ),
        )
        .reset_index()
    )

    return exposure


def build_equal_weight_long_short_portfolio(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str = "forward_return_1d",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end construction of an equal-weighted long-short portfolio.

    Returns
    -------
    tuple
        1. Security-level data with ranks, quantiles and weights.
        2. Daily portfolio returns.
        3. Daily exposure statistics.
    """

    validate_portfolio_inputs(
        df=df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        group_column=group_column,
    )

    ranked = assign_signal_ranks(
        df=df,
        signal_column=signal_column,
        date_column=date_column,
    )

    quantiled = assign_signal_quantiles(
        df=ranked,
        signal_column=signal_column,
        n_quantiles=n_quantiles,
        date_column=date_column,
    )

    weighted = equal_weight_long_short_weights(
        df=quantiled,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        date_column=date_column,
    )

    portfolio_returns = calculate_portfolio_returns(
        df=weighted,
        return_column=return_column,
        date_column=date_column,
    )

    exposure = calculate_exposure_statistics(
        weights=weighted,
        date_column=date_column,
    )

    return weighted, portfolio_returns, exposure
