"""
Out-of-sample portfolio evaluation engine.

This module applies a frozen signal specification to an OOS
research panel and constructs portfolio returns without using
future OOS information.

Supported portfolio constructions:

1. Equal-weighted long-short.
2. Signal-weighted long-short.

The engine does NOT:

- optimize parameters,
- estimate parameters from OOS returns,
- perform transaction-cost analysis,
- perform factor adjustment,
- perform statistical inference,
- perform falsification tests.

Those belong to later research stages.
"""

from __future__ import annotations

import pandas as pd

from src.portfolio.construction import (
    assign_signal_quantiles,
    build_equal_weight_long_short_portfolio,
    calculate_exposure_statistics,
    calculate_portfolio_returns,
    calculate_turnover,
    signal_weighted_long_short_weights,
)

from src.validation.oos import (
    validate_date_column,
    validate_oos_separation,
)


# ---------------------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------------------

def validate_oos_engine_inputs(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> None:
    """
    Validate the panel supplied to the OOS engine.
    """

    required_columns = {
        date_column,
        symbol_column,
        signal_column,
        return_column,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    validate_date_column(
        df=df,
        date_column=date_column,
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


# ---------------------------------------------------------------------
# OOS SAMPLE PREPARATION
# ---------------------------------------------------------------------

def prepare_oos_sample(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Prepare the OOS panel used for portfolio construction.

    Missing signal or forward-return observations are removed.

    The resulting sample is sorted chronologically and by security.
    """

    validate_oos_engine_inputs(
        df=df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    result = df[
        [
            date_column,
            symbol_column,
            signal_column,
            return_column,
        ]
    ].copy()

    result = result.dropna(
        subset=[
            signal_column,
            return_column,
        ]
    )

    result = (
        result
        .sort_values(
            [date_column, symbol_column]
        )
        .reset_index(drop=True)
    )

    return result


# ---------------------------------------------------------------------
# DEVELOPMENT / OOS SEPARATION
# ---------------------------------------------------------------------

def validate_development_and_oos_samples(
    development_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    date_column: str = "Date",
) -> None:
    """
    Verify that development and OOS samples are strictly separated.

    This is a hard anti-leakage check performed before OOS
    portfolio construction.
    """

    validate_oos_separation(
        development_df=development_df,
        oos_df=oos_df,
        date_column=date_column,
    )


# ---------------------------------------------------------------------
# EQUAL-WEIGHTED OOS PORTFOLIO
# ---------------------------------------------------------------------

def run_equal_weighted_oos(
    oos_df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
) -> dict:
    """
    Construct the frozen equal-weighted dollar-neutral portfolio
    on the OOS sample.

    The highest signal quantile is long.

    The lowest signal quantile is short.

    Returns
    -------
    dict
        Weights, portfolio returns, turnover and exposure statistics.
    """

    data = prepare_oos_sample(
        df=oos_df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    (
        weights,
        portfolio_returns,
        exposure,
    ) = build_equal_weight_long_short_portfolio(
        df=data,
        signal_column=signal_column,
        return_column=return_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        date_column=date_column,
        group_column=symbol_column,
    )

    turnover = calculate_turnover(
        weights=weights,
        date_column=date_column,
        group_column=symbol_column,
    )

    return {
        "weights": weights,
        "portfolio_returns": portfolio_returns,
        "turnover": turnover,
        "exposure_statistics": exposure,
    }


# ---------------------------------------------------------------------
# SIGNAL-WEIGHTED OOS PORTFOLIO
# ---------------------------------------------------------------------

def run_signal_weighted_oos(
    oos_df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
) -> dict:
    """
    Construct the frozen signal-weighted dollar-neutral portfolio
    on the OOS sample.

    Securities are first assigned to cross-sectional signal
    quantiles. Within the extreme quantiles, absolute signal
    magnitude determines relative position size.
    """

    data = prepare_oos_sample(
        df=oos_df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    quantiled = assign_signal_quantiles(
        df=data,
        signal_column=signal_column,
        n_quantiles=n_quantiles,
        date_column=date_column,
    )

    weights = signal_weighted_long_short_weights(
        df=quantiled,
        signal_column=signal_column,
        quantile_column="signal_quantile",
        date_column=date_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
    )

    portfolio_returns = calculate_portfolio_returns(
        df=weights,
        return_column=return_column,
        date_column=date_column,
    )

    turnover = calculate_turnover(
        weights=weights,
        date_column=date_column,
        group_column=symbol_column,
    )

    exposure = calculate_exposure_statistics(
        weights=weights,
        date_column=date_column,
    )

    return {
        "weights": weights,
        "portfolio_returns": portfolio_returns,
        "turnover": turnover,
        "exposure_statistics": exposure,
    }


# ---------------------------------------------------------------------
# COMPLETE OOS EVALUATION
# ---------------------------------------------------------------------

def run_oos_evaluation(
    development_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    signal_column: str = "reversal_5d",
    return_column: str = "forward_return_1d",
    date_column: str = "Date",
    symbol_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
) -> dict:
    """
    Run the frozen OOS portfolio evaluation.

    Both portfolio constructions are applied independently
    to exactly the same OOS observations.

    The development sample is used only for chronological
    separation validation. No OOS performance information
    is used to alter the specification.

    Returns
    -------
    dict
        Equal-weighted and signal-weighted OOS results.
    """

    validate_development_and_oos_samples(
        development_df=development_df,
        oos_df=oos_df,
        date_column=date_column,
    )

    equal_weighted = run_equal_weighted_oos(
        oos_df=oos_df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
    )

    signal_weighted = run_signal_weighted_oos(
        oos_df=oos_df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
    )

    return {
        "equal_weighted": equal_weighted,
        "signal_weighted": signal_weighted,
        "oos_start": oos_df[date_column].min(),
        "oos_end": oos_df[date_column].max(),
        "observations": int(len(oos_df)),
    }