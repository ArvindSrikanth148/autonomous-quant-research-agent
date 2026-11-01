"""
Short-term reversal signal construction.

This module converts historical return features into
cross-sectional reversal signals.

For stock i at date t and lookback k:

    S_(i,t,k) = -R_(i,t-k:t)

A positive signal therefore corresponds to a negative
recent return, while a negative signal corresponds to
a positive recent return.

The module only constructs signals. It does not perform
cross-sectional ranking, IC calculation, portfolio
construction, or statistical inference.
"""

from __future__ import annotations

import pandas as pd


def validate_panel_structure(
    df: pd.DataFrame,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> None:
    """
    Validate the basic structure of the multi-stock
    research panel.

    Parameters
    ----------
    df:
        Research panel containing observations for
        multiple stocks.

    date_column:
        Name of the trading-date column.

    symbol_column:
        Name of the security identifier column.

    Raises
    ------
    ValueError
        If required columns are missing or contain
        invalid values.
    """

    required_columns = {
        date_column,
        symbol_column,
    }

    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required panel columns: {sorted(missing)}"
        )

    if df[date_column].isna().any():
        raise ValueError(
            f"{date_column} contains missing values."
        )

    if df[symbol_column].isna().any():
        raise ValueError(
            f"{symbol_column} contains missing values."
        )


def validate_return_column(
    df: pd.DataFrame,
    return_column: str,
) -> None:
    """
    Validate that the requested return feature exists
    and is numeric.

    Missing return observations are allowed because the
    beginning of each stock's return history can naturally
    contain NaN values.
    """

    if return_column not in df.columns:
        raise ValueError(
            f"Missing return column: {return_column}"
        )

    if not pd.api.types.is_numeric_dtype(
        df[return_column]
    ):
        raise TypeError(
            f"{return_column} must be numeric."
        )


def validate_lookback_periods(
    lookback_periods: tuple[int, ...],
) -> None:
    """
    Validate requested reversal lookback periods.
    """

    if not lookback_periods:
        raise ValueError(
            "lookback_periods must contain at least one period."
        )

    if any(
        not isinstance(period, int) or period <= 0
        for period in lookback_periods
    ):
        raise ValueError(
            "All lookback periods must be positive integers."
        )

    if len(set(lookback_periods)) != len(
        lookback_periods
    ):
        raise ValueError(
            "lookback_periods must not contain duplicates."
        )


def calculate_reversal_signal(
    df: pd.DataFrame,
    return_column: str,
    signal_column: str = "reversal_signal",
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Construct a reversal signal from an existing return
    feature.

    The signal is:

        S_(i,t,k) = -R_(i,t-k:t)

    where the return feature already represents the
    cumulative historical return over the requested
    lookback period.

    Parameters
    ----------
    df:
        Multi-stock research panel containing return
        features.

    return_column:
        Name of the historical return feature.

    signal_column:
        Name of the resulting reversal signal.

    date_column:
        Name of the trading-date column.

    symbol_column:
        Name of the security identifier column.

    Returns
    -------
    pd.DataFrame
        Copy of the input panel with the reversal signal
        added.

    Notes
    -----
    No additional lag is introduced here.

    If return_5d represents the return from t-5 through t,
    then reversal_5d at date t is simply:

        reversal_5d = -return_5d

    The forward return used to evaluate this signal must
    be constructed separately so that the signal does not
    use future information.
    """

    validate_panel_structure(
        df,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    validate_return_column(
        df,
        return_column,
    )

    result = (
        df.copy()
        .sort_values(
            [symbol_column, date_column]
        )
        .reset_index(drop=True)
    )

    result[signal_column] = -result[return_column]

    return result


def add_reversal_signals(
    df: pd.DataFrame,
    lookback_periods: tuple[int, ...] = (1, 2, 3, 5, 10),
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Construct reversal signals for multiple lookback
    periods.

    For each lookback k:

        S_(i,t,k) = -R_(i,t-k:t)

    The return features must already exist in the input
    DataFrame.

    Parameters
    ----------
    df:
        Multi-stock research panel containing return
        features such as return_1d, return_5d, etc.

    lookback_periods:
        Historical return horizons from which to construct
        reversal signals.

    date_column:
        Name of the trading-date column.

    symbol_column:
        Name of the security identifier column.

    Returns
    -------
    pd.DataFrame
        Research panel containing one reversal signal
        for each requested lookback period.
    """

    validate_panel_structure(
        df,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    validate_lookback_periods(
        lookback_periods
    )

    result = (
        df.copy()
        .sort_values(
            [symbol_column, date_column]
        )
        .reset_index(drop=True)
    )

    for period in lookback_periods:

        return_column = f"return_{period}d"
        signal_column = f"reversal_{period}d"

        validate_return_column(
            result,
            return_column,
        )

        result[signal_column] = (
            -result[return_column]
        )

    return result