"""
Out-of-sample validation utilities.

These functions enforce chronological separation between:

    development sample
        ->
    out-of-sample sample

The module does not calculate signals, portfolio returns,
transaction costs, or statistical performance measures.

Its purpose is to provide explicit controls against
accidental temporal leakage during OOS evaluation.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def validate_date_column(
    df: pd.DataFrame,
    date_column: str = "Date",
) -> None:
    """
    Validate that the requested date column exists and is datetime-like.

    Parameters
    ----------
    df:
        Input dataframe.

    date_column:
        Name of the date column.

    Raises
    ------
    ValueError
        If the date column does not exist.

    TypeError
        If the column is not datetime-like.
    """

    if date_column not in df.columns:
        raise ValueError(
            f"Missing date column: {date_column}"
        )

    if not pd.api.types.is_datetime64_any_dtype(
        df[date_column]
    ):
        raise TypeError(
            f"{date_column} must be datetime-like."
        )


def validate_split_date(
    split_date: str | pd.Timestamp,
) -> pd.Timestamp:
    """
    Validate and normalize the development/OOS split date.

    The split date represents the first date belonging to
    the OOS sample.

    Therefore:

        development: date < split_date
        OOS:         date >= split_date

    Parameters
    ----------
    split_date:
        First OOS date.

    Returns
    -------
    pd.Timestamp
        Normalized split date.
    """

    try:
        result = pd.Timestamp(split_date)
    except Exception as exc:
        raise TypeError(
            "split_date must be convertible to a pandas Timestamp."
        ) from exc

    if pd.isna(result):
        raise ValueError(
            "split_date cannot be NaT."
        )

    return result


# ---------------------------------------------------------------------
# CHRONOLOGICAL SPLIT
# ---------------------------------------------------------------------

def chronological_oos_split(
    df: pd.DataFrame,
    split_date: str | pd.Timestamp,
    date_column: str = "Date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a panel chronologically into development and OOS samples.

    The split is strictly time-based:

        development = dates < split_date
        OOS         = dates >= split_date

    No random sampling is performed.

    Parameters
    ----------
    df:
        Input research panel.

    split_date:
        First date of the OOS period.

    date_column:
        Date column.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        development_df, oos_df
    """

    validate_date_column(
        df=df,
        date_column=date_column,
    )

    split = validate_split_date(
        split_date=split_date,
    )

    development = (
        df.loc[
            df[date_column] < split
        ]
        .copy()
    )

    oos = (
        df.loc[
            df[date_column] >= split
        ]
        .copy()
    )

    return development, oos


# ---------------------------------------------------------------------
# SEPARATION CHECKS
# ---------------------------------------------------------------------

def validate_oos_separation(
    development_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    date_column: str = "Date",
) -> None:
    """
    Verify that development and OOS samples are chronologically
    separated.

    The latest development observation must occur strictly before
    the earliest OOS observation.

    Raises
    ------
    ValueError
        If either sample is empty or if the two samples overlap.
    """

    validate_date_column(
        df=development_df,
        date_column=date_column,
    )

    validate_date_column(
        df=oos_df,
        date_column=date_column,
    )

    if development_df.empty:
        raise ValueError(
            "Development sample is empty."
        )

    if oos_df.empty:
        raise ValueError(
            "OOS sample is empty."
        )

    development_end = development_df[
        date_column
    ].max()

    oos_start = oos_df[
        date_column
    ].min()

    if development_end >= oos_start:
        raise ValueError(
            "Development and OOS samples overlap: "
            f"development ends at {development_end}, "
            f"OOS begins at {oos_start}."
        )