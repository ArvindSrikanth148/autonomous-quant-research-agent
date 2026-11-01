"""
Volume features for the point-in-time Nifty 100 research panel.

Features are calculated independently for each Symbol.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_volume_inputs(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    date_column: str = "Date",
    group_column: str = "Symbol",
) -> None:
    """Validate volume and panel identifiers."""
    required = {volume_column, date_column, group_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not pd.api.types.is_numeric_dtype(df[volume_column]):
        raise TypeError(f"{volume_column} must be numeric.")

    if (df[volume_column] < 0).any():
        raise ValueError("Volume cannot be negative.")


def calculate_average_volume(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    average_volume_column: str = "average_volume",
    exclude_current: bool = False,
) -> pd.DataFrame:
    """Calculate rolling average volume separately for each Symbol."""
    validate_volume_inputs(df, volume_column, date_column, group_column)

    if window <= 0:
        raise ValueError("window must be positive.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = result.sort_values([group_column, date_column]).reset_index(drop=True)

    grouped = result.groupby(group_column, sort=False)[volume_column]

    if exclude_current:
        result[average_volume_column] = grouped.transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean()
        )
    else:
        result[average_volume_column] = grouped.transform(
            lambda x: x.rolling(window, min_periods=window).mean()
        )

    return result


def calculate_volume_ratio(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    average_volume_column: str = "average_volume",
    ratio_column: str = "volume_ratio",
) -> pd.DataFrame:
    """Calculate current volume divided by the supplied rolling average."""
    required = {volume_column, average_volume_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result[ratio_column] = np.where(
        result[average_volume_column] > 0,
        result[volume_column] / result[average_volume_column],
        np.nan,
    )
    return result


def calculate_log_volume(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    log_volume_column: str = "log_volume",
) -> pd.DataFrame:
    """Calculate log(1 + volume)."""
    if volume_column not in df.columns:
        raise ValueError(f"Missing volume column: {volume_column}")

    result = df.copy()
    result[log_volume_column] = np.log1p(result[volume_column])
    return result


def calculate_volume_zscore(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    zscore_column: str = "volume_zscore",
) -> pd.DataFrame:
    """Calculate volume z-score using the previous window observations."""
    validate_volume_inputs(df, volume_column, date_column, group_column)

    if window <= 0:
        raise ValueError("window must be positive.")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result = result.sort_values([group_column, date_column]).reset_index(drop=True)

    grouped = result.groupby(group_column, sort=False)[volume_column]

    rolling_mean = grouped.transform(
        lambda x: x.shift(1).rolling(window, min_periods=window).mean()
    )
    rolling_std = grouped.transform(
        lambda x: x.shift(1).rolling(window, min_periods=window).std(ddof=1)
    )

    result[zscore_column] = np.where(
        rolling_std > 0,
        (result[volume_column] - rolling_mean) / rolling_std,
        np.nan,
    )
    return result


def classify_volume_regime(
    df: pd.DataFrame,
    volume_ratio_column: str = "volume_ratio",
    threshold: float = 1.5,
    regime_column: str = "high_volume_regime",
) -> pd.DataFrame:
    """Classify observations as high-volume (1) or normal-volume (0)."""
    if volume_ratio_column not in df.columns:
        raise ValueError(f"Missing volume-ratio column: {volume_ratio_column}")
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    result = df.copy()
    result[regime_column] = (
        result[volume_ratio_column] >= threshold
    ).astype("Int64")
    return result


def add_volume_features(
    df: pd.DataFrame,
    volume_column: str = "Volume",
    window: int = 20,
    date_column: str = "Date",
    group_column: str = "Symbol",
    volume_threshold: float = 1.5,
    exclude_current_from_average: bool = False,
) -> pd.DataFrame:
    """Add the complete set of volume-related features."""
    result = calculate_average_volume(
        df,
        volume_column=volume_column,
        window=window,
        date_column=date_column,
        group_column=group_column,
        exclude_current=exclude_current_from_average,
    )
    result = calculate_volume_ratio(result)
    result = calculate_log_volume(result)
    result = calculate_volume_zscore(
        result,
        volume_column=volume_column,
        window=window,
        date_column=date_column,
        group_column=group_column,
    )
    result = classify_volume_regime(
        result,
        threshold=volume_threshold,
    )
    return result
