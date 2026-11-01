"""
Market-data cleaning utilities for the point-in-time research panel.

The research dataset is a multi-security panel, so observations are
identified by (Date, Symbol), not by Date alone.

This module performs structural and basic numerical validation only.
It does not calculate financial features or trading signals.
"""

from __future__ import annotations

import pandas as pd


PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

REQUIRED_COLUMNS = [
    "Date",
    "Symbol",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

OPTIONAL_NUMERIC_COLUMNS = ["Turnover"]


def validate_schema(df: pd.DataFrame) -> None:
    """Validate the canonical NSE equity-panel schema."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def normalize_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates and security identifiers without changing observations."""
    result = df.copy()

    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    result["Symbol"] = (
        result["Symbol"].astype("string").str.strip().str.upper()
    )

    if "Series" in result.columns:
        result["Series"] = (
            result["Series"].astype("string").str.strip().str.upper()
        )

    return result


def remove_duplicate_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate (Date, Symbol) observations.

    The first observation is retained only after duplicates are reported
    by the caller if desired. For research data, silent deduplication is
    generally undesirable, so this function raises by default.
    """
    duplicated = df.duplicated(["Date", "Symbol"], keep=False)

    if duplicated.any():
        sample = (
            df.loc[duplicated, ["Date", "Symbol"]]
            .sort_values(["Date", "Symbol"])
            .head(20)
        )
        raise ValueError(
            "Duplicate (Date, Symbol) observations detected. "
            "Resolve the source duplication rather than silently "
            f"dropping rows. Sample:\n{sample.to_string(index=False)}"
        )

    return (
        df.sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )


def remove_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove observations with invalid market values.

    Prices must be strictly positive and volume non-negative.
    Turnover, when present, must also be non-negative.
    """
    price_mask = (df[PRICE_COLUMNS] > 0).all(axis=1)
    volume_mask = df["Volume"] >= 0

    mask = price_mask & volume_mask

    if "Turnover" in df.columns:
        mask &= df["Turnover"] >= 0

    return df.loc[mask].copy()


def remove_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Remove observations missing required market fields."""
    return df.dropna(subset=REQUIRED_COLUMNS).copy()


def clean_market_data(
    df: pd.DataFrame,
    *,
    require_series_eq: bool = False,
) -> pd.DataFrame:
    """
    Apply the complete panel-cleaning pipeline.

    Steps:
    1. validate schema,
    2. normalize identifiers,
    3. remove missing required observations,
    4. remove invalid numerical observations,
    5. reject duplicate (Date, Symbol) observations,
    6. sort chronologically.

    Parameters
    ----------
    require_series_eq:
        If True, retain only NSE Series == "EQ".
        The downloaded/normalized dataset is already filtered to EQ,
        but this option makes the invariant explicit.
    """
    validate_schema(df)

    cleaned = normalize_identifiers(df)

    if require_series_eq and "Series" in cleaned.columns:
        cleaned = cleaned.loc[cleaned["Series"].eq("EQ")].copy()

    cleaned = remove_missing_values(cleaned)
    cleaned = remove_invalid_values(cleaned)
    cleaned = remove_duplicate_observations(cleaned)

    return cleaned
