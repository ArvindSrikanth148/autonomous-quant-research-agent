"""
Nifty 50 research-panel construction.

The Nifty 50 panel is derived from the project's existing canonical,
corporate-action-adjusted Nifty 100 research panel.

No price or volume data are downloaded here.

Historical Nifty 50 membership is reconstructed from the same historical
membership source used by the project's Nifty 100 universe methodology.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.universe import (
    HISTORY_URL,
    find_overlapping_intervals,
)


DEFAULT_START_DATE = pd.Timestamp("2015-01-01")
DEFAULT_END_DATE = pd.Timestamp("2025-12-31")


# ---------------------------------------------------------------------------
# Membership validation
# ---------------------------------------------------------------------------

def _validate_membership_intervals(
    membership: pd.DataFrame,
) -> None:
    """
    Validate point-in-time membership intervals.

    For each security, membership intervals must not overlap.

    Intervals are inclusive:

        EffectiveFrom <= Date <= EffectiveTo

    Therefore, if the next interval begins on or before the previous
    interval ends, the membership history is invalid.
    """

    required = {
        "Symbol",
        "EffectiveFrom",
        "EffectiveTo",
    }

    missing = required - set(membership.columns)

    if missing:
        raise ValueError(
            "Nifty 50 membership is missing "
            f"{sorted(missing)}"
        )

    data = membership.copy()

    data["Symbol"] = (
        data["Symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data["EffectiveFrom"] = pd.to_datetime(
        data["EffectiveFrom"],
        errors="coerce",
    )

    data["EffectiveTo"] = pd.to_datetime(
        data["EffectiveTo"],
        errors="coerce",
    )

    if data["EffectiveFrom"].isna().any():
        raise ValueError(
            "Nifty 50 membership contains invalid "
            "EffectiveFrom dates."
        )

    if data["EffectiveTo"].isna().any():
        raise ValueError(
            "Nifty 50 membership contains invalid "
            "EffectiveTo dates."
        )

    invalid_ranges = (
        data["EffectiveFrom"]
        > data["EffectiveTo"]
    )

    if invalid_ranges.any():
        raise ValueError(
            "Nifty 50 membership contains intervals where "
            "EffectiveFrom is after EffectiveTo."
        )

    ordered = data.sort_values(
        [
            "Symbol",
            "EffectiveFrom",
            "EffectiveTo",
        ]
    )

    overlapping_symbols: list[str] = []

    for symbol, group in ordered.groupby(
        "Symbol",
        sort=False,
    ):
        previous_end = None

        for _, row in group.iterrows():

            current_start = row["EffectiveFrom"]
            current_end = row["EffectiveTo"]

            if (
                previous_end is not None
                and current_start <= previous_end
            ):
                overlapping_symbols.append(
                    str(symbol)
                )

            if (
                previous_end is None
                or current_end > previous_end
            ):
                previous_end = current_end

    if overlapping_symbols:
        symbols = sorted(
            set(overlapping_symbols)
        )

        raise ValueError(
            "Overlapping Nifty 50 membership intervals "
            "detected for symbols: "
            f"{symbols}"
        )


# ---------------------------------------------------------------------------
# Historical Nifty 50 membership
# ---------------------------------------------------------------------------

def build_nifty50_membership(
    start_date: str | pd.Timestamp = DEFAULT_START_DATE,
    end_date: str | pd.Timestamp = DEFAULT_END_DATE,
    history_url: str = HISTORY_URL,
) -> pd.DataFrame:
    """
    Reconstruct point-in-time Nifty 50 membership intervals.

    The same historical membership source used for the Nifty 100
    reconstruction is used here. Only records whose index name is
    "Nifty 50" are retained.

    Returns
    -------
    pd.DataFrame
        Columns:

            Symbol
            EffectiveFrom
            EffectiveTo
            Source
            SourceUrl
            Confidence
    """

    import io

    import numpy as np
    import requests

    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)

    if start_date > end_date:
        raise ValueError(
            "start_date must not be after end_date."
        )

    response = requests.get(
        history_url,
        timeout=60,
    )

    response.raise_for_status()

    history = pd.read_csv(
        io.BytesIO(response.content)
    )

    required = {
        "index_name",
        "symbol",
        "valid_from",
        "valid_to",
    }

    missing = required - set(history.columns)

    if missing:
        raise ValueError(
            "Historical membership source is missing "
            f"{sorted(missing)}"
        )

    history["index_name"] = (
        history["index_name"]
        .astype(str)
        .str.strip()
    )

    history["symbol"] = (
        history["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    history["valid_from"] = pd.to_datetime(
        history["valid_from"],
        errors="coerce",
    )

    history["valid_to"] = pd.to_datetime(
        history["valid_to"],
        errors="coerce",
    )

    nifty50 = history[
        history["index_name"]
        .str.casefold()
        .eq("nifty 50")
    ].copy()

    nifty50 = nifty50[
        nifty50["valid_from"].notna()
    ]

    window = nifty50[
        (
            nifty50["valid_to"].isna()
            | (
                nifty50["valid_to"]
                >= start_date
            )
        )
        & (
            nifty50["valid_from"]
            <= end_date
        )
    ].copy()

    window["EffectiveFrom"] = (
        window["valid_from"]
        .clip(lower=start_date)
    )

    window["EffectiveTo"] = (
        window["valid_to"]
        - pd.Timedelta(days=1)
    )

    window.loc[
        window["EffectiveTo"].isna(),
        "EffectiveTo",
    ] = end_date

    window["EffectiveTo"] = (
        window["EffectiveTo"]
        .clip(upper=end_date)
    )

    window = window[
        window["EffectiveFrom"]
        <= window["EffectiveTo"]
    ].copy()

    window["Source"] = (
        "nse_historical_membership_reconstruction"
    )

    window["SourceUrl"] = history_url

    membership = (
        window[
            [
                "symbol",
                "EffectiveFrom",
                "EffectiveTo",
                "Source",
                "SourceUrl",
            ]
        ]
        .rename(
            columns={
                "symbol": "Symbol"
            }
        )
    )

    membership = (
        membership
        .sort_values(
            [
                "Symbol",
                "EffectiveFrom",
            ]
        )
        .reset_index(drop=True)
    )

    overlaps = find_overlapping_intervals(
        membership
    )

    if not overlaps.empty:
        raise ValueError(
            "Overlapping Nifty 50 membership intervals detected."
        )

    membership["Confidence"] = np.where(
        membership["EffectiveFrom"]
        >= pd.Timestamp("2017-01-01"),
        "HIGHER_CONFIDENCE",
        "LOWER_CONFIDENCE_PRE2017",
    )

    # Final structural validation.
    _validate_membership_intervals(
        membership
    )

    return membership


def save_nifty50_membership(
    membership: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save reconstructed Nifty 50 point-in-time membership.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    membership.to_csv(
        output_path,
        index=False,
    )


# ---------------------------------------------------------------------------
# Research panel construction
# ---------------------------------------------------------------------------

def build_nifty50_research_panel(
    canonical_panel: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """
    Filter the canonical adjusted Nifty 100 research panel using
    point-in-time Nifty 50 membership.

    The canonical panel already contains corporate-action-adjusted prices.
    This function does not perform another adjustment.
    """

    required_panel = {
        "Date",
        "Symbol",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Close_adjusted",
    }

    missing = required_panel - set(
        canonical_panel.columns
    )

    if missing:
        raise ValueError(
            "Canonical research panel is missing "
            f"{sorted(missing)}"
        )

    required_membership = {
        "Symbol",
        "EffectiveFrom",
        "EffectiveTo",
    }

    missing = required_membership - set(
        membership.columns
    )

    if missing:
        raise ValueError(
            "Nifty 50 membership is missing "
            f"{sorted(missing)}"
        )

    panel = canonical_panel.copy()

    panel["Date"] = pd.to_datetime(
        panel["Date"],
        errors="coerce",
    )

    panel["Symbol"] = (
        panel["Symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    membership = membership.copy()

    membership["Symbol"] = (
        membership["Symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    membership["EffectiveFrom"] = pd.to_datetime(
        membership["EffectiveFrom"],
        errors="coerce",
    )

    membership["EffectiveTo"] = pd.to_datetime(
        membership["EffectiveTo"],
        errors="coerce",
    )

    # Validate membership before applying it.
    _validate_membership_intervals(
        membership
    )

    pieces = []

    for symbol, intervals in membership.groupby(
        "Symbol",
        sort=False,
    ):
        stock = panel[
            panel["Symbol"] == symbol
        ].copy()

        if stock.empty:
            continue

        for _, interval in intervals.iterrows():

            mask = (
                (
                    stock["Date"]
                    >= interval["EffectiveFrom"]
                )
                & (
                    stock["Date"]
                    <= interval["EffectiveTo"]
                )
            )

            if mask.any():
                pieces.append(
                    stock.loc[mask]
                )

    if not pieces:
        raise ValueError(
            "No canonical panel observations matched "
            "the historical Nifty 50 membership."
        )

    result = pd.concat(
        pieces,
        ignore_index=True,
    )

    result = (
        result
        .sort_values(
            [
                "Symbol",
                "Date",
            ]
        )
        .reset_index(drop=True)
    )

    _validate_nifty50_panel(
        result
    )

    return result


def _validate_nifty50_panel(
    panel: pd.DataFrame,
) -> None:
    """
    Validate the structural invariants of the Nifty 50 panel.
    """

    if panel.empty:
        raise ValueError(
            "Nifty 50 research panel is empty."
        )

    if panel.duplicated(
        ["Date", "Symbol"]
    ).any():
        raise ValueError(
            "Nifty 50 research panel contains "
            "duplicate Date/Symbol rows."
        )

    if panel["Date"].isna().any():
        raise ValueError(
            "Nifty 50 research panel contains "
            "missing dates."
        )

    if panel["Symbol"].isna().any():
        raise ValueError(
            "Nifty 50 research panel contains "
            "missing symbols."
        )

    if not panel[
        "Close_adjusted"
    ].notna().all():
        raise ValueError(
            "Nifty 50 research panel contains "
            "missing Close_adjusted values."
        )

    if (
        panel["Close_adjusted"] <= 0
    ).any():
        raise ValueError(
            "Nifty 50 research panel contains "
            "non-positive Close_adjusted values."
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def membership_diagnostics(
    panel: pd.DataFrame,
    *,
    expected_max_members: int = 50,
) -> pd.DataFrame:
    """
    Report the number of observed Nifty 50 constituents per date.

    This measures observed panel coverage, not necessarily the theoretical
    constituent count of the index on each date.
    """

    counts = (
        panel.groupby("Date")["Symbol"]
        .nunique()
        .rename("observed_symbols")
        .reset_index()
    )

    counts["below_50"] = (
        counts["observed_symbols"]
        < expected_max_members
    )

    counts["above_50"] = (
        counts["observed_symbols"]
        > expected_max_members
    )

    return counts


# ---------------------------------------------------------------------------
# Project-level pipeline
# ---------------------------------------------------------------------------

def build_nifty50_research_panel_from_project(
    project_root: str | Path,
    *,
    start_date: str | pd.Timestamp = DEFAULT_START_DATE,
    end_date: str | pd.Timestamp = DEFAULT_END_DATE,
    membership_path: str | Path | None = None,
    canonical_panel_path: str | Path | None = None,
    output_path: str | Path | None = None,
    diagnostics_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the complete Nifty 50 research panel from existing project data.
    """

    root = Path(project_root)

    membership_path = Path(
        membership_path
        or root
        / "data"
        / "raw"
        / "universe"
        / "nifty50_membership.csv"
    )

    canonical_panel_path = Path(
        canonical_panel_path
        or root
        / "data"
        / "processed"
        / "nifty100_research_panel.parquet"
    )

    output_path = Path(
        output_path
        or root
        / "data"
        / "processed"
        / "nifty50_research_panel.parquet"
    )

    diagnostics_path = Path(
        diagnostics_path
        or root
        / "data"
        / "processed"
        / "nifty50_membership_diagnostics.parquet"
    )

    if not canonical_panel_path.exists():
        raise FileNotFoundError(
            "Canonical Nifty 100 research panel not found: "
            f"{canonical_panel_path}"
        )

    # -------------------------------------------------------
    # Membership
    # -------------------------------------------------------

    if membership_path.exists():

        membership = pd.read_csv(
            membership_path,
            parse_dates=[
                "EffectiveFrom",
                "EffectiveTo",
            ],
        )

        # Important: validate an existing membership file too.
        _validate_membership_intervals(
            membership
        )

    else:

        membership = build_nifty50_membership(
            start_date=start_date,
            end_date=end_date,
        )

        save_nifty50_membership(
            membership,
            membership_path,
        )

    # -------------------------------------------------------
    # Canonical Nifty 100 panel
    # -------------------------------------------------------

    canonical = pd.read_parquet(
        canonical_panel_path
    )

    canonical["Date"] = pd.to_datetime(
        canonical["Date"]
    )

    start = pd.Timestamp(
        start_date
    )

    end = pd.Timestamp(
        end_date
    )

    if start > end:
        raise ValueError(
            "start_date must not be after end_date."
        )

    canonical = canonical.loc[
        (canonical["Date"] >= start)
        & (canonical["Date"] <= end)
    ].copy()

    # -------------------------------------------------------
    # Nifty 50 panel
    # -------------------------------------------------------

    panel = build_nifty50_research_panel(
        canonical,
        membership,
    )

    diagnostics = membership_diagnostics(
        panel
    )

    # -------------------------------------------------------
    # Persistence
    # -------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    diagnostics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel.to_parquet(
        output_path,
        index=False,
    )

    diagnostics.to_parquet(
        diagnostics_path,
        index=False,
    )

    return panel, diagnostics