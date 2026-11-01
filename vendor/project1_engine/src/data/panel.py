"""
Point-in-time Nifty 100 research-panel construction.

A security is included on date t only when:

    EffectiveFrom <= t <= EffectiveTo

The panel is constructed by joining the normalized NSE equity panel
with point-in-time membership intervals.

This module does not perform corporate-action adjustment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


NSE_REQUIRED_COLUMNS = {
    "Date",
    "Symbol",
    "Series",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Turnover",
}

MEMBERSHIP_REQUIRED_COLUMNS = {
    "Symbol",
    "EffectiveFrom",
    "EffectiveTo",
}


def _validate_membership_intervals(
    membership: pd.DataFrame,
) -> None:
    """
    Validate that point-in-time membership intervals do not overlap.

    For a given security, at most one membership interval may cover
    any particular date.
    """

    overlaps: list[str] = []

    ordered = membership.sort_values(
        ["Symbol", "EffectiveFrom", "EffectiveTo"]
    )

    for symbol, group in ordered.groupby(
        "Symbol",
        sort=False,
    ):
        previous_end: pd.Timestamp | None = None

        for _, row in group.iterrows():
            current_start = row["EffectiveFrom"]
            current_end = row["EffectiveTo"]

            if previous_end is not None:
                if current_start <= previous_end:
                    overlaps.append(str(symbol))

            if (
                previous_end is None
                or current_end > previous_end
            ):
                previous_end = current_end

    if overlaps:
        symbols = sorted(set(overlaps))

        raise ValueError(
            "Overlapping membership intervals detected for symbols: "
            f"{symbols[:20]}"
        )


def build_research_panel(
    nse_panel: pd.DataFrame,
    membership: pd.DataFrame,
    start_date: str | pd.Timestamp = "2015-01-01",
    end_date: str | pd.Timestamp = "2025-12-31",
) -> pd.DataFrame:
    """
    Build the point-in-time Nifty 100 research panel.

    A market observation is retained only when its date lies inside
    the corresponding security's membership interval:

        EffectiveFrom <= Date <= EffectiveTo

    Parameters
    ----------
    nse_panel:
        Normalized NSE equity panel.

    membership:
        Point-in-time Nifty 100 membership intervals.

    start_date:
        First research date.

    end_date:
        Last research date.

    Returns
    -------
    pd.DataFrame
        Point-in-time Nifty 100 research panel.
    """

    nse = nse_panel.copy()
    mem = membership.copy()

    missing_nse = NSE_REQUIRED_COLUMNS - set(nse.columns)

    if missing_nse:
        raise ValueError(
            f"Missing NSE columns: {sorted(missing_nse)}"
        )

    missing_membership = (
        MEMBERSHIP_REQUIRED_COLUMNS - set(mem.columns)
    )

    if missing_membership:
        raise ValueError(
            "Missing membership columns: "
            f"{sorted(missing_membership)}"
        )

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if start > end:
        raise ValueError(
            "start_date must not be after end_date."
        )

    # ---------------------------------------------------------
    # Normalize dates and identifiers
    # ---------------------------------------------------------

    nse["Date"] = pd.to_datetime(
        nse["Date"],
        errors="coerce",
    )

    mem["EffectiveFrom"] = pd.to_datetime(
        mem["EffectiveFrom"],
        errors="coerce",
    )

    mem["EffectiveTo"] = pd.to_datetime(
        mem["EffectiveTo"],
        errors="coerce",
    )

    nse["Symbol"] = (
        nse["Symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    mem["Symbol"] = (
        mem["Symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # ---------------------------------------------------------
    # Remove observations outside requested research window
    # ---------------------------------------------------------

    nse = nse[
        nse["Date"].notna()
        & (nse["Date"] >= start)
        & (nse["Date"] <= end)
    ].copy()

    mem = mem[
        mem["EffectiveFrom"].notna()
        & mem["EffectiveTo"].notna()
        & (mem["EffectiveFrom"] <= end)
        & (mem["EffectiveTo"] >= start)
    ].copy()

    if nse.empty:
        raise ValueError(
            "No NSE observations remain inside the requested date range."
        )

    if mem.empty:
        raise ValueError(
            "No membership intervals overlap the requested date range."
        )

    # ---------------------------------------------------------
    # Validate membership intervals before joining
    # ---------------------------------------------------------

    _validate_membership_intervals(mem)

    # ---------------------------------------------------------
    # Restrict NSE observations to securities appearing in the
    # historical membership table.
    # ---------------------------------------------------------

    membership_symbols = set(
        mem["Symbol"].dropna()
    )

    candidate = nse[
        nse["Symbol"].isin(membership_symbols)
    ].copy()

    if candidate.empty:
        raise ValueError(
            "No NSE observations match the supplied membership universe."
        )

    # ---------------------------------------------------------
    # Join by Symbol.
    #
    # Each security/date observation may match at most one
    # membership interval because overlapping intervals have
    # already been rejected.
    # ---------------------------------------------------------

    membership_columns = [
        "Symbol",
        "EffectiveFrom",
        "EffectiveTo",
    ]

    for optional_column in [
        "Source",
        "SourceUrl",
        "Confidence",
    ]:
        if optional_column in mem.columns:
            membership_columns.append(
                optional_column
            )

    joined = candidate.merge(
        mem[membership_columns],
        on="Symbol",
        how="inner",
        validate="many_to_many",
    )

    # ---------------------------------------------------------
    # Keep observations that fall inside the point-in-time
    # membership interval.
    # ---------------------------------------------------------

    in_interval = (
        (joined["Date"] >= joined["EffectiveFrom"])
        & (joined["Date"] <= joined["EffectiveTo"])
    )

    panel = joined.loc[
        in_interval
    ].copy()

    # ---------------------------------------------------------
    # Final structural integrity checks
    # ---------------------------------------------------------

    if panel.duplicated(
        ["Date", "Symbol"]
    ).any():
        duplicates = (
            panel.loc[
                panel.duplicated(
                    ["Date", "Symbol"],
                    keep=False,
                ),
                ["Date", "Symbol"],
            ]
            .sort_values(["Date", "Symbol"])
            .head(20)
        )

        raise ValueError(
            "Duplicate Date/Symbol observations detected after "
            "point-in-time membership filtering.\n"
            f"{duplicates.to_string(index=False)}"
        )

    if panel.empty:
        raise ValueError(
            "Point-in-time membership filtering produced an empty panel."
        )

    # ---------------------------------------------------------
    # Universe metadata
    # ---------------------------------------------------------

    panel["Universe"] = "NIFTY100"
    panel["IsNifty100Member"] = 1

    panel = (
        panel
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )

    return panel


def save_research_panel(
    panel: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save the research panel as a Parquet file.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel.to_parquet(
        output_path,
        index=False,
    )