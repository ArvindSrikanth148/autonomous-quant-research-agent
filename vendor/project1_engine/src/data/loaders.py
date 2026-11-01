"""
Market-data loading utilities for the NSE research pipeline.

The current project uses a normalized multi-security Parquet panel,
not one CSV per stock. CSV loading is retained as a compatibility
helper for small external datasets.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "Date",
    "Symbol",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


def _validate_required_columns(df: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _normalize_loaded_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the fields that must be consistent across loaders."""
    _validate_required_columns(df)

    result = df.copy()
    result["Date"] = pd.to_datetime(
    result["Date"], errors="raise"
).astype("datetime64[ns]")
    result["Symbol"] = (
        result["Symbol"].astype("string").str.strip().str.upper()
    )

    if "Series" in result.columns:
        result["Series"] = (
            result["Series"].astype("string").str.strip().str.upper()
        )

    return result.sort_values(["Date", "Symbol"]).reset_index(drop=True)


def load_parquet(filepath: str | Path) -> pd.DataFrame:
    """
    Load the project's normalized NSE/research panel from Parquet.

    Expected minimum schema:
    Date, Symbol, Open, High, Low, Close, Volume.

    Additional fields such as Universe, membership intervals, and
    provenance metadata are preserved unchanged.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_parquet(filepath)
    return _normalize_loaded_panel(df)


def load_research_panel(
    project_root: str | Path,
    *,
    adjusted: bool = False,
) -> pd.DataFrame:
    """
    Load the point-in-time Nifty 100 research panel.

    Parameters
    ----------
    project_root:
        Root of the quant project.

    adjusted:
        False -> raw point-in-time panel.
        True  -> panel after the corporate-action adjustment stage.
    """
    project_root = Path(project_root)

    if adjusted:
        filepath = (
            project_root
            / "data"
            / "processed"
            / "nifty100_research_panel.parquet"
        )
    else:
        filepath = (
            project_root
            / "data"
            / "processed"
            / "nifty100_research_panel_raw.parquet"
        )

    return load_parquet(filepath)


def load_nse_equity_panel(project_root: str | Path) -> pd.DataFrame:
    """Load the normalized NSE equity panel before universe filtering."""
    project_root = Path(project_root)
    filepath = (
        project_root
        / "data"
        / "processed"
        / "nse_equity_daily.parquet"
    )
    return load_parquet(filepath)


def load_csv(filepath: str | Path) -> pd.DataFrame:
    """
    Compatibility loader for a CSV containing the canonical market schema.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath)
    return _normalize_loaded_panel(df)


def load_multiple_csv(
    filepaths: list[str | Path],
) -> dict[str, pd.DataFrame]:
    """Compatibility helper for loading separate stock CSVs."""
    datasets: dict[str, pd.DataFrame] = {}

    for path in filepaths:
        path = Path(path)
        datasets[path.stem] = load_csv(path)

    return datasets
