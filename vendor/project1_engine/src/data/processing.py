"""
NSE Bhavcopy parsing and normalization.

The research dataset uses NSE equity-series (EQ) observations. Raw NSE
archives can contain multiple security series for the same symbol/date,
so series selection happens before the research-panel duplicate check.

This module does not silently resolve duplicate EQ observations. A duplicate
(Date, Symbol) pair within the EQ research series is treated as a data-integrity
error and must be investigated.
"""

from __future__ import annotations

from pathlib import Path
import re
import zipfile

import pandas as pd


LEGACY_RENAME = {
    "SYMBOL": "Symbol",
    "SERIES": "Series",
    "OPEN": "Open",
    "HIGH": "High",
    "LOW": "Low",
    "CLOSE": "Close",
    "TOTTRDQTY": "Volume",
    "TOTTRDVAL": "Turnover",
}

UDIFF_RENAME = {
    "TradDt": "Date",
    "TckrSymb": "Symbol",
    "SctySrs": "Series",
    "OpnPric": "Open",
    "HghPric": "High",
    "LwPric": "Low",
    "ClsPric": "Close",
    "TtlTradgVol": "Volume",
    "TtlTrfVal": "Turnover",
}

REQUIRED = [
    "Date",
    "Symbol",
    "Series",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Turnover",
]


def parse_legacy_date(filename: str) -> pd.Timestamp:
    """Extract the trading date from a legacy NSE Bhavcopy filename."""
    match = re.search(
        r"cm(\d{2})([A-Za-z]{3})(\d{4})bhav\.csv",
        filename,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Could not parse legacy trading date from {filename}"
        )

    day, month, year = match.groups()

    return pd.to_datetime(
        f"{day}{month.upper()}{year}",
        format="%d%b%Y",
    )


def read_csv_from_zip(zip_path: str | Path) -> pd.DataFrame:
    """
    Read the single CSV contained in an NSE ZIP archive.

    The archive is read directly; it is not permanently extracted.
    """
    zip_path = Path(zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}, "
                f"found {csv_files}"
            )

        with archive.open(csv_files[0]) as handle:
            return pd.read_csv(handle, low_memory=False)


def parse_legacy_zip(zip_path: str | Path) -> pd.DataFrame:
    """Parse one legacy NSE Bhavcopy ZIP into the normalized schema."""
    zip_path = Path(zip_path)

    raw = read_csv_from_zip(zip_path)
    raw.columns = [str(column).strip() for column in raw.columns]

    missing = set(LEGACY_RENAME) - set(raw.columns)

    if missing:
        raise ValueError(
            f"{zip_path.name}: missing legacy columns "
            f"{sorted(missing)}"
        )

    result = raw.rename(columns=LEGACY_RENAME).copy()
    result["Date"] = parse_legacy_date(zip_path.name)

    return result[REQUIRED]


def parse_udiff_zip(zip_path: str | Path) -> pd.DataFrame:
    """Parse one NSE UDiFF Bhavcopy ZIP into the normalized schema."""
    zip_path = Path(zip_path)

    raw = read_csv_from_zip(zip_path)
    raw.columns = [str(column).strip() for column in raw.columns]

    missing = set(UDIFF_RENAME) - set(raw.columns)

    if missing:
        raise ValueError(
            f"{zip_path.name}: missing UDiFF columns "
            f"{sorted(missing)}"
        )

    result = raw.rename(columns=UDIFF_RENAME).copy()
    result["Date"] = pd.to_datetime(
        result["Date"],
        errors="coerce",
    )

    return result[REQUIRED]


def clean_normalized_panel(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp = "2015-01-01",
    end_date: str | pd.Timestamp = "2025-12-31",
    series: str = "EQ",
) -> pd.DataFrame:
    """
    Normalize and validate NSE observations for the research series.

    Processing order:

    1. Normalize dates, symbols, series, and numeric fields.
    2. Remove structurally incomplete/invalid observations.
    3. Restrict to the requested date range.
    4. Restrict to the requested security series (EQ by default).
    5. Reject duplicate (Date, Symbol) observations.
    6. Sort by Symbol and Date.

    Importantly, filtering to EQ occurs before the duplicate check because
    NSE can contain multiple security series for the same symbol/date.
    """
    required_columns = set(REQUIRED)
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not series:
        raise ValueError("series must be a non-empty string.")

    result = df.copy()

    result["Date"] = pd.to_datetime(
        result["Date"],
        errors="coerce",
    )

    result["Symbol"] = (
        result["Symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    result["Series"] = (
        result["Series"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Turnover",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    result = result.dropna(
        subset=[
            "Date",
            "Symbol",
            "Series",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]
    )

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if start > end:
        raise ValueError("start_date must not be after end_date.")

    result = result[
        (result["Date"] >= start)
        & (result["Date"] <= end)
    ]

    requested_series = str(series).strip().upper()

    result = result[
        result["Series"].eq(requested_series)
    ].copy()

    result = result[
        (result["Open"] > 0)
        & (result["High"] > 0)
        & (result["Low"] > 0)
        & (result["Close"] > 0)
        & (result["Volume"] >= 0)
    ]

    duplicate_mask = result.duplicated(
        subset=["Date", "Symbol"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = (
            result.loc[
                duplicate_mask,
                ["Date", "Symbol", "Series"],
            ]
            .sort_values(["Date", "Symbol"])
            .head(10)
        )

        raise ValueError(
            "Duplicate Date/Symbol observations detected during "
            "normalization after series filtering. "
            f"Examples:\n{duplicates.to_string(index=False)}"
        )

    return (
        result
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )


def build_equity_panel(
    bhavcopy_dir: str | Path,
    start_date: str | pd.Timestamp = "2015-01-01",
    end_date: str | pd.Timestamp = "2025-12-31",
) -> pd.DataFrame:
    """
    Parse all legacy and UDiFF Bhavcopy archives into the EQ research panel.

    Individual malformed archives are recorded and skipped. If no archive
    can be parsed at all, a ValueError containing the first parsing errors
    is raised.
    """
    bhavcopy_dir = Path(bhavcopy_dir)

    legacy_dir = bhavcopy_dir / "legacy"
    udiff_dir = bhavcopy_dir / "udiff"

    legacy_files = (
        sorted(legacy_dir.rglob("*.zip"))
        if legacy_dir.exists()
        else []
    )

    udiff_files = (
        sorted(udiff_dir.rglob("*.zip"))
        if udiff_dir.exists()
        else []
    )

    if not legacy_files and not udiff_files:
        raise FileNotFoundError(
            f"No NSE Bhavcopy ZIP files were found under {bhavcopy_dir}"
        )

    frames: list[pd.DataFrame] = []
    errors: list[tuple[str, str]] = []

    for path in legacy_files:
        try:
            frames.append(parse_legacy_zip(path))
        except Exception as exc:
            errors.append((str(path), str(exc)))

    for path in udiff_files:
        try:
            frames.append(parse_udiff_zip(path))
        except Exception as exc:
            errors.append((str(path), str(exc)))

    if not frames:
        raise ValueError(
            "No Bhavcopy files could be parsed. "
            f"Errors: {errors[:5]}"
        )

    normalized = clean_normalized_panel(
        pd.concat(frames, ignore_index=True),
        start_date=start_date,
        end_date=end_date,
        series="EQ",
    )

    return normalized


def save_equity_panel(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Save the normalized equity panel as Parquet."""
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        output_path,
        index=False,
    )
