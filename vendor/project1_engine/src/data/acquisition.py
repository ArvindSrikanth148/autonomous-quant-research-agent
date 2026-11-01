"""
NSE daily Bhavcopy acquisition for the research dataset.

This module contains only the acquisition logic already developed in the
data-acquisition notebook. It does not transform or analyze the downloaded
market data.
"""
from __future__ import annotations
from pathlib import Path
from datetime import time
import time as time_module
import requests
import pandas as pd

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/154.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
FORMAT_SWITCH = pd.Timestamp("2024-07-08")

def legacy_url(date: pd.Timestamp | str) -> str:
    d = pd.Timestamp(date)
    mon = d.strftime("%b").upper()
    return (
        "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
        f"{d.year}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
    )

def udiff_url(date: pd.Timestamp | str) -> str:
    d = pd.Timestamp(date)
    return (
        "https://nsearchives.nseindia.com/content/cm/"
        f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    )

def make_download_record(date, raw_dir: str | Path, format_switch: pd.Timestamp = FORMAT_SWITCH) -> dict:
    d = pd.Timestamp(date)
    raw_dir = Path(raw_dir)
    if d < format_switch:
        url = legacy_url(d)
        directory = raw_dir / "legacy" / str(d.year)
        fmt = "legacy"
    else:
        url = udiff_url(d)
        directory = raw_dir / "udiff" / str(d.year)
        fmt = "udiff"
    return {
        "date": d, "format": fmt, "url": url, "directory": directory,
        "filename": url.split("/")[-1],
    }

def download_one(record: dict, session: requests.Session, retries: int = 3, sleep_seconds: float = 1.0) -> dict:
    directory = Path(record["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / record["filename"]
    if destination.exists() and destination.stat().st_size > 0:
        return {**record, "status": "exists", "bytes": destination.stat().st_size, "path": str(destination)}
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            r = session.get(record["url"], timeout=60, allow_redirects=True)
            size = len(r.content)
            if r.status_code == 200 and size > 1000:
                destination.write_bytes(r.content)
                time_module.sleep(sleep_seconds)
                return {**record, "status": "downloaded", "bytes": size, "path": str(destination)}
            last_error = f"HTTP {r.status_code}; bytes={size}"
        except Exception as exc:
            last_error = repr(exc)
        time_module.sleep(sleep_seconds * attempt)
    return {**record, "status": "failed", "bytes": 0, "path": str(destination), "error": last_error}

def download_nse_bhavcopies(
    raw_dir: str | Path,
    start_date: str | pd.Timestamp = "2015-01-01",
    end_date: str | pd.Timestamp = "2025-12-31",
    retries: int = 3,
    sleep_seconds: float = 0.5,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    dates = pd.date_range(start_date, end_date, freq="B")
    records = [make_download_record(d, raw_dir) for d in dates]
    own_session = session is None
    session = session or requests.Session()
    session.headers.update(BASE_HEADERS)
    try:
        results = [download_one(r, session, retries=retries, sleep_seconds=sleep_seconds) for r in records]
    finally:
        if own_session:
            session.close()
    return pd.DataFrame(results)
