"""
Historical Nifty 100 point-in-time membership reconstruction.

The source and confidence convention are the ones used in the existing
membership notebook. This module does not invent pre-2017 membership.
"""
from __future__ import annotations
from pathlib import Path
import io
import requests
import numpy as np
import pandas as pd

HISTORY_URL="https://raw.githubusercontent.com/aditya-jha/nse-historical-membership/main/index_history/data/index_membership_history.csv"
NSE_CURRENT_URL="https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"

def find_overlapping_intervals(df: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for symbol,g in df.groupby("Symbol",sort=False):
        g=g.sort_values("EffectiveFrom"); previous_end=None
        for _,row in g.iterrows():
            if previous_end is not None and row["EffectiveFrom"]<=previous_end:
                rows.append({"Symbol":symbol,"PreviousEnd":previous_end,"CurrentStart":row["EffectiveFrom"]})
            previous_end=row["EffectiveTo"]
    return pd.DataFrame(rows)

def build_nifty100_membership(
    start_date="2015-01-01",
    end_date="2025-12-31",
    history_url: str = HISTORY_URL,
) -> pd.DataFrame:
    start_date=pd.Timestamp(start_date); end_date=pd.Timestamp(end_date)
    response=requests.get(history_url,timeout=60); response.raise_for_status()
    history=pd.read_csv(io.BytesIO(response.content))
    required={"index_name","symbol","valid_from","valid_to"}
    missing=required-set(history.columns)
    if missing: raise ValueError(f"Historical membership source is missing {sorted(missing)}")
    history["index_name"]=history["index_name"].astype(str).str.strip()
    history["symbol"]=history["symbol"].astype(str).str.strip().str.upper()
    history["valid_from"]=pd.to_datetime(history["valid_from"],errors="coerce")
    history["valid_to"]=pd.to_datetime(history["valid_to"],errors="coerce")
    nifty100=history[history["index_name"].str.casefold().eq("nifty 100")].copy()
    nifty100=nifty100[nifty100["valid_from"].notna()]
    window=nifty100[(nifty100["valid_to"].isna()|(nifty100["valid_to"]>=start_date))&(nifty100["valid_from"]<=end_date)].copy()
    window["EffectiveFrom"]=window["valid_from"].clip(lower=start_date)
    window["EffectiveTo"]=(window["valid_to"]-pd.Timedelta(days=1))
    window.loc[window["EffectiveTo"].isna(),"EffectiveTo"]=end_date
    window["EffectiveTo"]=window["EffectiveTo"].clip(upper=end_date)
    window=window[window["EffectiveFrom"]<=window["EffectiveTo"]].copy()
    window["Source"]="nse_historical_membership_reconstruction"; window["SourceUrl"]=history_url
    membership=window[["symbol","EffectiveFrom","EffectiveTo","Source","SourceUrl"]].rename(columns={"symbol":"Symbol"})
    membership=membership.sort_values(["Symbol","EffectiveFrom"]).reset_index(drop=True)
    overlaps=find_overlapping_intervals(membership)
    if not overlaps.empty: raise ValueError("Overlapping Nifty 100 membership intervals detected.")
    membership["Confidence"]=np.where(membership["EffectiveFrom"]>=pd.Timestamp("2017-01-01"),"HIGHER_CONFIDENCE","LOWER_CONFIDENCE_PRE2017")
    return membership

def validate_current_nifty100(membership: pd.DataFrame, current_url: str = NSE_CURRENT_URL, end_date="2025-12-31") -> dict:
    response=requests.get(current_url,timeout=60,headers={"User-Agent":"Mozilla/5.0","Referer":"https://www.niftyindices.com/"})
    response.raise_for_status()
    current=pd.read_csv(io.BytesIO(response.content))
    candidates=[c for c in current.columns if str(c).strip().casefold()=="symbol"]
    if not candidates: raise ValueError("Could not identify Symbol column in NSE current snapshot.")
    current_symbols=set(current[candidates[0]].astype(str).str.strip().str.upper())
    reconstructed=set(membership.loc[membership["EffectiveTo"]==pd.Timestamp(end_date),"Symbol"])
    return {"current_count":len(current_symbols),"reconstructed_open_count":len(reconstructed),
            "missing_from_reconstruction":sorted(current_symbols-reconstructed),
            "extra_in_reconstruction":sorted(reconstructed-current_symbols)}

def save_membership(membership: pd.DataFrame, output_path: str | Path) -> None:
    output_path=Path(output_path); output_path.parent.mkdir(parents=True,exist_ok=True)
    membership.to_csv(output_path,index=False)
