"""
NSE corporate-action acquisition and normalization.

This is the acquisition logic from the completed corporate-action
download notebook. It preserves raw JSON windows and produces the
normalized parquet table used by the adjustment stage.
"""
from __future__ import annotations
from pathlib import Path
from datetime import date,timedelta
import json,time
import requests
import pandas as pd

NSE_BASE="https://www.nseindia.com"
CORPORATE_ACTIONS_ENDPOINT=f"{NSE_BASE}/api/corporates-corporateActions"
HEADERS={"User-Agent":"Mozilla/5.0","Accept":"application/json, text/plain, */*","Referer":"https://www.nseindia.com/companies-listing/corporate-filings-actions","Connection":"keep-alive"}

def iter_date_windows(start:date,end:date,window_days:int=90):
    current=start
    while current<=end:
        window_end=min(current+timedelta(days=window_days-1),end)
        yield current,window_end
        current=window_end+timedelta(days=1)

def nse_date(d:date)->str:return d.strftime("%d-%m-%Y")

def fetch_window(session:requests.Session,start:date,end:date,max_retries:int=4):
    params={"index":"equities","from_date":nse_date(start),"to_date":nse_date(end)}
    last_error=None
    for attempt in range(1,max_retries+1):
        try:
            response=session.get(CORPORATE_ACTIONS_ENDPOINT,params=params,timeout=45)
            response.raise_for_status(); payload=response.json()
            if not isinstance(payload,list): raise ValueError(f"Unexpected NSE response type: {type(payload).__name__}")
            return payload,response.url
        except Exception as exc:
            last_error=exc
            if attempt<max_retries: time.sleep(2**(attempt-1))
    raise RuntimeError(f"NSE corporate-action request failed for {start} to {end}: {last_error}")

def download_corporate_actions(raw_dir:str|Path,start_date:date,end_date:date,window_days:int=90,max_retries:int=4,pause_seconds:float=1.0):
    raw_dir=Path(raw_dir); raw_dir.mkdir(parents=True,exist_ok=True)
    session=requests.Session(); session.headers.update(HEADERS)
    session.get(NSE_BASE,timeout=30).raise_for_status()
    rows=[]
    try:
        for start,end in iter_date_windows(start_date,end_date,window_days):
            year_dir=raw_dir/str(start.year); year_dir.mkdir(parents=True,exist_ok=True)
            path=year_dir/f"corporate_actions_{start:%Y%m%d}_{end:%Y%m%d}.json"
            if path.exists():
                payload=json.loads(path.read_text(encoding="utf-8")); status="reused"; url=""
            else:
                payload,url=fetch_window(session,start,end,max_retries); path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8"); status="downloaded"; time.sleep(pause_seconds)
            rows.append({"window_start":start.isoformat(),"window_end":end.isoformat(),"status":status,"rows":len(payload),"raw_file":str(path),"url":url})
    finally: session.close()
    return pd.DataFrame(rows)

def parse_nse_date(value):
    if value is None or (isinstance(value,float) and pd.isna(value)): return pd.NaT
    value=str(value).strip()
    if not value or value in {"-","NA","N/A","None"}: return pd.NaT
    return pd.to_datetime(value,errors="coerce",dayfirst=True)

def load_raw_corporate_actions(raw_dir:str|Path)->pd.DataFrame:
    raw_dir=Path(raw_dir); records=[]
    for raw_path in sorted(raw_dir.glob("*/corporate_actions_*.json")):
        payload=json.loads(raw_path.read_text(encoding="utf-8"))
        for row in payload:
            if not isinstance(row,dict): continue
            records.append({
                "Symbol":row.get("symbol",row.get("SYMBOL")),
                "CompanyName":row.get("comp",row.get("COMPANY NAME")),
                "Series":row.get("series",row.get("SERIES")),
                "FaceValue":row.get("faceVal",row.get("FACE VALUE")),
                "Purpose":row.get("subject",row.get("PURPOSE")),
                "ExDate":row.get("exDate",row.get("EX-DATE")),
                "RecordDate":row.get("recDate",row.get("RECORD DATE")),
                "BookClosureStart":row.get("bcStartDate",row.get("BOOK CLOSURE START DATE")),
                "BookClosureEnd":row.get("bcEndDate",row.get("BOOK CLOSURE END DATE")),
                "PaymentDate":row.get("payDate"),
                "Remarks":row.get("remarks"),
                "Source":"NSE",
                "SourceURL":"https://www.nseindia.com/companies-listing/corporate-filings-actions",
                "RawFile":str(raw_path),
            })
    if not records: raise RuntimeError("No corporate-action records found.")
    df=pd.DataFrame(records)
    df["Symbol"]=df["Symbol"].astype("string").str.strip().str.upper()
    df["Series"]=df["Series"].astype("string").str.strip().str.upper()
    df["Purpose"]=df["Purpose"].astype("string").str.strip()
    for col in ["ExDate","RecordDate","BookClosureStart","BookClosureEnd","PaymentDate"]: df[col]=df[col].map(parse_nse_date)
    df["FaceValue"]=pd.to_numeric(df["FaceValue"],errors="coerce")
    return df

def normalize_and_save_corporate_actions(raw_dir,output_path):
    df=load_raw_corporate_actions(raw_dir)
    output_path=Path(output_path); output_path.parent.mkdir(parents=True,exist_ok=True); df.to_parquet(output_path,index=False)
    return df
