"""
NSE corporate-action parsing and historical-price adjustment.

Supported events already established in the research:
    - bonus issues
    - face-value splits/sub-divisions
    - cash dividends
    - rights issues

Adjustment convention:
    A_t = product(F_j for all events j with ExDate_j > t)

For dividends and rights, the reference price is the latest available
closing price strictly before the ex-date (the cum-event price). This
handles ex-dates that are not present in the price panel.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
import numpy as np
import pandas as pd

BONUS_RE=re.compile(r"\bbonus\s+(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",re.I)
FACE_SPLIT_RE=re.compile(r"(?:from|from\s+rs\.?)\s*rs\.?\s*(\d+(?:\.\d+)?).*?(?:to)\s*(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)",re.I)
FACE_SPLIT_FALLBACK_RE=re.compile(r"from\s+rs\.?\s*(\d+(?:\.\d+)?).*?to\s+(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)",re.I)
DIVIDEND_RE=re.compile(r"(?:dividend|special\s+dividend)\s*[-:]\s*(?:Rs\.?|Re\.?)\s*(\d+(?:\.\d+)?)",re.I)
RIGHTS_RATIO_RE=re.compile(r"\brights\b.*?(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",re.I)
RIGHTS_PREMIUM_RE=re.compile(r"premium\s+(?:Rs\.?|Re\.?)\s*(\d+(?:\.\d+)?)",re.I)
RIGHTS_PRICE_RE=re.compile(r"(?:at|price|issue\s+price|subscription\s+price)\s*(?:Rs\.?|Re\.?)?\s*(\d+(?:\.\d+)?)",re.I)

class CorporateActionType(str,Enum):
    SPLIT="split"; BONUS="bonus"; DIVIDEND="dividend"; RIGHTS="rights"

@dataclass(frozen=True)
class CorporateAction:
    symbol:str
    ex_date:pd.Timestamp
    action_type:CorporateActionType
    old_shares:float|None=None
    new_shares:float|None=None
    cash_amount:float|None=None
    rights_price:float|None=None
    source:str="NSE"

def clean_purpose(value) -> str:
    if pd.isna(value): return ""
    return re.sub(r"\s+"," ",str(value)).strip()

def parse_bonus(purpose:str):
    m=BONUS_RE.search(purpose)
    if not m:return None
    bonus=float(m.group(1)); old=float(m.group(2))
    if bonus<=0 or old<=0:return None
    new=old+bonus
    return {"old_shares":old,"new_shares":new,"event_factor":old/new,"parse_status":"parsed"}

def parse_split(purpose:str):
    m=FACE_SPLIT_RE.search(purpose) or FACE_SPLIT_FALLBACK_RE.search(purpose)
    if not m:return None
    old_face=float(m.group(1)); new_face=float(m.group(2))
    if old_face<=0 or new_face<=0:return None
    multiplier=old_face/new_face
    return {"old_shares":1.0,"new_shares":multiplier,"event_factor":new_face/old_face,"parse_status":"parsed"}

def parse_dividend(purpose:str):
    matches=DIVIDEND_RE.findall(purpose)
    if not matches:return None
    amounts=[float(x) for x in matches]
    if any(x<0 for x in amounts):return None
    return {"cash_amount":float(sum(amounts)),"dividend_components":len(amounts),"parse_status":"parsed"}

def parse_rights(purpose:str, face_value):
    ratio=RIGHTS_RATIO_RE.search(purpose)
    if ratio is None:return None
    rights=float(ratio.group(1)); old=float(ratio.group(2))
    if rights<=0 or old<=0:return None
    premium=RIGHTS_PREMIUM_RE.search(purpose)
    if premium is not None:
        if pd.isna(face_value) or float(face_value)<=0:
            return {"parse_status":"review","review_reason":"Rights premium found but face value is missing."}
        price=float(face_value)+float(premium.group(1)); source="face_value_plus_premium"
    else:
        explicit=RIGHTS_PRICE_RE.search(purpose)
        if explicit is None:
            return {"parse_status":"review","review_reason":"Rights ratio found but subscription price is ambiguous."}
        price=float(explicit.group(1)); source="explicit_issue_price"
    if price<0:return {"parse_status":"review","review_reason":"Negative rights subscription price."}
    return {"old_shares":old,"new_shares":old+rights,"rights_price":price,"rights_price_source":source,"parse_status":"parsed"}

def classify_and_parse_row(row) -> dict:
    purpose=clean_purpose(row.get("Purpose","")); upper=purpose.upper()
    base={"Symbol":str(row["Symbol"]).strip().upper(),"ExDate":row["ExDate"],"Purpose":purpose,
          "FaceValue":row.get("FaceValue",np.nan),"Source":row.get("Source","NSE"),
          "SourceURL":row.get("SourceURL",None),"action_type":"OTHER","old_shares":np.nan,
          "new_shares":np.nan,"cash_amount":np.nan,"rights_price":np.nan,"event_factor":np.nan,
          "dividend_components":np.nan,"rights_price_source":None,"parse_status":"ignored","review_reason":None}
    if "RIGHTS" in upper:
        p=parse_rights(purpose,row.get("FaceValue",np.nan)); base["action_type"]="RIGHTS"
        if p is None: base.update(parse_status="review",review_reason="Rights keyword found but ratio could not be parsed.")
        else: base.update(p)
        return base
    if "BONUS" in upper:
        p=parse_bonus(purpose); base["action_type"]="BONUS"
        if p is None: base.update(parse_status="review",review_reason="Bonus keyword found but ratio could not be parsed.")
        else: base.update(p)
        return base
    if any(x in upper for x in ["SPLIT","SUB-DIVISION","SUBDIVISION"]):
        p=parse_split(purpose); base["action_type"]="SPLIT"
        if p is None: base.update(parse_status="review",review_reason="Split keyword found but face-value ratio could not be parsed.")
        else: base.update(p)
        return base
    if "DIVIDEND" in upper:
        p=parse_dividend(purpose); base["action_type"]="DIVIDEND"
        if p is None: base.update(parse_status="review",review_reason="Dividend keyword found but cash amount could not be parsed.")
        else: base.update(p)
        return base
    return base

def parse_corporate_actions(ca:pd.DataFrame,panel:pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    required_ca={"Symbol","Purpose","ExDate"}
    required_panel={"Date","Symbol"}
    if missing:=required_ca-set(ca.columns): raise ValueError(f"Corporate-action data missing {sorted(missing)}")
    if missing:=required_panel-set(panel.columns): raise ValueError(f"Panel missing {sorted(missing)}")
    ca=ca.copy(); panel=panel.copy()
    ca["ExDate"]=pd.to_datetime(ca["ExDate"],errors="coerce")
    panel["Date"]=pd.to_datetime(panel["Date"])
    ca["Symbol"]=ca["Symbol"].astype(str).str.strip().str.upper()
    panel["Symbol"]=panel["Symbol"].astype(str).str.strip().str.upper()
    start,end=panel["Date"].min(),panel["Date"].max()
    ca=ca[ca["Symbol"].isin(set(panel["Symbol"])) & ca["ExDate"].between(start,end)].copy()
    parsed=pd.DataFrame([classify_and_parse_row(row) for _,row in ca.iterrows()])
    candidates=parsed[parsed["action_type"].isin(["BONUS","SPLIT","DIVIDEND","RIGHTS"])].copy()
    review=candidates[candidates["parse_status"].eq("review")].copy()
    usable=candidates[candidates["parse_status"].eq("parsed")].copy()
    if usable["ExDate"].isna().any(): raise ValueError("Usable corporate actions contain missing ExDate.")
    ratio=usable[usable["action_type"].isin(["BONUS","SPLIT","RIGHTS"])]
    if not ratio.empty and (ratio[["old_shares","new_shares"]]<=0).any().any(): raise ValueError("Non-positive share counts found.")
    if not usable.empty and (usable["event_factor"]<=0).any():
        # event_factor is not populated for dividend/rights in the parsed table; validate only non-null values.
        bad=usable["event_factor"].dropna()<=0
        if bad.any(): raise ValueError("Non-positive corporate-action factor found.")
    div=usable[usable["action_type"].eq("DIVIDEND")].copy()
    nondiv=usable[~usable["action_type"].eq("DIVIDEND")].copy()
    if not div.empty:
        div=div.groupby(["Symbol","ExDate"],as_index=False).agg(
            Purpose=("Purpose",lambda x:" | ".join(map(str,x))),FaceValue=("FaceValue","first"),
            Source=("Source","first"),SourceURL=("SourceURL","first"),cash_amount=("cash_amount","sum"),
            dividend_components=("dividend_components","sum"),parse_status=("parse_status","first"),
            action_type=("action_type","first"))
        for col in ["old_shares","new_shares","rights_price","event_factor","rights_price_source"]: div[col]=np.nan
        usable=pd.concat([nondiv,div],ignore_index=True,sort=False)
    usable=usable.sort_values(["Symbol","ExDate","action_type"]).reset_index(drop=True)
    return parsed,usable,review

def validate_action(action:CorporateAction)->None:
    if not action.symbol: raise ValueError("Corporate action must have a security symbol.")
    if pd.isna(action.ex_date): raise ValueError("Corporate action must have an ex-date.")
    if action.action_type in {CorporateActionType.SPLIT,CorporateActionType.BONUS,CorporateActionType.RIGHTS}:
        if action.old_shares is None or action.new_shares is None or action.old_shares<=0 or action.new_shares<=0: raise ValueError("Share counts must be positive.")
    if action.action_type==CorporateActionType.DIVIDEND and (action.cash_amount is None or action.cash_amount<0): raise ValueError("Dividend cash amount must be non-negative.")
    if action.action_type==CorporateActionType.RIGHTS and (action.rights_price is None or action.rights_price<0): raise ValueError("Rights subscription price must be non-negative.")

def price_adjustment_factor(action:CorporateAction,reference_price:float|None=None)->float:
    validate_action(action)
    if action.action_type in {CorporateActionType.SPLIT,CorporateActionType.BONUS}: return float(action.old_shares/action.new_shares)
    if reference_price is None or reference_price<=0: raise ValueError("A positive cum-event reference price is required.")
    if action.action_type==CorporateActionType.DIVIDEND:
        factor=(reference_price-action.cash_amount)/reference_price
    elif action.action_type==CorporateActionType.RIGHTS:
        rights=action.new_shares-action.old_shares
        if rights<=0: raise ValueError("Rights issue must create additional shares.")
        terp=(action.old_shares*reference_price+rights*action.rights_price)/action.new_shares
        factor=terp/reference_price
    else: raise ValueError(f"Unsupported corporate action: {action.action_type}")
    if factor<=0: raise ValueError("Corporate-action adjustment factor must be positive.")
    return float(factor)

def previous_trading_close(prices:pd.DataFrame,ex_date:pd.Timestamp)->tuple[pd.Timestamp,float]:
    prior=prices.loc[prices["Date"]<ex_date,["Date","Close"]].dropna(subset=["Close"]).sort_values("Date")
    if prior.empty: raise ValueError(f"No prior trading close exists before ex-date {ex_date.date()}.")
    row=prior.iloc[-1]; return pd.Timestamp(row["Date"]),float(row["Close"])

def row_to_corporate_action(row)->CorporateAction:
    return CorporateAction(symbol=str(row["Symbol"]),ex_date=pd.Timestamp(row["ExDate"]),
        action_type=CorporateActionType(str(row["action_type"]).lower()),
        old_shares=None if pd.isna(row.get("old_shares",np.nan)) else float(row["old_shares"]),
        new_shares=None if pd.isna(row.get("new_shares",np.nan)) else float(row["new_shares"]),
        cash_amount=None if pd.isna(row.get("cash_amount",np.nan)) else float(row["cash_amount"]),
        rights_price=None if pd.isna(row.get("rights_price",np.nan)) else float(row["rights_price"]),
        source=str(row.get("Source","NSE")) if pd.notna(row.get("Source","NSE")) else "NSE")

def apply_adjustments(prices:pd.DataFrame,actions:list[CorporateAction],price_columns:list[str]|None=None)->pd.DataFrame:
    if price_columns is None: price_columns=["Open","High","Low","Close"]
    required={"Date","Close",*price_columns}
    if missing:=required-set(prices.columns): raise ValueError(f"Missing price columns: {sorted(missing)}")
    result=prices.copy(); result["Date"]=pd.to_datetime(result["Date"])
    result=result.sort_values("Date").reset_index(drop=True); result["adjustment_factor"]=1.0
    for action in sorted(actions,key=lambda x:x.ex_date):
        validate_action(action)
        reference=None
        if action.action_type in {CorporateActionType.DIVIDEND,CorporateActionType.RIGHTS}:
            prior=result.loc[
                result["Date"] < action.ex_date,
                ["Date", "Close"],
            ].dropna(subset=["Close"])
            if prior.empty:
                # The research panel starts on/after the event date.
                # There are no historical observations in this panel that
                # can be adjusted by this event, so leave the factor at 1.
                continue
            _,reference=previous_trading_close(result[["Date","Close"]],action.ex_date)
        factor=price_adjustment_factor(action,reference)
        result.loc[result["Date"]<action.ex_date,"adjustment_factor"]*=factor
    for col in price_columns: result[f"{col}_adjusted"]=result[col]*result["adjustment_factor"]
    return result

def build_adjusted_research_panel(panel:pd.DataFrame,usable_events:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    actions_by_symbol={}
    for _,row in usable_events.iterrows():
        actions_by_symbol.setdefault(str(row["Symbol"]),[]).append(row_to_corporate_action(row))
    parts=[]; audit=[]
    for symbol,g in panel.groupby("Symbol",sort=False):
        prices=g[["Date","Symbol","Open","High","Low","Close"]].copy().sort_values("Date")
        actions=actions_by_symbol.get(symbol,[])
        adjusted=apply_adjustments(prices,actions) if actions else prices.assign(adjustment_factor=1.0)
        for c in ["Open","High","Low","Close"]:
            if f"{c}_adjusted" not in adjusted: adjusted[f"{c}_adjusted"]=adjusted[c]
        parts.append(adjusted[["Date","Symbol","adjustment_factor","Open_adjusted","High_adjusted","Low_adjusted","Close_adjusted"]])
        for action in actions:
            if action.action_type in {CorporateActionType.DIVIDEND,CorporateActionType.RIGHTS}:
                prior=prices.loc[
                    prices["Date"] < action.ex_date,
                    ["Date", "Close"],
                ].dropna(subset=["Close"])
                exclose=prices.loc[prices["Date"].eq(action.ex_date),"Close"]
                if prior.empty:
                    audit.append({
                        "Symbol":symbol,"ExDate":action.ex_date,
                        "action_type":action.action_type.value,
                        "reference_date":pd.NaT,"reference_price":np.nan,
                        "raw_close_on_exdate":float(exclose.iloc[0]) if not exclose.empty else np.nan,
                        "computed_factor":np.nan,
                        "status":"SKIPPED_NO_PRIOR_PRICE",
                    })
                    continue
                ref_date,ref_price=previous_trading_close(prices[["Date","Close"]],action.ex_date)
            else:
                ref_date,ref_price=pd.NaT,np.nan
                exclose=prices.loc[prices["Date"].eq(action.ex_date),"Close"]
            factor=price_adjustment_factor(action,None if pd.isna(ref_price) else ref_price)
            audit.append({"Symbol":symbol,"ExDate":action.ex_date,"action_type":action.action_type.value,
                          "reference_date":ref_date,"reference_price":ref_price,
                          "raw_close_on_exdate":float(exclose.iloc[0]) if not exclose.empty else np.nan,
                          "computed_factor":factor,
                          "status":"OK" if not exclose.empty else "OK_NON_TRADING_EXDATE"})
    adjusted_prices=pd.concat(parts,ignore_index=True)
    out=panel.merge(adjusted_prices,on=["Date","Symbol"],how="left",validate="one_to_one")
    if out["Close_adjusted"].isna().any() or (out["Close_adjusted"]<=0).any(): raise ValueError("Invalid adjusted close.")
    if out.duplicated(["Date","Symbol"]).any(): raise ValueError("Duplicate Date/Symbol observations after adjustment.")
    if len(out)!=len(panel): raise ValueError("Adjustment changed the number of panel observations.")
    return out.sort_values(["Symbol","Date"]).reset_index(drop=True),pd.DataFrame(audit)

def save_corporate_action_outputs(parsed,review,panel,audit,processed_dir):
    processed_dir=Path(processed_dir); processed_dir.mkdir(parents=True,exist_ok=True)
    parsed.to_parquet(processed_dir/"nifty100_corporate_actions_parsed.parquet",index=False)
    review.to_parquet(processed_dir/"corporate_actions_review_required.parquet",index=False)
    panel.to_parquet(processed_dir/"nifty100_research_panel.parquet",index=False)
    audit.to_parquet(processed_dir/"corporate_actions_adjustment_audit.parquet",index=False)
