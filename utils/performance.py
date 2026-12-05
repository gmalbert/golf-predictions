"""Timestamped paper-pick ledger, CLV, settlement, and drawdown reporting."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "data_files" / "picks_ledger.parquet"

def load_picks_history(path: Path = LEDGER_PATH) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()

def save_pick(pick: dict, path: Path = LEDGER_PATH) -> pd.DataFrame:
    history = load_picks_history(path); record = pd.DataFrame([pick]); result = pd.concat([history, record], ignore_index=True); path.parent.mkdir(exist_ok=True); result.to_parquet(path, index=False); return result

def settlement_report(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty: return history
    data=history.copy(); data["date"]=pd.to_datetime(data["date"], errors="coerce"); data["pnl"]=pd.to_numeric(data.get("pnl", 0), errors="coerce").fillna(0); data["stake"]=pd.to_numeric(data.get("stake", 1), errors="coerce").fillna(1)
    data=data.sort_values("date"); data["cumulative_pnl"]=data.pnl.cumsum(); data["drawdown"]=data.cumulative_pnl-data.cumulative_pnl.cummax(); data["clv"] = pd.to_numeric(data.get("closing_novig_prob", float("nan")),errors="coerce")-pd.to_numeric(data.get("posted_novig_prob",float("nan")),errors="coerce"); return data

def roi_summary(history: pd.DataFrame) -> dict:
    data=settlement_report(history)
    if data.empty:return {"bets":0,"roi":None,"clv":None,"max_drawdown":None}
    return {"bets":len(data),"roi":float(data.pnl.sum()/data.stake.sum()) if data.stake.sum() else None,"clv":float(data.clv.mean()) if data.clv.notna().any() else None,"max_drawdown":float(data.drawdown.min())}
