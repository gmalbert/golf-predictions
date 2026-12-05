"""Accuracy, CLV, OWGR, futures, and major-season tracking."""
from __future__ import annotations
from pathlib import Path
import streamlit as st
import pandas as pd
from utils.performance import load_picks_history, roi_summary, settlement_report
from utils.futures import FUTURES_PATH
from footer import add_betting_oracle_footer

try:
    import plotly.express as px
except ImportError:
    px = None

ROOT=Path(__file__).resolve().parent.parent
st.set_page_config(page_title="Performance & Futures | Fairway Oracle", page_icon="📊", layout="wide")
st.title("📊 Performance, OWGR & Futures")
history=settlement_report(load_picks_history()); summary=roi_summary(history)
a,b,c,d=st.columns(4); a.metric("Picks",summary["bets"]); b.metric("ROI","—" if summary["roi"] is None else f"{summary['roi']:.1%}"); c.metric("Mean CLV","—" if summary["clv"] is None else f"{summary['clv']:.2%}"); d.metric("Max drawdown","—" if summary["max_drawdown"] is None else f"{summary['max_drawdown']:.2f}u")
if not history.empty:
    if px is not None: st.plotly_chart(px.line(history,x="date",y="cumulative_pnl",title="Cumulative P&L"))
    st.dataframe(history,hide_index=True,height=300)
else: st.info("No settled or paper-pick ledger yet.")
st.subheader("World ranking tracker")
owgr_path=ROOT / "data_files" / "owgr_rankings.parquet"
if owgr_path.exists():
    owgr=pd.read_parquet(owgr_path); rank=next((c for c in ("rank","owgr_rank","ranking") if c in owgr),None); date=next((c for c in ("date","ranking_date","week_date") if c in owgr),None); name=next((c for c in ("player","name","player_name") if c in owgr),None)
    if rank and date and name:
        top=owgr[pd.to_numeric(owgr[rank],errors="coerce")<=50].copy(); top[date]=pd.to_datetime(top[date],errors="coerce")
        if px is not None: st.plotly_chart(px.line(top,x=date,y=rank,color=name,title="Top-50 OWGR movement").update_yaxes(autorange="reversed"))
        else: st.dataframe(top[[name, date, rank]], hide_index=True, height=300)
    else: st.caption("OWGR schema lacks a dated rank series.")
st.subheader("Futures tracker")
if FUTURES_PATH.exists():
    futures=pd.read_parquet(FUTURES_PATH)
    if px is not None: st.plotly_chart(px.line(futures,x="captured_at",y="odds",color="player",facet_row="tournament",title="Timestamped futures prices"))
    st.dataframe(futures.tail(200),hide_index=True)
else: st.info("No futures price snapshots recorded yet.")
add_betting_oracle_footer()
