"""Accuracy, CLV, OWGR, futures, and major-season tracking."""
from __future__ import annotations
from pathlib import Path
import streamlit as st
import pandas as pd
from utils.performance import load_picks_history, roi_summary, settlement_report
from utils.futures import FUTURES_PATH
from utils.betting_tools import optimize_golf_lineup, project_dk_points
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
st.subheader("DFS lineup builder")
st.caption("Captain costs and scores 1.5x; six golfers under $50,000.")
salaries_path=ROOT / "data_files" / "dk_salaries.csv"
uploaded=st.file_uploader("Salaries CSV (name, salary[, proj_dk_pts or win_probability])",type="csv",key="dfs_salaries")
pool=pd.read_csv(uploaded) if uploaded is not None else (pd.read_csv(salaries_path) if salaries_path.exists() else None)
if pool is None:
    st.info("Upload a salary CSV to build a lineup. Without a proj_dk_pts column, points are projected from win probability.")
else:
    if "proj_dk_pts" not in pool and "win_probability" in pool:
        pool=pool.assign(proj_dk_pts=project_dk_points(pool["win_probability"]))
    if {"name","salary","proj_dk_pts"} <= set(pool.columns):
        use_captain=st.checkbox("Use a 1.5x captain",value=True,key="dfs_captain")
        try:
            lineup=optimize_golf_lineup(pool,captain=use_captain)
            st.dataframe(lineup[["slot","name","salary","salary_used","proj_dk_pts","points_used"]],hide_index=True)
            left,right=st.columns(2); left.metric("Salary used",f"${lineup['salary_used'].sum():,.0f}"); right.metric("Projected points",f"{lineup['points_used'].sum():.1f}")
        except ValueError as exc:
            st.error(f"Could not build a lineup: {exc}")
    else:
        st.info("CSV needs name, salary and either proj_dk_pts or win_probability.")
add_betting_oracle_footer()
