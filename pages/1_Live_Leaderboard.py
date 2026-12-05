"""Live leaderboard and cut-line monitor."""
from __future__ import annotations
import streamlit as st
import pandas as pd
from pathlib import Path
from live.tournament_tracker import get_active_event_ids, get_leaderboard
from footer import add_betting_oracle_footer

st.set_page_config(page_title="Live Leaderboard | Fairway Oracle", page_icon="⛳", layout="wide")
st.title("⛳ Live Leaderboard")
events=get_active_event_ids(); active=[e for e in events if e.get("active")]
if not active: st.info("No active PGA Tour event is currently reported by ESPN.")
else:
    labels={f"{e['name']} ({e['id']})":e["id"] for e in active}; event_id=st.selectbox("Event", list(labels)); scores=get_leaderboard(labels[event_id])
    if scores.empty: st.warning("The event has no published leaderboard yet.")
    else:
        st.dataframe(scores, hide_index=True, height=600)
        numeric=pd.to_numeric(scores.total_score.astype(str).str.replace("E","0").str.replace("+","",regex=False),errors="coerce")
        if numeric.notna().any(): st.metric("Indicative cut-line score", f"{numeric.quantile(.52):.0f}")
    trajectory_path = Path(__file__).resolve().parent.parent / "data_files" / "live_trajectories" / f"{labels[event_id]}.parquet"
    if trajectory_path.exists():
        trajectory = pd.read_parquet(trajectory_path)
        st.subheader("Win-probability trajectory")
        try:
            import plotly.express as px
            st.plotly_chart(px.line(trajectory, x="captured_at", y="live_win_probability", color="name"))
        except ImportError:
            st.dataframe(trajectory, hide_index=True)
st.caption("Live data can be delayed. Withdrawals, suspensions, and incomplete rounds are shown as data-quality risks rather than scored as poor play.")
add_betting_oracle_footer()
