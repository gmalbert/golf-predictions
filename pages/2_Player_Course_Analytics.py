"""Course-DNA, strokes-gained, distance/accuracy, and putting analytics."""
from __future__ import annotations
import streamlit as st
import pandas as pd
from pathlib import Path
from utils.course_fit import rank_field_by_course_fit
from footer import add_betting_oracle_footer

try:
    import plotly.express as px
except ImportError:
    px = None

st.set_page_config(page_title="Player & Course | Fairway Oracle", page_icon="🏌️", layout="wide")
st.title("🏌️ Player & Course Analytics")
path=Path(__file__).resolve().parent.parent / "data_files" / "espn_with_extended_features.parquet"
if not path.exists(): st.info("Run the extended-feature build to unlock player cards, course DNA, and SG analysis.")
else:
    data=pd.read_parquet(path); course=st.selectbox("Tournament/course", sorted(data.tournament.dropna().unique()))
    field=data[data.tournament.eq(course)].copy(); sg={"sg_off_tee_season":"sg_ott","sg_approach_season":"sg_app","sg_around_green_season":"sg_arg","sg_putting_season":"sg_putt"}
    st.subheader("Course DNA")
    dna = {"Field scoring average": pd.to_numeric(field.get("numeric_total_score", pd.Series(dtype=float)), errors="coerce").mean(), "Field size": len(field)}
    champions = field[field.get("tournament_rank", pd.Series(index=field.index)).eq(1)] if "tournament_rank" in field else pd.DataFrame()
    if not champions.empty: dna["Champion profile"] = ", ".join(champions.name.dropna().astype(str).head(3))
    st.json({key: (round(float(value), 2) if isinstance(value, (float, int)) and pd.notna(value) else value) for key, value in dna.items()})
    field=field.rename(columns={k:v for k,v in sg.items() if k in field})
    if set(sg.values()).issubset(field): st.dataframe(rank_field_by_course_fit(field.rename(columns={"name":"player"}), course)[["player","course_fit",*sg.values()]].head(50),hide_index=True)
    if {"driving_distance_season","driving_accuracy_season"}.issubset(field):
        if px is None: st.dataframe(field[["name", "driving_distance_season", "driving_accuracy_season"]], hide_index=True)
        else: st.plotly_chart(px.scatter(field,x="driving_distance_season",y="driving_accuracy_season",hover_name="name",title="Distance vs accuracy"))
    if "name" in field and not field.empty:
        player = st.selectbox("Player card", sorted(field.name.dropna().astype(str).unique()))
        card = field[field.name.eq(player)].sort_values("date", ascending=False).head(1)
        if not card.empty:
            row = card.iloc[0]; columns = [c for c in ["owgr_rank_current", "sg_total_season", "course_history_avg_score", "course_avg_finish_l5"] if c in card]
            if columns: st.dataframe(card[columns], hide_index=True)
            majors = data[(data.name.eq(player)) & data.get("is_major", pd.Series(False, index=data.index)).eq(1)]
            if not majors.empty: st.dataframe(majors[[c for c in ["year", "tournament", "tournament_rank"] if c in majors]].sort_values("year", ascending=False), hide_index=True)
st.caption("Course fit is an explanatory pre-tournament feature, not a guarantee; only prior tournament data is eligible for training.")
add_betting_oracle_footer()
