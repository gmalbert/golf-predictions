"""Streamlit surfaces for the documented tournament, player, betting and audit tools."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def render_intelligence_hub(st, tournament: str | None, predictions: pd.DataFrame | None) -> None:
    """Render optional tools without requiring live feeds or paid API keys."""
    from utils.betting_tools import each_way_expected_value, find_longshot_value, h2h_win_probability, pick6_recommendation
    from utils.course_fit import rank_field_by_course_fit
    from utils.data_coverage import coverage_report
    from utils.performance import load_picks_history, roi_summary, settlement_report
    from utils.tournament_hub import load_course_metadata, tournament_overview
    from utils.tournament_weather import fetch_tournament_weather, wave_scenarios

    data = predictions.copy() if isinstance(predictions, pd.DataFrame) else pd.DataFrame()
    st.markdown("---")
    st.subheader("⛳ Tournament Intelligence")
    hub, profiles, props, audit = st.tabs(["This Week", "Player & Course", "Betting Tools", "Performance"])
    with hub:
        st.caption("Forecasts and active-field recommendations are intentionally separated from historical results.")
        if data.empty:
            st.info("Choose a tournament with generated predictions to populate the tournament hub.")
        else:
            player_col = "name" if "name" in data else "player"
            active = data[~data.get("withdrawn", pd.Series(False, index=data.index)).fillna(False)]
            a, b, c = st.columns(3); a.metric("Active field", len(active)); b.metric("Top pick", str(active.iloc[0][player_col]) if not active.empty else "—"); c.metric("Field probability", f"{active.get('win_probability', pd.Series(dtype=float)).sum():.1%}")
            st.dataframe(active.head(50), hide_index=True, height=360)
            coverage = coverage_report(active.rename(columns={"name": "player"}))
            st.caption(f"Data coverage: {coverage['coverage']:.0%} — {coverage['status']}")
            historical_path = Path(__file__).resolve().parent.parent / "data_files" / "espn_with_extended_features.parquet"
            if historical_path.exists():
                overview = tournament_overview(pd.read_parquet(historical_path), tournament or "", load_course_metadata())
                info_left, info_right = st.columns(2)
                with info_left:
                    st.caption(f"Course: {overview.get('course') or 'not cataloged'}")
                    st.caption(f"Purse: {overview.get('purse') or 'not cataloged'}")
                with info_right:
                    winners = overview.get("recent_winners")
                    if isinstance(winners, pd.DataFrame) and not winners.empty:
                        st.caption("Recent winners")
                        st.dataframe(winners[[c for c in ["year", "name", "tournament_rank"] if c in winners]], hide_index=True, height=180)
        if st.button("Load weather-wave scenarios", key="load_weather_scenarios"):
            forecast = fetch_tournament_weather(tournament or "", [str(pd.Timestamp.utcnow().date() + pd.Timedelta(days=i)) for i in range(4)])
            st.dataframe(wave_scenarios(forecast), hide_index=True)
        st.caption("Weather data uses forecast scenarios rather than one daily average; unavailable forecasts are marked as fallbacks.")
    with profiles:
        course = st.text_input("Course name for fit analysis", value="Augusta National", key="course_fit_name")
        if not data.empty:
            renamed = data.rename(columns={"name":"player"}) if "name" in data else data
            sg_columns = {"sg_ott", "sg_app", "sg_arg", "sg_putt"}
            if sg_columns.issubset(renamed.columns):
                fitted = rank_field_by_course_fit(renamed, course)
                st.dataframe(fitted[[c for c in ["player", "course_fit", "sg_ott", "sg_app", "sg_arg", "sg_putt"] if c in fitted]].head(30), hide_index=True)
            else:
                st.info("SG component data is not available for this field yet. Run the DataGolf ingestion to enable the fit decomposition.")
        st.caption("Player cards, career history, OWGR, and major data flow from the selected feature dataset when present.")
    with props:
        left, right = st.columns(2)
        with left:
            st.markdown("**Each-way calculator**")
            win = st.number_input("Win probability", 0.0, 1.0, .05, .005, key="ew_win"); top5 = st.number_input("Top-5 probability", win, 1.0, max(win, .20), .005, key="ew_top5"); decimal = st.number_input("Decimal win odds", 1.01, 1001.0, 21.0, .1, key="ew_odds")
            st.json(each_way_expected_value(win, top5, decimal))
        with right:
            st.markdown("**DK Pick 6 probability**")
            mean = st.number_input("Projected stat mean", value=4.0, key="p6_mean"); std = st.number_input("Projected standard deviation", min_value=.1, value=1.2, key="p6_std"); line = st.number_input("DK line", value=3.5, key="p6_line")
            st.json(pick6_recommendation(line, mean, std))
        if not data.empty and "dk_odds" in data:
            st.markdown("**60/1+ value candidates**")
            try: st.dataframe(find_longshot_value(data).head(20), hide_index=True)
            except (KeyError, TypeError): st.info("Long-shot odds are unavailable for this field.")
        if not data.empty:
            choices = (data["name"] if "name" in data else data["player"]).dropna().astype(str).tolist()
            if len(choices) >= 2:
                a, b = st.selectbox("Matchup player A", choices, key="h2h_a"), st.selectbox("Matchup player B", choices, index=1, key="h2h_b")
                sg = data.rename(columns={"name":"player"}) if "name" in data else data
                if {"sg_ott", "sg_app", "sg_arg", "sg_putt"}.issubset(sg): st.json(h2h_win_probability(a, b, sg, course))
    with audit:
        history = settlement_report(load_picks_history())
        summary = roi_summary(history)
        x, y, z, q = st.columns(4); x.metric("Settled/paper picks", summary["bets"]); y.metric("ROI", "—" if summary["roi"] is None else f"{summary['roi']:.1%}"); z.metric("Mean CLV", "—" if summary["clv"] is None else f"{summary['clv']:.2%}"); q.metric("Max drawdown", "—" if summary["max_drawdown"] is None else f"{summary['max_drawdown']:.2f}u")
        if history.empty: st.info("No timestamped pick ledger yet. The release gate remains paper-only until closing prices and settlement are recorded.")
        else: st.dataframe(history.tail(100), hide_index=True, height=320)
        st.caption("Release gate: two forward seasons, 500+ priced selections, positive CLV and net ROI, stable calibration, and explicit dead-heat/withdrawal settlement.")
