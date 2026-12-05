# Golf Predictions (Fairway Oracle) — 12-Month Feature Roadmap

> **Status (2026):** the front end is now a static React site under `web/` hosted on Cloudflare Pages. Streamlit snippets in this historical roadmap are superseded.

> Generated: 2026-07-31 | Horizon: August 2026 – July 2027

---

## Executive Summary

This roadmap expands Fairway Oracle from a tournament-winner model into a
comprehensive golf analytics platform with strokes-gained deep dives, course
DNA matching, in-round live leaderboard intelligence, and DraftKings DFS
lineup optimization.

---

## Q1 (Aug–Oct 2026) — Strokes Gained Foundation

### Feature 1 — Strokes Gained from DataGolf API

Integrate DataGolf's historical and current strokes-gained data across all
four categories (SG:OTT, SG:APP, SG:ARG, SG:PUTT) as the primary model features.

```python
# scrapers/datagolf_sg.py
import requests, pandas as pd, os
from pathlib import Path

DG_BASE = "https://feeds.datagolf.com"
DATA_DIR = Path("data_files")

def fetch_tour_stats(tour: str = "pga", event_id: str = "current") -> pd.DataFrame:
    """Fetch current SG stats for all players on tour."""
    resp = requests.get(
        f"{DG_BASE}/preds/player-skill-decomp",
        params={"tour": tour, "event_id": event_id,
                "key": os.environ["DATAGOLF_API_KEY"]},
        timeout=15,
    )
    data = resp.json().get("players", [])
    rows = [
        {
            "player": p["player_name"],
            "sg_ott": p.get("sg_ott", 0),
            "sg_app": p.get("sg_app", 0),
            "sg_arg": p.get("sg_arg", 0),
            "sg_putt": p.get("sg_putt", 0),
            "sg_total": p.get("sg_total", 0),
            "owgr": p.get("owgr", 999),
        }
        for p in data
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(DATA_DIR / f"sg_stats_{tour}_{event_id}.parquet", index=False)
    return df

def build_rolling_sg_features(sg_history: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """Compute rolling weighted SG averages (more recent = higher weight)."""
    sg_history = sg_history.sort_values(["player", "event_date"])
    weights = pd.Series(range(1, window + 1)) / sum(range(1, window + 1))
    for col in ["sg_ott", "sg_app", "sg_arg", "sg_putt"]:
        sg_history[f"{col}_r{window}"] = (
            sg_history.groupby("player")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=3)
                       .apply(lambda v: np.average(v, weights=weights[:len(v)]), raw=True))
        )
    return sg_history
```

### Feature 2 — Course Fit Score (SG vs Course Demands)

Each course demands specific SG categories. Augusta favors long drivers;
Bay Hill demands SG:APP. Build a course-fit score for every player.

```python
# utils/course_fit.py
import pandas as pd

# Weights represent how much each SG component matters at each course
COURSE_WEIGHTS = {
    "Augusta National": {"sg_ott": 0.30, "sg_app": 0.40, "sg_arg": 0.15, "sg_putt": 0.15},
    "Pebble Beach": {"sg_ott": 0.20, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.25},
    "Muirfield": {"sg_ott": 0.25, "sg_app": 0.40, "sg_arg": 0.20, "sg_putt": 0.15},
    "Carnoustie": {"sg_ott": 0.30, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.15},
    "Torrey Pines (South)": {"sg_ott": 0.25, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.20},
}
DEFAULT_WEIGHTS = {"sg_ott": 0.25, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.20}

def compute_course_fit_score(player_sg: dict, course: str) -> float:
    """Return weighted SG total specific to course profile."""
    weights = COURSE_WEIGHTS.get(course, DEFAULT_WEIGHTS)
    score = sum(player_sg.get(sg, 0) * w for sg, w in weights.items())
    return round(score, 3)

def rank_field_by_course_fit(players: pd.DataFrame, course: str) -> pd.DataFrame:
    """Rank all players in field by course fit score."""
    players = players.copy()
    players["course_fit"] = players.apply(
        lambda r: compute_course_fit_score(r.to_dict(), course), axis=1
    )
    return players.sort_values("course_fit", ascending=False)
```

### Feature 3 — Recent Form Momentum (Last 5 Tournaments)

Build a form momentum metric: weighted average finish position over last 5
events (most recent = highest weight), adjusted for field strength.

```python
# utils/form_momentum.py
import pandas as pd, numpy as np

def compute_form_momentum(
    player: str, results: pd.DataFrame, n: int = 5
) -> dict:
    recent = (
        results[results["player"] == player]
        .sort_values("event_date", ascending=False)
        .head(n)
    )
    if recent.empty:
        return {"form_momentum": 0.0, "form_cuts_made": 0}

    # Position weighted: 1st place = 1.00, cut = 0.0
    recent = recent.copy()
    recent["finish_score"] = recent["finish_position"].apply(
        lambda p: max(0, (70 - p) / 70) if pd.notna(p) and p <= 70 else 0
    )
    # Recency weights
    weights = np.exp(-0.3 * np.arange(len(recent)))
    weights /= weights.sum()
    momentum = float(np.average(recent["finish_score"].values, weights=weights))
    cuts_made = (recent["finish_position"] <= 70).sum()
    return {
        "form_momentum": round(momentum, 3),
        "form_cuts_made": int(cuts_made),
        "avg_finish_l5": recent["finish_position"].mean(),
    }
```

### Feature 4 — Weather Adjustment for Scoring

Integrate weather forecasts (wind speed, direction, temperature) for
tournament days. Adjust expected scoring average and model probabilities.

```python
# utils/tournament_weather.py
import openmeteo_requests, requests_cache
import numpy as np, pandas as pd

TOURNAMENT_COORDS = {
    "Augusta National": (33.5021, -82.0197),
    "St Andrews (Old Course)": (56.3430, -2.8037),
    "Pebble Beach": (36.5680, -121.9488),
    "TPC Sawgrass": (30.2003, -81.3974),
    "Bethpage Black": (40.7535, -73.4566),
}

def fetch_tournament_weather(course: str, dates: list[str]) -> pd.DataFrame:
    lat, lon = TOURNAMENT_COORDS.get(course, (33.5, -82.0))
    session = requests_cache.CachedSession(".golf_weather", expire_after=3600)
    om = openmeteo_requests.Client(session=session)
    rows = []
    for date in dates:
        params = {
            "latitude": lat, "longitude": lon,
            "daily": ["precipitation_sum", "windspeed_10m_max",
                       "temperature_2m_max", "windgusts_10m_max"],
            "start_date": date, "end_date": date,
        }
        try:
            resp = om.weather_api("https://api.open-meteo.com/v1/forecast", params=params)[0]
            d = resp.Daily()
            rows.append({
                "date": date,
                "wind_mph": d.Variables(0).ValuesAsNumpy()[0] * 0.621,
                "precip_mm": d.Variables(1).ValuesAsNumpy()[0],
                "temp_f": d.Variables(2).ValuesAsNumpy()[0] * 9/5 + 32,
                "gusts_mph": d.Variables(3).ValuesAsNumpy()[0] * 0.621,
            })
        except Exception:
            rows.append({"date": date, "wind_mph": 10, "precip_mm": 0,
                         "temp_f": 70, "gusts_mph": 15})
    return pd.DataFrame(rows)

def wind_scoring_adjustment(wind_mph: float) -> float:
    """Estimate average scoring increase per player due to wind (strokes)."""
    if wind_mph < 10:
        return 0.0
    elif wind_mph < 20:
        return (wind_mph - 10) * 0.05
    else:
        return 0.5 + (wind_mph - 20) * 0.10
```

### Feature 5 — Player Historical Tournament Record

Track each player's history at specific tournaments. Players who've
won or finished top-10 at Augusta historically are better picks.

```python
# utils/tournament_history.py
import pandas as pd

def build_tournament_history(results: pd.DataFrame) -> pd.DataFrame:
    """Per player per tournament: wins, top-5, top-10, cuts made, avg finish."""
    history = (
        results.groupby(["player", "tournament"])
        .agg(
            appearances=("year", "count"),
            wins=("finish_position", lambda x: (x == 1).sum()),
            top5=("finish_position", lambda x: (x <= 5).sum()),
            top10=("finish_position", lambda x: (x <= 10).sum()),
            cuts_made=("made_cut", "sum"),
            avg_finish=("finish_position", "mean"),
            best_finish=("finish_position", "min"),
        )
        .reset_index()
    )
    history["win_rate"] = history["wins"] / history["appearances"].clip(lower=1)
    history["top10_rate"] = history["top10"] / history["appearances"].clip(lower=1)
    return history
```

---

## Q2 (Nov 2026 – Jan 2027) — Prediction Model Enhancement

### Feature 6 — Bayesian Win Probability Model

Replace frequentist logistic regression with a Bayesian hierarchical model.
Allows uncertainty quantification and better handles small sample sizes.

```python
# models/bayesian_win_model.py
import pymc as pm
import numpy as np, pandas as pd
import arviz as az

def train_bayesian_model(df: pd.DataFrame) -> dict:
    """
    Bayesian hierarchical model for tournament win probability.
    Each player has a latent 'ability' drawn from a population distribution.
    """
    players = df["player"].unique()
    player_idx = {p: i for i, p in enumerate(players)}
    df["player_idx"] = df["player"].map(player_idx)
    n_players = len(players)

    with pm.Model() as model:
        # Hierarchical ability prior
        mu_ability = pm.Normal("mu_ability", mu=0, sigma=1)
        sigma_ability = pm.HalfNormal("sigma_ability", sigma=1)
        ability = pm.Normal("ability", mu=mu_ability, sigma=sigma_ability,
                             shape=n_players)

        # Feature weights
        sg_coeff = pm.Normal("sg_coeff", mu=0, sigma=2)
        course_fit_coeff = pm.Normal("course_fit_coeff", mu=0, sigma=2)

        # Linear predictor
        logit_p = (
            ability[df["player_idx"].values]
            + sg_coeff * df["sg_total"].values
            + course_fit_coeff * df["course_fit"].values
        )

        # Win outcome
        pm.Bernoulli("win", logit_p=logit_p, observed=df["won"].astype(int).values)

        trace = pm.sample(2000, tune=1000, target_accept=0.92, return_inferencedata=True)

    return {"trace": trace, "model": model, "players": players}
```

### Feature 7 — Long Shot Value Detector (60/1+)

Specifically model +6000 and longer shots. These have the highest
expected value if the model has any signal. Feature: SG:APP rank,
course-fit rank, and recent major performance.

```python
# utils/longshot_value.py
import pandas as pd

def find_longshot_value(
    predictions: pd.DataFrame, min_odds: int = 6000
) -> pd.DataFrame:
    """Identify longshots where model probability beats market implied probability."""
    longshots = predictions[predictions["dk_odds"] >= min_odds].copy()
    longshots["market_implied"] = 100 / (longshots["dk_odds"] + 100)
    longshots["model_implied"] = longshots["win_prob"]
    longshots["edge"] = longshots["model_implied"] - longshots["market_implied"]
    longshots["ev"] = longshots["edge"] * longshots["dk_odds"] / 100
    return longshots.sort_values("ev", ascending=False)
```

### Feature 8 — Each-Way Bet Calculator

Golf each-way markets (1/4 odds, top-5 places) offer value when model
top-10 probability significantly exceeds market implied.

```python
# utils/each_way.py
import pandas as pd

def each_way_expected_value(
    win_prob: float, top5_prob: float, win_odds: float,
    places: int = 5, place_fraction: float = 0.25,
) -> dict:
    """
    Compute EV for each-way bet (win + place).
    place_fraction: fraction of win odds paid for placed (usually 1/4).
    """
    place_odds = win_odds * place_fraction
    win_ev = win_prob * (win_odds - 1) - (1 - win_prob)  # -1 for the win part
    place_ev = top5_prob * (place_odds - 1) - (1 - top5_prob)

    each_way_ev = (win_ev + place_ev) / 2  # 2 bets (one win, one place)
    return {
        "win_ev": round(win_ev, 4),
        "place_ev": round(place_ev, 4),
        "each_way_ev": round(each_way_ev, 4),
        "recommendation": "BET" if each_way_ev > 0.05 else "PASS",
    }
```

### Feature 9 — DraftKings DFS Lineup Optimizer

Build an optimal 6-player DFS golf lineup using PuLP optimization.
Maximize projected DK points within salary cap. Handle captain multiplier.

```python
# utils/dfs_golf_optimizer.py
import pulp, pandas as pd

DK_GOLF_SALARY_CAP = 50_000

def optimize_golf_lineup(players: pd.DataFrame, captain: bool = True) -> pd.DataFrame:
    """
    players: [name, salary, proj_dk_pts, model_win_prob]
    Returns optimal 6-player lineup (1 captain + 5 flex if captain=True).
    """
    prob = pulp.LpProblem("DFS_Golf", pulp.LpMaximize)

    if captain:
        # Captain: 1.5x points, 1.5x salary
        cap_vars = {i: pulp.LpVariable(f"cap_{i}", cat="Binary")
                     for i in players.index}
        flex_vars = {i: pulp.LpVariable(f"flex_{i}", cat="Binary")
                      for i in players.index}

        # Objective: maximize points
        prob += (
            pulp.lpSum(players.loc[i, "proj_dk_pts"] * 1.5 * cap_vars[i]
                        for i in players.index) +
            pulp.lpSum(players.loc[i, "proj_dk_pts"] * flex_vars[i]
                        for i in players.index)
        )
        # Salary cap
        prob += (
            pulp.lpSum(players.loc[i, "salary"] * 1.5 * cap_vars[i]
                        for i in players.index) +
            pulp.lpSum(players.loc[i, "salary"] * flex_vars[i]
                        for i in players.index)
        ) <= DK_GOLF_SALARY_CAP
        # 1 captain
        prob += pulp.lpSum(cap_vars.values()) == 1
        # 5 flex
        prob += pulp.lpSum(flex_vars.values()) == 5
        # Same player can't be captain and flex
        for i in players.index:
            prob += cap_vars[i] + flex_vars[i] <= 1

        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        caps = [i for i, v in cap_vars.items() if pulp.value(v) == 1]
        flexes = [i for i, v in flex_vars.items() if pulp.value(v) == 1]
        result = pd.concat([players.loc[caps].assign(slot="Captain"),
                              players.loc[flexes].assign(slot="FLEX")])
    else:
        p_vars = {i: pulp.LpVariable(f"p_{i}", cat="Binary") for i in players.index}
        prob += pulp.lpSum(players.loc[i, "proj_dk_pts"] * p_vars[i] for i in players.index)
        prob += pulp.lpSum(players.loc[i, "salary"] * p_vars[i] for i in players.index) <= DK_GOLF_SALARY_CAP
        prob += pulp.lpSum(p_vars.values()) == 6
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        selected = [i for i, v in p_vars.items() if pulp.value(v) == 1]
        result = players.loc[selected]

    return result
```

### Feature 10 — FedEx Cup Points Predictor

Model remaining FedEx Cup points scenarios. Predict final FedEx Cup
standings and playoff qualification chances.

```python
# utils/fedex_cup.py
import pandas as pd, numpy as np
from collections import defaultdict

FEDEX_POINTS = {1: 500, 2: 300, 3: 190, 4: 135, 5: 110,
                 6: 95, 7: 80, 8: 70, 9: 65, 10: 60}

def simulate_fedex_season(
    current_standings: pd.DataFrame,
    remaining_events: list[dict],
    win_probs_fn,
    n_sim: int = 5_000,
) -> pd.DataFrame:
    """Simulate remaining FedEx Cup season."""
    players = current_standings["player"].tolist()
    playoff_counts = defaultdict(int)

    for _ in range(n_sim):
        pts = current_standings.set_index("player")["fedex_pts"].to_dict()
        for event in remaining_events:
            probs = win_probs_fn(event["tournament"], players)
            for pos, player in enumerate(np.random.choice(players, p=probs, size=min(10, len(players)),
                                                            replace=False), 1):
                pts[player] = pts.get(player, 0) + FEDEX_POINTS.get(pos, 0)

        sorted_pts = sorted(pts, key=pts.get, reverse=True)
        for player in sorted_pts[:70]:  # Top 70 make playoffs
            playoff_counts[player] += 1

    return pd.DataFrame([
        {"player": p, "playoff_pct": playoff_counts[p] / n_sim}
        for p in players
    ]).sort_values("playoff_pct", ascending=False)
```

---

## Q3 (Feb–Apr 2027) — Live Tournament Dashboard

### Feature 11 — Live Leaderboard with Win Probability Updates

Real-time leaderboard pulling ESPN API every 60 seconds. Display
win probability updates per player as the round progresses.

```python
# pages/live_leaderboard.py
import streamlit as st, requests, pandas as pd, time

ESPN_GOLF_API = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"

def fetch_live_scores() -> pd.DataFrame:
    resp = requests.get(ESPN_GOLF_API, timeout=10)
    data = resp.json()
    rows = []
    for event in data.get("events", []):
        for comp in event.get("competitions", []):
            for comp_row in comp.get("competitors", []):
                rows.append({
                    "player": comp_row["athlete"]["displayName"],
                    "position": comp_row.get("status", {}).get("position", {}).get("id", "—"),
                    "score": comp_row.get("score", "—"),
                    "today": comp_row.get("linescores", [{}])[-1].get("value", "—"),
                    "thru": comp_row.get("status", {}).get("thru", "—"),
                })
    return pd.DataFrame(rows)

def render_live_leaderboard() -> None:
    st.title("🏌️ Live Leaderboard")
    placeholder = st.empty()
    while True:
        scores = fetch_live_scores()
        with placeholder.container():
            st.dataframe(scores.head(20), width="stretch")
        time.sleep(60)
        st.rerun()
```

### Feature 12 — Scoring Average by Hole Analysis

Track per-hole scoring average across field. Identify "signature holes"
where model players over/under-perform the field average.

```python
# utils/hole_analysis.py
import pandas as pd

def analyze_hole_performance(hole_scores: pd.DataFrame) -> pd.DataFrame:
    """Compute field avg and player comparison per hole."""
    field_avg = hole_scores.groupby("hole")["score"].mean().reset_index()
    field_avg.columns = ["hole", "field_avg"]

    player_avg = (
        hole_scores.groupby(["player", "hole"])["score"]
        .mean().reset_index()
        .rename(columns={"score": "player_avg"})
    )
    merged = player_avg.merge(field_avg, on="hole")
    merged["vs_field"] = merged["player_avg"] - merged["field_avg"]
    return merged.sort_values(["player", "hole"])
```

### Feature 13 — Missed Cut Probability Model

Train a binary classifier specifically for making/missing the cut.
Target: P(makes cut) given round 1-2 performance vs expected cut line.

```python
# models/cut_predictor.py
import pandas as pd, numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import joblib
from pathlib import Path

CUT_FEATURES = [
    "r1_score_to_par", "r2_score_to_par", "sg_ott_r8", "sg_app_r8",
    "sg_putt_r8", "course_fit", "field_strength", "r1_birdies",
    "r1_bogeys", "r2_birdies", "r2_bogeys",
]

def train_cut_model(df: pd.DataFrame) -> None:
    X = df[CUT_FEATURES].fillna(df[CUT_FEATURES].median())
    y = df["made_cut"].astype(int)
    model = GradientBoostingClassifier(n_estimators=400, max_depth=3, learning_rate=0.05)
    model.fit(X, y)
    joblib.dump(model, Path("models/cut_predictor.joblib"))

def predict_cut_probability(features: pd.DataFrame) -> np.ndarray:
    model = joblib.load(Path("models/cut_predictor.joblib"))
    return model.predict_proba(features[CUT_FEATURES].fillna(0))[:, 1]
```

### Feature 14 — Driver Distance vs Accuracy Trade-Off Visualizer

Visualize each player on a scatter plot of distance vs accuracy (fairways).
Identify which style fits each course's layout.

```python
# pages/player_profile.py
import streamlit as st, plotly.express as px, pandas as pd

def render_distance_accuracy_scatter(stats: pd.DataFrame, highlight: list[str] = None) -> None:
    stats = stats.copy()
    stats["is_highlighted"] = stats["player"].isin(highlight or [])
    fig = px.scatter(
        stats, x="driving_distance", y="fairways_pct",
        size="sg_total_abs", color="is_highlighted",
        color_discrete_map={True: "#E53935", False: "#BBBBBB"},
        hover_name="player",
        labels={"driving_distance": "Avg Drive (yards)", "fairways_pct": "Fairways Hit %"},
        title="Distance vs Accuracy — 2026 Season",
        template="plotly_dark",
    )
    st.plotly_chart(fig, width="stretch")
```

### Feature 15 — Head-to-Head Matchup Prediction

Given two specific players, compute head-to-head win probability for
round-by-round DraftKings matchup bets using SG and course-fit comparison.

```python
# utils/h2h_matchup.py
import pandas as pd

def h2h_win_probability(
    player_a: str, player_b: str,
    sg_df: pd.DataFrame, course: str,
) -> dict:
    """Compute P(player_a beats player_b) for DK matchup bet."""
    from utils.course_fit import compute_course_fit_score
    a = sg_df[sg_df["player"] == player_a].iloc[0].to_dict() if len(sg_df[sg_df["player"] == player_a]) > 0 else {}
    b = sg_df[sg_df["player"] == player_b].iloc[0].to_dict() if len(sg_df[sg_df["player"] == player_b]) > 0 else {}

    a_fit = compute_course_fit_score(a, course)
    b_fit = compute_course_fit_score(b, course)

    a_sg = a.get("sg_total", 0)
    b_sg = b.get("sg_total", 0)

    # Combined score: 60% SG, 40% course fit
    a_score = 0.60 * a_sg + 0.40 * a_fit
    b_score = 0.60 * b_sg + 0.40 * b_fit

    # Logistic conversion to probability
    import numpy as np
    diff = a_score - b_score
    p_a = 1 / (1 + np.exp(-2 * diff))  # sigmoid with scale 2

    return {
        "player_a": player_a, "player_b": player_b,
        "p_a_wins": round(p_a, 4), "p_b_wins": round(1 - p_a, 4),
        "a_sg": a_sg, "b_sg": b_sg,
        "a_course_fit": a_fit, "b_course_fit": b_fit,
        "recommendation": player_a if p_a > 0.52 else (player_b if p_a < 0.48 else "PASS"),
    }
```

---

## Q4 (May–Jul 2027) — Automation & Advanced Intelligence

### Feature 16 — Automated Tournament Preview Report

Generate a comprehensive tournament preview report (PDF or HTML email)
each Wednesday before a PGA Tour event. Includes top-10 model picks,
course fit rankings, weather, and DFS recommendations.

```python
# scripts/tournament_preview_report.py
import pandas as pd
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib import colors
from io import BytesIO

def generate_preview_pdf(
    tournament: str, top_picks: pd.DataFrame, dfs_lineup: pd.DataFrame
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"⛳ {tournament} — Fairway Oracle Preview", styles["Title"])]

    story.append(Paragraph("Top 10 Model Picks", styles["Heading2"]))
    pick_data = [["Player", "Win Prob", "Course Fit", "SG Total", "Odds", "Edge"]]
    for _, r in top_picks.head(10).iterrows():
        pick_data.append([
            r["player"], f"{r.get('win_prob', 0):.1%}",
            f"{r.get('course_fit', 0):+.2f}", f"{r.get('sg_total', 0):+.2f}",
            f"+{r.get('dk_odds', 0)}", f"{r.get('edge', 0):+.1%}",
        ])
    story.append(Table(pick_data, colWidths=[140, 70, 70, 70, 70, 70]))
    doc.build(story)
    return buffer.getvalue()
```

### Feature 17 — Major Championships Special Model

Train a separate model with extra features for the four Majors.
Majors have unique pressure dynamics that differ from regular tour events.

```python
# models/major_championship_model.py
import pandas as pd
from xgboost import XGBClassifier
import joblib
from pathlib import Path

MAJOR_EXTRA_FEATURES = [
    "previous_major_top10_count",
    "major_experience_count",
    "major_sg_avg",           # SG average specifically at Majors
    "ryder_cup_appearances",   # Proxy for pressure performance
    "fedex_cup_top10_rate",
    "sg_total_major_courses",  # Performance at similar course types
]

def train_major_model(df: pd.DataFrame, major_name: str) -> None:
    major_df = df[df["is_major"] == 1]
    base_features = ["sg_ott_r8", "sg_app_r8", "sg_arg_r8", "sg_putt_r8",
                      "course_fit", "form_momentum", "owgr"]
    all_features = base_features + [f for f in MAJOR_EXTRA_FEATURES if f in major_df.columns]
    X = major_df[all_features].fillna(major_df[all_features].median())
    y = (major_df["finish_position"] == 1).astype(int)
    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03)
    model.fit(X, y)
    joblib.dump(model, Path(f"models/major_{major_name.lower().replace(' ', '_')}.joblib"))
```

### Feature 18 — Betting ROI Tracker & Leaderboard

Track all historical model picks with settlement. Display rolling ROI
by tournament type, season, and player tier.

```python
# pages/performance.py
import streamlit as st, pandas as pd, plotly.express as px
from utils.data_fetcher import load_picks_history

def render_performance_page() -> None:
    df = load_picks_history()
    if df.empty:
        st.info("No picks history available.")
        return

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df["cumulative_pnl"] = df["pnl"].cumsum()

    st.title("📊 Model Performance")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total P&L", f"{df['pnl'].sum():+.2f}u")
    col2.metric("ROI", f"{df['pnl'].sum() / len(df):+.3f}u/pick")
    col3.metric("Win Rate", f"{(df['outcome'] == 'win').mean():.1%}")

    fig = px.line(df, x="date", y="cumulative_pnl",
                  title="Cumulative P&L", template="plotly_dark")
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig, width="stretch")

    by_type = (df.groupby("tournament_type").agg(
        bets=("game_id", "count"), pnl=("pnl", "sum"), win_pct=("outcome", lambda x: (x=="win").mean())
    ).reset_index())
    st.dataframe(by_type, width="stretch")
```

### Feature 19 — World Rankings Movement Alerts

Monitor OWGR each Monday after events. Alert when a player moves into
or out of the top-50 / top-100 (affects tournament field entry).

```python
# scripts/owgr_alerts.py
import pandas as pd, requests, os

def check_ranking_changes(prev_rankings: pd.DataFrame, new_rankings: pd.DataFrame) -> list[dict]:
    """Identify players who crossed key OWGR thresholds."""
    alerts = []
    merged = prev_rankings.merge(new_rankings, on="player", suffixes=("_prev", "_new"))
    THRESHOLDS = [10, 50, 100, 150]
    for _, row in merged.iterrows():
        prev, new = row["rank_prev"], row["rank_new"]
        for threshold in THRESHOLDS:
            if prev > threshold >= new:
                alerts.append({"player": row["player"], "type": f"Entered top-{threshold}",
                                "from": prev, "to": new})
            elif prev <= threshold < new:
                alerts.append({"player": row["player"], "type": f"Fell out of top-{threshold}",
                                "from": prev, "to": new})
    return alerts
```

### Feature 20 — LIV Golf Integration

Track LIV Golf players' performance and maintain separate ranking/SG
profiles. Flag LIV ineligibles for majors field membership.

```python
# utils/liv_integration.py
import pandas as pd

LIV_PLAYERS = {
    "Dustin Johnson", "Bryson DeChambeau", "Brooks Koepka",
    "Patrick Reed", "Phil Mickelson", "Cam Smith",
    "Talor Gooch", "Harold Varner III", "Charl Schwartzel",
}

def tag_liv_status(players: pd.DataFrame) -> pd.DataFrame:
    players = players.copy()
    players["is_liv"] = players["player"].isin(LIV_PLAYERS)
    players["major_eligible"] = ~players["is_liv"] | players.get("has_major_exemption", False)
    return players

def filter_eligible_field(players: pd.DataFrame, event_type: str) -> pd.DataFrame:
    if event_type in ["major", "players_championship"]:
        return players[players["major_eligible"]]
    return players
```

### Feature 21 — Putt Distance vs Make Rate Analysis

For each player, compute make rate by putt distance (5ft, 10ft, 20ft+).
Identify strong/weak putters at critical distances. Adjust scoring projections.

```python
# utils/putting_analytics.py
import pandas as pd, numpy as np

def build_putt_distance_profile(putts_df: pd.DataFrame) -> pd.DataFrame:
    """Make rate by distance bracket for each player."""
    putts_df = putts_df.copy()
    putts_df["distance_bracket"] = pd.cut(
        putts_df["putt_distance_ft"],
        bins=[0, 5, 10, 15, 20, 30, 100],
        labels=["0-5ft", "5-10ft", "10-15ft", "15-20ft", "20-30ft", "30ft+"],
    )
    profile = (
        putts_df.groupby(["player", "distance_bracket"])
        .agg(attempts=("made", "count"), makes=("made", "sum"))
        .reset_index()
    )
    profile["make_rate"] = profile["makes"] / profile["attempts"].clip(lower=1)
    # vs PGA Tour average
    tour_avg = putts_df.groupby("distance_bracket").apply(
        lambda g: g["made"].sum() / len(g)
    ).reset_index(name="tour_avg")
    profile = profile.merge(tour_avg, on="distance_bracket")
    profile["vs_tour"] = profile["make_rate"] - profile["tour_avg"]
    return profile

def estimate_putts_gained(player: str, profile: pd.DataFrame) -> float:
    """SG:PUTT estimate from make rate vs tour average."""
    player_profile = profile[profile["player"] == player]
    if player_profile.empty:
        return 0.0
    return float(player_profile["vs_tour"].mean() * 18)  # per 18 holes
```

### Feature 22 — Tournament Difficulty Adjustment

Adjust player performance based on course/field strength each week.
Players beating weaker fields should get less credit in model inputs.

```python
# utils/field_strength.py
import pandas as pd, numpy as np

def compute_field_strength(tournament_players: pd.DataFrame, owgr_df: pd.DataFrame) -> float:
    """Average OWGR of field (lower = stronger field)."""
    merged = tournament_players.merge(owgr_df, on="player", how="left")
    return float(merged["owgr"].fillna(500).mean())

def field_strength_adjustment(raw_sg: float, field_strength: float,
                               avg_field_strength: float = 100.0) -> float:
    """Adjust SG upward for strong fields, downward for weak fields."""
    adjustment = (avg_field_strength - field_strength) / avg_field_strength * 0.2
    return raw_sg + adjustment
```

---

## Timeline Summary

| Quarter | Focus | Key Deliverables |
|---------|-------|-----------------|
| Q1 Aug–Oct 2026 | SG foundation | DataGolf SG integration, course fit score, form momentum, weather adj, tournament history |
| Q2 Nov 2026–Jan 2027 | Model enhancement | Bayesian model, longshot value, each-way calculator, DFS optimizer, FedEx Cup sim |
| Q3 Feb–Apr 2027 | Live dashboard | Live leaderboard, hole analysis, cut predictor, distance/accuracy viz, H2H matchup |
| Q4 May–Jul 2027 | Automation | Preview reports, major model, ROI tracker, OWGR alerts, LIV integration, putting analytics, field strength adj |
