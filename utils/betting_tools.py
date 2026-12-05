"""Pricing, DFS, matchup, Pick 6, exposure, and season-simulation tools."""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from utils.course_fit import compute_course_fit_score


def american_implied_probability(odds: float) -> float:
    odds = float(odds)
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def find_longshot_value(predictions: pd.DataFrame, min_odds: int = 6000) -> pd.DataFrame:
    result = predictions[pd.to_numeric(predictions.get("dk_odds"), errors="coerce") >= min_odds].copy()
    if result.empty: return result
    probability = result["win_prob"] if "win_prob" in result else result["win_probability"]
    result["market_implied"] = result["dk_odds"].apply(american_implied_probability)
    result["model_implied"] = probability
    result["edge"] = result["model_implied"] - result["market_implied"]
    result["ev"] = result["edge"] * result["dk_odds"] / 100
    return result.sort_values("ev", ascending=False)


def each_way_expected_value(win_prob: float, top5_prob: float, win_odds: float, places: int = 5, place_fraction: float = .25) -> dict:
    if not 0 <= win_prob <= top5_prob <= 1: raise ValueError("Expected 0 <= win_prob <= top5_prob <= 1.")
    place_odds = win_odds * place_fraction
    win_ev = win_prob * (win_odds - 1) - (1 - win_prob)
    place_ev = top5_prob * (place_odds - 1) - (1 - top5_prob)
    value = (win_ev + place_ev) / 2
    return {"places": places, "win_ev": round(win_ev, 4), "place_ev": round(place_ev, 4), "each_way_ev": round(value, 4), "recommendation": "BET" if value > .05 else "PASS"}


DK_GOLF_SALARY_CAP = 50_000
DK_CAPTAIN_MULTIPLIER = 1.5
DK_LINEUP_SIZE = 6


def optimize_golf_lineup(
    players: pd.DataFrame,
    captain: bool = False,
    salary_cap: int = DK_GOLF_SALARY_CAP,
    captain_multiplier: float = DK_CAPTAIN_MULTIPLIER,
) -> pd.DataFrame:
    """Solve the optimal six-golfer DK lineup with an integer program.

    An exhaustive search over C(n, 6) is intractable for a real field (a
    150-player field is ~14 billion combinations), so this uses PuLP/CBC.
    With ``captain`` the selected captain costs and scores 1.5x.
    """
    try:
        import pulp
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ImportError("Install pulp to optimize DFS lineups (pip install pulp).") from exc

    required = {"salary", "proj_dk_pts"}
    missing = required - set(players.columns)
    if missing:
        raise ValueError(f"Missing lineup columns: {sorted(missing)}")

    frame = players.copy()
    frame["salary"] = pd.to_numeric(frame["salary"], errors="coerce")
    frame["proj_dk_pts"] = pd.to_numeric(frame["proj_dk_pts"], errors="coerce")
    frame = frame.dropna(subset=["salary", "proj_dk_pts"])
    if (frame["salary"] <= 0).any():
        raise ValueError("Salaries must be positive.")
    if len(frame) < DK_LINEUP_SIZE:
        raise ValueError(f"At least {DK_LINEUP_SIZE} priced players are required.")

    # Deterministic input order keeps CBC's tie-breaking stable.
    frame = frame.sort_values(["proj_dk_pts", "salary"], ascending=[False, True]).reset_index(drop=True)
    indices = list(frame.index)

    problem = pulp.LpProblem("DFS_Golf", pulp.LpMaximize)
    flex = {i: pulp.LpVariable(f"flex_{i}", cat="Binary") for i in indices}
    objective = pulp.lpSum(frame.at[i, "proj_dk_pts"] * flex[i] for i in indices)
    salary = pulp.lpSum(frame.at[i, "salary"] * flex[i] for i in indices)
    cap = {}

    if captain:
        cap = {i: pulp.LpVariable(f"cap_{i}", cat="Binary") for i in indices}
        objective += pulp.lpSum(captain_multiplier * frame.at[i, "proj_dk_pts"] * cap[i] for i in indices)
        salary += pulp.lpSum(captain_multiplier * frame.at[i, "salary"] * cap[i] for i in indices)

    problem += objective
    problem += salary <= salary_cap

    if captain:
        problem += pulp.lpSum(cap.values()) == 1
        problem += pulp.lpSum(flex.values()) == DK_LINEUP_SIZE - 1
        for i in indices:
            problem += cap[i] + flex[i] <= 1
    else:
        problem += pulp.lpSum(flex.values()) == DK_LINEUP_SIZE

    problem.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[problem.status] != "Optimal":
        raise ValueError("No lineup fits the salary cap.")

    selected = sorted(
        (i, "FLEX") for i in indices if pulp.value(flex[i]) > 0.5
    )
    if captain:
        selected += [(i, "Captain") for i in indices if pulp.value(cap[i]) > 0.5]

    rows = []
    for i, slot in selected:
        row = frame.loc[i].copy()
        multiplier = captain_multiplier if slot == "Captain" else 1.0
        row["slot"] = slot
        row["salary_used"] = float(row["salary"]) * multiplier
        row["points_used"] = float(row["proj_dk_pts"]) * multiplier
        rows.append(row)

    return pd.DataFrame(rows).sort_values("points_used", ascending=False).reset_index(drop=True)


def project_dk_points(win_probability, base: float = 45.0, spread: float = 45.0) -> np.ndarray:
    """Heuristic DK points projection from field win probabilities.

    Maps each golfer's share of the top field probability onto
    ``[base, base + spread]``. This is a documented placeholder until a
    birdie/par scoring model exists; callers may supply ``proj_dk_pts``
    directly to :func:`optimize_golf_lineup` instead.
    """
    from utils.probability import normalize_within_field

    probabilities = normalize_within_field(win_probability)
    peak = probabilities.max() if len(probabilities) else 0.0
    share = probabilities / peak if peak > 0 else probabilities
    return base + spread * np.sqrt(np.clip(share, 0.0, 1.0))


FEDEX_POINTS = {1: 500, 2: 300, 3: 190, 4: 135, 5: 110, 6: 95, 7: 80, 8: 70, 9: 65, 10: 60}
def simulate_fedex_season(current_standings: pd.DataFrame, remaining_events: list[dict], win_probs_fn, n_sim: int = 5000, rng_seed: int = 42) -> pd.DataFrame:
    players = current_standings.player.tolist(); base = current_standings.set_index("player").fedex_pts.to_dict(); counts = defaultdict(int); rng = np.random.default_rng(rng_seed)
    for _ in range(n_sim):
        points = base.copy()
        for event in remaining_events:
            probabilities = np.asarray(win_probs_fn(event["tournament"], players), dtype=float); probabilities /= probabilities.sum()
            for place, player in enumerate(rng.choice(players, size=min(10, len(players)), replace=False, p=probabilities), 1): points[player] = points.get(player, 0) + FEDEX_POINTS.get(place, 0)
        for player in sorted(points, key=points.get, reverse=True)[:70]: counts[player] += 1
    return pd.DataFrame({"player": players, "playoff_pct": [counts[p] / n_sim for p in players]}).sort_values("playoff_pct", ascending=False)


def h2h_win_probability(player_a: str, player_b: str, sg_df: pd.DataFrame, course: str) -> dict:
    def row(player):
        matches = sg_df[sg_df.player.eq(player)]
        return matches.iloc[0].to_dict() if not matches.empty else {}
    a, b = row(player_a), row(player_b); a_fit, b_fit = compute_course_fit_score(a, course), compute_course_fit_score(b, course)
    diff = .6 * (float(a.get("sg_total", 0) or 0) - float(b.get("sg_total", 0) or 0)) + .4 * (a_fit - b_fit); p = 1 / (1 + np.exp(-2 * diff))
    return {"player_a": player_a, "player_b": player_b, "p_a_wins": round(float(p), 4), "p_b_wins": round(float(1-p), 4), "a_course_fit": a_fit, "b_course_fit": b_fit, "recommendation": player_a if p > .52 else player_b if p < .48 else "PASS"}


def pick6_recommendation(line: float, projected_mean: float, projected_std: float) -> dict:
    """Normal approximation for pre-round stat props; explicitly returns no-bet middle."""
    z = (line - projected_mean) / max(projected_std, .1); over = .5 * math.erfc(z / math.sqrt(2))
    recommendation = "OVER" if over >= .60 else "UNDER" if over <= .40 else "PASS"
    return {"line": line, "over_probability": round(over, 4), "under_probability": round(1-over, 4), "recommendation": recommendation}


def correlated_exposure(bets: pd.DataFrame, exposure_cap: float = .05) -> pd.DataFrame:
    """Cap combined stake per golfer, preventing correlated outright/top-N overexposure."""
    data = bets.copy(); data["recommended_stake"] = pd.to_numeric(data["recommended_stake"], errors="coerce").fillna(0)
    group = data.groupby("player")["recommended_stake"].transform("sum"); data["capped_stake"] = data["recommended_stake"] * np.minimum(1, exposure_cap / group.replace(0, np.inf)); return data
