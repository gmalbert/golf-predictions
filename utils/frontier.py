"""Hole-level distribution, weather-wave, and competing-risk primitives.

These functions deliberately expose uncertainty and no-bet conditions instead
of converting unavailable feeds into invented precision.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SG_KEYS = ("sg_ott", "sg_app", "sg_arg", "sg_putt")

def expected_hole_score(player_state: dict, hole_weights: dict, wind_mph: float = 0., wind_angle_alignment: float = 0., rain_mm: float = 0., firmness: float = 0., setup: float = 0.) -> float:
    skill = sum(float(player_state.get(key, 0.) or 0.) * float(hole_weights.get(key, 0.) or 0.) for key in SG_KEYS)
    wind = max(wind_mph - 8, 0) * .012 * (1 + abs(wind_angle_alignment))
    lie_weather = rain_mm * .006 - firmness * .015
    return float(setup - skill + wind + lie_weather)

def simulate_hole_scores(player_states: pd.DataFrame, hole_weights: list[dict], weather: dict | None = None, simulations: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Correlated player-skill draws yield coherent win/top-N distributions."""
    if player_states.empty or not hole_weights:
        return pd.DataFrame(columns=["player", "mean_score", "win_probability", "top5_probability", "top10_probability"])
    rng = np.random.default_rng(seed); weather = weather or {}; players = player_states.copy(); names = players["player"].astype(str).to_numpy()
    latent = rng.normal(0, .22, simulations)[:, None]  # shared event/setup shock
    totals = np.zeros((simulations, len(players)))
    for weights in hole_weights:
        means = np.array([expected_hole_score(row, weights, **weather) for row in players.to_dict("records")])
        totals += means + latent + rng.normal(0, .55, totals.shape)
    order = np.argsort(totals, axis=1); ranks = np.empty_like(order); ranks[np.arange(simulations)[:, None], order] = np.arange(len(players))
    return pd.DataFrame({"player": names, "mean_score": totals.mean(axis=0), "win_probability": (ranks == 0).mean(axis=0), "top5_probability": (ranks < 5).mean(axis=0), "top10_probability": (ranks < 10).mean(axis=0)}).sort_values("win_probability", ascending=False)

def competing_risk_status(withdrawal_probability: float | None, coverage: float, max_withdrawal_risk: float = .08, min_coverage: float = .8) -> str:
    """Return a deliberate no-bet status when risk/coverage makes a price invalid."""
    if coverage < min_coverage: return "NO_BET: insufficient data coverage"
    if withdrawal_probability is None: return "NO_BET: withdrawal risk unavailable"
    if withdrawal_probability > max_withdrawal_risk: return "NO_BET: withdrawal risk elevated"
    return "ELIGIBLE"

def crps_ensemble(samples: np.ndarray, observation: float) -> float:
    """CRPS for a univariate ensemble forecast, for distribution validation."""
    values = np.asarray(samples, dtype=float)
    if values.size == 0: return float("nan")
    first = np.mean(np.abs(values - observation)); second = .5 * np.mean(np.abs(values[:, None] - values[None, :]))
    return float(first - second)
