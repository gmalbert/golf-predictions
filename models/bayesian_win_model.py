"""Optional Bayesian hierarchical win model. PyMC is required only to train it.

Install the extra with: pip install -r requirements-optional.txt
"""
from __future__ import annotations
import pandas as pd

def train_bayesian_model(df: pd.DataFrame, draws: int = 1000, tune: int = 500) -> dict:
    try:
        import pymc as pm
    except ImportError as exc:
        raise RuntimeError("Install optional dependency pymc to train the Bayesian model.") from exc
    data = df.copy(); players = data.player.unique(); index = {p:i for i,p in enumerate(players)}; data["player_idx"] = data.player.map(index)
    with pm.Model() as model:
        mu = pm.Normal("mu_ability", 0, 1); sigma = pm.HalfNormal("sigma_ability", 1); ability = pm.Normal("ability", mu, sigma, shape=len(players)); sg = pm.Normal("sg_coeff", 0, 2); fit = pm.Normal("course_fit_coeff", 0, 2)
        pm.Bernoulli("win", logit_p=ability[data.player_idx.values]+sg*data.sg_total.fillna(0).values+fit*data.course_fit.fillna(0).values, observed=data.won.astype(int).values)
        trace = pm.sample(draws, tune=tune, target_accept=.92, return_inferencedata=True)
    return {"trace":trace,"model":model,"players":players}
