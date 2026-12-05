"""Leakage-safe exponentially weighted recent-form features."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_form_momentum(player: str, results: pd.DataFrame, n: int = 5) -> dict:
    recent = results[results["player"].eq(player)].sort_values("event_date", ascending=False).head(n).copy()
    if recent.empty:
        return {"form_momentum": 0.0, "form_cuts_made": 0, "avg_finish_l5": None}
    finish = pd.to_numeric(recent["finish_position"], errors="coerce")
    score = np.maximum(0, (70 - finish.fillna(999)) / 70)
    weights = np.exp(-.3 * np.arange(len(recent))); weights /= weights.sum()
    return {"form_momentum": round(float(np.average(score, weights=weights)), 3), "form_cuts_made": int((finish <= 70).sum()), "avg_finish_l5": float(finish.mean()) if finish.notna().any() else None}
