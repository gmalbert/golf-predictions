"""Probability, calibration, and settlement helpers shared by models and UI."""
from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_within_field(probabilities: pd.Series | np.ndarray) -> np.ndarray:
    """Return non-negative probabilities that sum to one for a tournament field."""
    values = np.asarray(probabilities, dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.clip(values, 0.0, None)
    total = values.sum()
    return values / total if total > 0 else np.full(len(values), 1 / max(len(values), 1))


def calibrate_and_normalize(
    probabilities: pd.Series | np.ndarray,
    calibrator=None,
) -> np.ndarray:
    """Apply an optional sklearn calibrator then enforce coherent field probabilities."""
    values = np.asarray(probabilities, dtype=float)
    if calibrator is not None:
        values = calibrator.predict_proba(values.reshape(-1, 1))[:, 1]
    return normalize_within_field(values)


def tournament_metrics(df: pd.DataFrame, probability_col: str = "pred_prob", winner_col: str = "won") -> dict:
    """Metrics appropriate to one-winner (including dead-heat) tournament fields."""
    p = normalize_within_field(df[probability_col])
    y = pd.to_numeric(df[winner_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    # Dead heats have a fractional win share, avoiding duplicated full winner labels.
    if y.sum() > 0:
        y = y / y.sum()
    eps = 1e-12
    field_log_loss = float(-(y * np.log(np.clip(p, eps, 1))).sum())
    return {
        "field_log_loss": field_log_loss,
        "brier": float(np.mean((p - (y > 0).astype(float)) ** 2)),
        "top5_capture": bool(y[np.argsort(p)[-5:]].sum() > 0),
        "top10_capture": bool(y[np.argsort(p)[-10:]].sum() > 0),
    }


def odds_band_calibration(df: pd.DataFrame, probability_col: str = "pred_prob", winner_col: str = "won") -> pd.DataFrame:
    """Reliability table for reporting calibration by model-probability band."""
    data = df[[probability_col, winner_col]].copy().dropna()
    data["band"] = pd.cut(data[probability_col], [0, .005, .01, .02, .05, .10, 1], include_lowest=True)
    return data.groupby("band", observed=False).agg(
        selections=(winner_col, "size"), predicted=(probability_col, "mean"), observed=(winner_col, "mean")
    ).reset_index()
