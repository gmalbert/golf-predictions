"""Separate makes-cut model, intentionally independent from outright predictions."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
CUT_FEATURES = ["r1_score_to_par", "r2_score_to_par", "sg_ott_r8", "sg_app_r8", "sg_putt_r8", "course_fit", "field_strength", "r1_birdies", "r1_bogeys", "r2_birdies", "r2_bogeys"]

def train_cut_model(df: pd.DataFrame, output: Path | None = None) -> GradientBoostingClassifier:
    available = [col for col in CUT_FEATURES if col in df]
    if not available or "made_cut" not in df: raise ValueError("Cut data needs made_cut and at least one documented cut feature.")
    model = GradientBoostingClassifier(n_estimators=400, max_depth=3, learning_rate=.05, random_state=42)
    model.fit(df[available].apply(pd.to_numeric, errors="coerce").fillna(0), df.made_cut.astype(int))
    joblib.dump({"model": model, "features": available}, output or ROOT / "models" / "saved_models" / "cut_predictor.joblib")
    return model

def predict_cut_probability(features: pd.DataFrame, model_path: Path | None = None) -> np.ndarray:
    saved = joblib.load(model_path or ROOT / "models" / "saved_models" / "cut_predictor.joblib")
    return saved["model"].predict_proba(features.reindex(columns=saved["features"]).fillna(0))[:, 1]
