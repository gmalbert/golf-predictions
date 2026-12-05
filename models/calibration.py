"""Tournament model Platt calibration persisted independently from the classifier."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

DEFAULT_PATH = Path(__file__).resolve().parent / "saved_models" / "winner_probability_calibrator.joblib"

def fit_platt_calibrator(raw_probabilities, outcomes, output: Path = DEFAULT_PATH) -> LogisticRegression:
    """Fit Platt scaling on a strictly later validation interval, never train rows."""
    values = np.asarray(raw_probabilities, dtype=float).reshape(-1, 1)
    y = np.asarray(outcomes, dtype=int)
    if len(np.unique(y)) < 2: raise ValueError("Calibration needs both winning and non-winning validation rows.")
    calibrator = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    calibrator.fit(values, y); output.parent.mkdir(exist_ok=True); joblib.dump(calibrator, output); return calibrator

def apply_platt_calibration(raw_probabilities, path: Path = DEFAULT_PATH) -> np.ndarray:
    values = np.asarray(raw_probabilities, dtype=float)
    if not path.exists(): return values
    return joblib.load(path).predict_proba(values.reshape(-1, 1))[:, 1]
