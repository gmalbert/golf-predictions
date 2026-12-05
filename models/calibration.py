"""Tournament model Platt calibration persisted independently from the classifier.

Coefficients are stored as JSON rather than a pickled estimator so the artifact
loads across Python/scikit-learn versions in CI (the classifier is likewise
loaded from XGBoost-native JSON). Platt scaling over a single input probability
is sigmoid(slope * p + intercept).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

DEFAULT_PATH = Path(__file__).resolve().parent / "saved_models" / "winner_probability_calibrator.json"


class PlattCalibrator:
    """Two-parameter monotone map from raw probabilities to calibrated ones."""

    def __init__(self, slope: float, intercept: float, metadata: dict | None = None):
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.metadata = dict(metadata or {})

    def predict_proba(self, probabilities) -> np.ndarray:
        values = np.asarray(probabilities, dtype=float)
        if values.ndim == 2:
            values = values[:, 0]
        logit = np.clip(self.slope * values + self.intercept, -60.0, 60.0)
        calibrated = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([1.0 - calibrated, calibrated])

    def save(self, output: Path = DEFAULT_PATH) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"slope": self.slope, "intercept": self.intercept, "fitted_at": datetime.now(timezone.utc).isoformat(), **self.metadata}
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return output


def load_calibrator(path: Path = DEFAULT_PATH) -> PlattCalibrator | None:
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = {key: value for key, value in payload.items() if key not in {"slope", "intercept"}}
    return PlattCalibrator(payload["slope"], payload["intercept"], metadata)


def fit_platt_calibrator(
    raw_probabilities,
    outcomes,
    output: Path = DEFAULT_PATH,
    metadata: dict | None = None,
) -> PlattCalibrator:
    """Fit Platt scaling on a strictly later validation interval, never train rows."""
    values = np.asarray(raw_probabilities, dtype=float).reshape(-1, 1)
    y = np.asarray(outcomes, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration needs both winning and non-winning validation rows.")
    # No class weighting: a calibrator must reproduce the empirical base rate.
    # Balancing here pushed 0.8%-win rows toward 50% and inflated Brier ~5x.
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model.fit(values, y)
    calibrator = PlattCalibrator(model.coef_[0][0], model.intercept_[0], metadata)
    calibrator.save(output)
    return calibrator


def apply_platt_calibration(raw_probabilities, path: Path = DEFAULT_PATH) -> np.ndarray:
    values = np.asarray(raw_probabilities, dtype=float)
    calibrator = load_calibrator(path)
    if calibrator is None:
        return values
    return calibrator.predict_proba(values)[:, 1]
