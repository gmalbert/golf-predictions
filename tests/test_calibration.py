from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models.calibration import apply_platt_calibration, fit_platt_calibrator, load_calibrator
from scripts.fit_calibrator import fit_calibrator


class _RawProbabilityModel:
    """Minimal stand-in for the classifier: passes a raw probability through."""

    def predict_proba(self, frame):
        values = np.clip(frame["raw_probability"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - values, values])


def test_apply_calibration_is_a_noop_without_artifact(tmp_path):
    raw = np.array([0.01, 0.2, 0.5])
    result = apply_platt_calibration(raw, path=tmp_path / "missing.json")
    assert np.allclose(result, raw)


def test_fit_persists_reviewable_json_and_preserves_ordering(tmp_path):
    rng = np.random.default_rng(7)
    raw = rng.uniform(0, 1, 3000)
    outcomes = (rng.uniform(0, 1, 3000) < raw * 0.4).astype(int)
    path = tmp_path / "calibrator.json"

    calibrator = fit_platt_calibrator(raw, outcomes, output=path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert {"slope", "intercept", "fitted_at"} <= payload.keys()
    assert load_calibrator(path).slope == calibrator.slope

    calibrated = apply_platt_calibration(raw, path=path)
    assert calibrated.min() >= 0.0 and calibrated.max() <= 1.0
    ordered = calibrated[np.argsort(raw)]
    assert np.all(np.diff(ordered) >= -1e-9)


def test_fit_calibrator_uses_validation_years_and_reports_metrics(tmp_path):
    rng = np.random.default_rng(3)
    rows = 800
    raw = rng.uniform(0, 1, rows)
    frame = pd.DataFrame(
        {
            "year": np.where(np.arange(rows) % 2 == 0, 2023, 2024),
            "raw_probability": raw,
            "tournament_rank": np.where(rng.uniform(0, 1, rows) < raw * 0.3, 1, 10),
        }
    )

    _, metrics = fit_calibrator(
        frame,
        _RawProbabilityModel(),
        ["raw_probability"],
        years=(2023, 2024),
        output=tmp_path / "calibrator.json",
    )

    assert metrics["rows"] == rows
    assert metrics["wins"] >= 1
    assert np.isfinite(metrics["raw_brier"]) and np.isfinite(metrics["calibrated_brier"])
    assert metrics["calibrated_brier"] <= metrics["raw_brier"] + 1e-3


def test_fit_calibrator_rejects_empty_year_window(tmp_path):
    frame = pd.DataFrame({"year": [2023, 2023], "raw_probability": [0.1, 0.2], "tournament_rank": [1, 5]})
    try:
        fit_calibrator(frame, _RawProbabilityModel(), ["raw_probability"], years=(2019,), output=tmp_path / "c.json")
    except ValueError as exc:
        assert "2019" in str(exc)
    else:
        raise AssertionError("expected ValueError for an empty year window")
