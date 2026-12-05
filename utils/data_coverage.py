"""Data-coverage gates used to warn users and enforce deliberate no-bet states."""
from __future__ import annotations
import pandas as pd

REQUIRED_FORECAST_COLUMNS = ("player", "win_probability")
RECOMMENDED_FORECAST_COLUMNS = ("sg_ott", "sg_app", "sg_arg", "sg_putt", "course_fit", "withdrawn")

def coverage_report(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"coverage": 0.0, "missing_required": list(REQUIRED_FORECAST_COLUMNS), "missing_recommended": list(RECOMMENDED_FORECAST_COLUMNS), "status": "NO_BET: empty field"}
    required_missing = [c for c in REQUIRED_FORECAST_COLUMNS if c not in frame]
    recommended_missing = [c for c in RECOMMENDED_FORECAST_COLUMNS if c not in frame]
    available = len(RECOMMENDED_FORECAST_COLUMNS) - len(recommended_missing)
    coverage = available / len(RECOMMENDED_FORECAST_COLUMNS)
    if required_missing: status = "NO_BET: missing required forecast data"
    elif coverage < .5: status = "NO_BET: insufficient feature coverage"
    elif recommended_missing: status = "CAUTION: partial feature coverage"
    else: status = "COVERAGE OK"
    return {"coverage": coverage, "missing_required": required_missing, "missing_recommended": recommended_missing, "status": status}
