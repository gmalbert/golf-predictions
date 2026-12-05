"""Fit the production Platt calibrator on out-of-sample validation years.

The shipped winner model is trained through 2022, so 2023-2024 are held-out
years: fitting on them calibrates without touching the training rows or the
2025+ evaluation set. Coefficients are persisted as JSON by
models.calibration and applied at predict time by models.predict_upcoming.

Usage:
    python scripts/fit_calibrator.py
    python scripts/fit_calibrator.py --years 2023,2024 --feature-file data_files/espn_with_extended_features.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_YEARS = (2023, 2024)
DEFAULT_MIN_ROWS = 200
FEATURE_CANDIDATES = (
    "espn_with_extended_features.parquet",
    "espn_with_owgr_features.parquet",
    "espn_player_tournament_features.parquet",
)


def resolve_feature_file(explicit: str | Path | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")
        return path
    for name in FEATURE_CANDIDATES:
        candidate = ROOT / "data_files" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No feature parquet found in data_files/.")


def fit_calibrator(
    frame: pd.DataFrame,
    model,
    feature_cols: list[str],
    years=DEFAULT_YEARS,
    output: str | Path | None = None,
    min_rows: int = DEFAULT_MIN_ROWS,
):
    """Fit and persist the calibrator, returning it with raw/calibrated metrics."""
    from sklearn.metrics import brier_score_loss, log_loss

    from models.calibration import DEFAULT_PATH, fit_platt_calibrator

    if "year" not in frame.columns:
        raise ValueError("Feature frame is missing the 'year' column.")
    years = tuple(int(year) for year in years)
    subset = frame[pd.to_numeric(frame["year"], errors="coerce").isin(years)].copy()
    if len(subset) < min_rows:
        raise ValueError(f"Only {len(subset)} rows in years {years}; need at least {min_rows}.")

    missing = [column for column in feature_cols if column not in subset.columns]
    for column in missing:
        subset[column] = 0.0

    raw = model.predict_proba(subset[feature_cols].fillna(0))[:, 1]
    rank = pd.to_numeric(subset.get("tournament_rank"), errors="coerce")
    outcomes = (rank == 1).astype(int).to_numpy()
    if len(np.unique(outcomes)) < 2:
        raise ValueError(f"No winners found in years {years}; cannot fit calibration.")

    calibrator = fit_platt_calibrator(
        raw,
        outcomes,
        output=Path(output) if output else DEFAULT_PATH,
        metadata={"years": list(years), "rows": int(len(subset)), "wins": int(outcomes.sum())},
    )
    calibrated = calibrator.predict_proba(raw)[:, 1]
    return calibrator, {
        "rows": int(len(subset)),
        "wins": int(outcomes.sum()),
        "raw_brier": float(brier_score_loss(outcomes, raw)),
        "calibrated_brier": float(brier_score_loss(outcomes, calibrated)),
        "raw_log_loss": float(log_loss(outcomes, raw, labels=[0, 1])),
        "calibrated_log_loss": float(log_loss(outcomes, calibrated, labels=[0, 1])),
        "missing_features": missing,
        "slope": calibrator.slope,
        "intercept": calibrator.intercept,
    }


def main(argv=None) -> int:
    from models.predict_tournament import load_model

    parser = argparse.ArgumentParser(description="Fit the tournament winner Platt calibrator.")
    parser.add_argument("--years", default=",".join(str(year) for year in DEFAULT_YEARS), help="Comma-separated validation years")
    parser.add_argument("--feature-file", help="Feature parquet to use (defaults to the first available candidate)")
    parser.add_argument("--output", help="Calibrator JSON path (defaults to models/saved_models/winner_probability_calibrator.json)")
    parser.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    args = parser.parse_args(argv)

    years = tuple(int(part) for part in args.years.split(",") if part.strip())
    feature_file = resolve_feature_file(args.feature_file)
    frame = pd.read_parquet(feature_file)
    model, feature_cols = load_model()
    calibrator, metrics = fit_calibrator(frame, model, feature_cols, years, args.output, args.min_rows)

    print(f"[calibrator] feature file: {feature_file.name}")
    print(f"[calibrator] years: {years}  rows: {metrics['rows']:,}  winners: {metrics['wins']:,}")
    if metrics["missing_features"]:
        print(f"[calibrator] filled {len(metrics['missing_features'])} absent features with 0")
    print(f"[calibrator] slope={metrics['slope']:.4f} intercept={metrics['intercept']:.4f}")
    print(f"[calibrator] Brier raw={metrics['raw_brier']:.5f} calibrated={metrics['calibrated_brier']:.5f}")
    print(f"[calibrator] log loss raw={metrics['raw_log_loss']:.5f} calibrated={metrics['calibrated_log_loss']:.5f}")
    print(f"[calibrator] saved -> {Path(args.output) if args.output else 'models/saved_models/winner_probability_calibrator.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
