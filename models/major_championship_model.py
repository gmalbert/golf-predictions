"""Major-specific win model training with graceful use of available features."""
from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from xgboost import XGBClassifier

EXTRA_FEATURES = ["previous_major_top10_count", "major_experience_count", "major_sg_avg", "ryder_cup_appearances", "fedex_cup_top10_rate", "sg_total_major_courses"]
BASE_FEATURES = ["sg_ott_r8", "sg_app_r8", "sg_arg_r8", "sg_putt_r8", "course_fit", "form_momentum", "owgr_rank_current"]

def train_major_model(df: pd.DataFrame, major_name: str, output_dir: Path | None = None) -> tuple[XGBClassifier, list[str]]:
    major = df[df.get("is_major", 0).eq(1)].copy()
    features = [f for f in BASE_FEATURES + EXTRA_FEATURES if f in major]
    if major.empty or not features: raise ValueError("Major training requires is_major rows and pre-tournament features.")
    target = (major.tournament_rank == 1).astype(int); model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=.03, eval_metric="logloss", random_state=42)
    model.fit(major[features].fillna(0), target)
    path = (output_dir or Path(__file__).parent / "saved_models") / f"major_{major_name.lower().replace(' ', '_')}.joblib"; joblib.dump({"model":model,"features":features}, path); return model, features
