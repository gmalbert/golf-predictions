"""DataGolf skill-decomposition ingestion with a forecast-safe rolling builder."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_files"
DG_URL = "https://feeds.datagolf.com/preds/player-skill-decomp"
SG_COLUMNS = ("sg_ott", "sg_app", "sg_arg", "sg_putt")


def fetch_tour_stats(tour: str = "pga", event_id: str = "current", api_key: str | None = None) -> pd.DataFrame:
    key = api_key or os.getenv("DATAGOLF_API_KEY")
    if not key:
        raise RuntimeError("DATAGOLF_API_KEY is required to fetch DataGolf data.")
    response = requests.get(DG_URL, params={"tour": tour, "event_id": event_id, "key": key}, timeout=15)
    response.raise_for_status()
    players = response.json().get("players", [])
    rows = [{"player": p.get("player_name"), **{col: p.get(col, 0.0) for col in SG_COLUMNS}, "sg_total": p.get("sg_total", 0.0), "owgr": p.get("owgr", 999)} for p in players]
    frame = pd.DataFrame(rows)
    DATA_DIR.mkdir(exist_ok=True)
    frame.to_parquet(DATA_DIR / f"sg_stats_{tour}_{event_id}.parquet", index=False)
    return frame


def build_rolling_sg_features(history: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """Add shifted weighted rolling SG means; current event is never included."""
    required = {"player", "event_date", *SG_COLUMNS}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Missing SG history columns: {sorted(missing)}")
    frame = history.sort_values(["player", "event_date"]).copy()
    for col in SG_COLUMNS:
        def weighted(values: pd.Series) -> float:
            weights = np.arange(1, len(values) + 1, dtype=float); weights /= weights.sum()
            return float(np.average(values, weights=weights))
        frame[f"{col}_r{window}"] = frame.groupby("player")[col].transform(lambda s: s.shift(1).rolling(window, min_periods=3).apply(weighted, raw=False))
    frame["sg_total_r" + str(window)] = frame[[f"{c}_r{window}" for c in SG_COLUMNS]].sum(axis=1, min_count=1)
    return frame
