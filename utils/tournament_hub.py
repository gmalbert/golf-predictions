"""Tournament hub data assembly: metadata, tee waves, recent winners, and cut line."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

def load_course_metadata(path: Path = ROOT / "data_files" / "course_metadata.json") -> dict:
    """Load the maintained course catalog without assuming a schema."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def tournament_overview(results: pd.DataFrame, tournament: str, metadata: dict | None = None) -> dict:
    """Return a concise, empty-safe overview from completed data."""
    data = results[results["tournament"].astype(str).str.casefold().eq(str(tournament).casefold())].copy()
    year_col = "year" if "year" in data else None
    winners = pd.DataFrame()
    if not data.empty and {"tournament_rank", "name"}.issubset(data):
        winners = data[data.tournament_rank.eq(1)].sort_values(year_col or "name", ascending=False).head(5)
    course_data = (metadata or {}).get(tournament, {})
    return {"tournament": tournament, "field_size": int(data[["year", "name"]].drop_duplicates().shape[0]) if {"year", "name"}.issubset(data) else 0, "recent_winners": winners, "course": course_data.get("course") or course_data.get("name"), "purse": course_data.get("purse"), "metadata": course_data}

def normalize_tee_times(raw: pd.DataFrame) -> pd.DataFrame:
    """Accept common PGA/ESPN tee-time schemas and label early/late waves."""
    data = raw.copy()
    player = next((c for c in ("player", "name", "player_name") if c in data), None)
    tee = next((c for c in ("tee_time", "teeTime", "time", "start_time") if c in data), None)
    if player is None or tee is None:
        return pd.DataFrame(columns=["player", "tee_time", "wave"])
    result = data.rename(columns={player:"player", tee:"tee_time"})[["player", "tee_time"]].copy()
    result["tee_time"] = pd.to_datetime(result["tee_time"], errors="coerce", utc=True)
    valid = result.tee_time.dropna()
    median = valid.median() if not valid.empty else pd.NaT
    result["wave"] = np.where(result.tee_time <= median, "early", "late") if pd.notna(median) else "unknown"
    return result

def estimate_cut_line(leaderboard: pd.DataFrame, field_size: int | None = None) -> dict:
    """Estimate the 65-and-ties cut line from live scores, with data coverage."""
    if leaderboard.empty or "total_score" not in leaderboard:
        return {"cut_score": None, "coverage": 0, "status": "unavailable"}
    scores = pd.to_numeric(leaderboard.total_score.astype(str).str.replace("E", "0").str.replace("+", "", regex=False), errors="coerce").dropna()
    if scores.empty:
        return {"cut_score": None, "coverage": 0, "status": "unavailable"}
    target = min(65, field_size or len(scores)); ordered = scores.sort_values().reset_index(drop=True); index = min(target - 1, len(ordered) - 1)
    return {"cut_score": float(ordered.iloc[index]), "coverage": int(len(scores)), "status": "estimated"}
