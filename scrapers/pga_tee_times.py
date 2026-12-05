"""Import tee-time information exposed in ESPN/PGA event scoreboards.

The upstream provider varies its field names, so parsing is schema-tolerant and
always retains the raw event identifier for reconciliation.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import requests
from utils.tournament_hub import normalize_tee_times

ROOT = Path(__file__).resolve().parent.parent

def fetch_tee_times(event_id: str) -> pd.DataFrame:
    response = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard?event={event_id}", timeout=15)
    response.raise_for_status(); rows = []
    for event in response.json().get("events", []):
        for competition in event.get("competitions", []):
            for competitor in competition.get("competitors", []):
                status = competitor.get("status", {})
                rows.append({"player": competitor.get("athlete", {}).get("displayName"), "tee_time": status.get("startDate") or competitor.get("teeTime") or competitor.get("startDate"), "event_id": event_id})
    normalized = normalize_tee_times(pd.DataFrame(rows)) if rows else pd.DataFrame(columns=["player", "tee_time", "wave"])
    normalized["event_id"] = event_id
    return normalized

if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--event-id", required=True); parser.add_argument("--out", default=str(ROOT / "data_files" / "current_tournament_tee_times.parquet")); args=parser.parse_args()
    result=fetch_tee_times(args.event_id); Path(args.out).parent.mkdir(exist_ok=True); result.to_parquet(args.out,index=False); print(f"Saved {len(result)} tee-time rows to {args.out}")
