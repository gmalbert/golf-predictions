"""Capture ESPN withdrawal/DQ/MDF statuses for exclusion from recommendations."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
KEYWORDS = ("WD", "WITHDRAW", "MDF", "DQ", "DISQUAL")
def fetch_withdrawals(event_id: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard?event={event_id}"; data = requests.get(url, timeout=15).json(); rows=[]
    for event in data.get("events",[]):
        for competition in event.get("competitions",[]):
            for entry in competition.get("competitors",[]):
                status = str(entry.get("status",{}).get("type",{}).get("detail", "")); score = str(entry.get("score",{}).get("displayValue", ""))
                if any(key in f"{status} {score}".upper() for key in KEYWORDS): rows.append({"player":entry.get("athlete",{}).get("displayName",""),"status":status or score,"event_id":event_id})
    return rows
if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--event-id", required=True); parser.add_argument("--out", default=str(ROOT / "data_files" / "current_tournament_wds.json")); args=parser.parse_args(); rows=fetch_withdrawals(args.event_id); Path(args.out).write_text(json.dumps(rows, indent=2)); print(f"Saved {len(rows)} withdrawal statuses to {args.out}")
