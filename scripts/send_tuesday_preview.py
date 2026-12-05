"""Send the upcoming-tournament preview through configured email/Discord channels."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from monitoring.alerts import send_discord_alert, send_email_alert
from scripts.tournament_preview_report import generate_preview_html

ROOT = Path(__file__).resolve().parent.parent

def load_latest_cached_predictions() -> tuple[str, pd.DataFrame]:
    cache = ROOT / "data_files" / "predictions_cache"; manifest_path = cache / "manifest.json"
    if not manifest_path.exists(): return "Upcoming Tournament", pd.DataFrame()
    manifest=json.loads(manifest_path.read_text()); upcoming=[(key,value) for key,value in manifest.items() if value.get("type")=="upcoming"]
    if not upcoming: return "Upcoming Tournament", pd.DataFrame()
    key, entry=max(upcoming, key=lambda pair: pair[1].get("cached_at", "")); path=cache / f"{key}.parquet"
    return entry.get("tournament_name", "Upcoming Tournament"), pd.read_parquet(path) if path.exists() else pd.DataFrame()

def send_preview() -> bool:
    tournament, picks = load_latest_cached_predictions()
    if picks.empty:
        print("[WARN] No upcoming prediction cache; preview not sent."); return False
    html=generate_preview_html(tournament, picks); subject=f"Fairway Oracle — Tuesday preview: {tournament}"
    email_ok=send_email_alert(subject, html); top=picks.iloc[0]; player=top.get("name", top.get("player", "top player")); probability=top.get("win_probability", 0)
    discord_ok=send_discord_alert(f"🏌️ **{tournament} Tuesday preview**\nTop pick: **{player}** ({float(probability):.1%})\nOpen the dashboard for weather, course fit, and pricing.")
    return email_ok or discord_ok

if __name__ == "__main__":
    raise SystemExit(0 if send_preview() else 1)
