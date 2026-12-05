"""Produce a self-contained HTML preview; PDF export is optional by design."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def generate_preview_html(tournament: str, top_picks: pd.DataFrame, weather: pd.DataFrame | None = None, dfs_lineup: pd.DataFrame | None = None) -> str:
    picks=top_picks.head(10).copy(); columns=[c for c in ["name","win_probability","course_fit","sg_total","dk_odds","edge_pp"] if c in picks]; picks=picks[columns].rename(columns={"name":"Player","win_probability":"Win probability","course_fit":"Course fit","sg_total":"SG total","dk_odds":"Odds","edge_pp":"Edge (pp)"})
    weather_html=weather.to_html(index=False) if weather is not None and not weather.empty else "<p>Forecast unavailable.</p>"; dfs_html=dfs_lineup.to_html(index=False) if dfs_lineup is not None and not dfs_lineup.empty else "<p>No DFS lineup supplied.</p>"
    return f"<html><body><h1>⛳ {tournament} — Fairway Oracle Preview</h1><h2>Top model picks</h2>{picks.to_html(index=False)}<h2>Weather scenarios</h2>{weather_html}<h2>DFS recommendation</h2>{dfs_html}<p>For information and paper-tracking only.</p></body></html>"

def write_preview(tournament: str, top_picks: pd.DataFrame, output: Path, **kwargs) -> Path:
    output.write_text(generate_preview_html(tournament, top_picks, **kwargs), encoding="utf-8"); return output
