"""Tournament-history summaries built exclusively from completed events."""
from __future__ import annotations
import pandas as pd

def build_tournament_history(results: pd.DataFrame) -> pd.DataFrame:
    data = results.copy()
    if "made_cut" not in data:
        data["made_cut"] = pd.to_numeric(data["finish_position"], errors="coerce").le(70)
    history = data.groupby(["player", "tournament"], dropna=False).agg(appearances=("year", "count"), wins=("finish_position", lambda x: (x == 1).sum()), top5=("finish_position", lambda x: (x <= 5).sum()), top10=("finish_position", lambda x: (x <= 10).sum()), cuts_made=("made_cut", "sum"), avg_finish=("finish_position", "mean"), best_finish=("finish_position", "min")).reset_index()
    history["win_rate"] = history["wins"] / history["appearances"].clip(lower=1)
    history["top10_rate"] = history["top10"] / history["appearances"].clip(lower=1)
    return history
