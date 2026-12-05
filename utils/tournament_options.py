"""Tournament option labels used by the static site and tests.

This preserves the historical selectbox contract from the former Streamlit
app without importing Streamlit.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.tournament_display import format_tournament_display, tournament_sort_key

DEFAULT_OPTIONS = [
    "Masters Tournament (2025)",
    "PGA Championship (2025)",
    "U.S. Open (2025)",
    "The Open (2025)",
    "THE PLAYERS Championship (2025)",
]

FEATURE_CANDIDATES = (
    Path(__file__).resolve().parent.parent / "data_files" / "espn_with_extended_features.parquet",
    Path(__file__).resolve().parent.parent / "data_files" / "espn_with_owgr_features.parquet",
    Path(__file__).resolve().parent.parent / "data_files" / "espn_player_tournament_features.parquet",
)


def get_tournament_options(features_path: Path | None = None) -> tuple[list[str], dict[str, tuple[str, int]]]:
    """Return (options, mapping) for the historical tournament selector."""
    if features_path is None:
        for candidate in FEATURE_CANDIDATES:
            if candidate.exists():
                features_path = candidate
                break

    if features_path is None or not features_path.exists():
        return list(DEFAULT_OPTIONS), {}

    frame = pd.read_parquet(features_path)
    tournament_years = frame[["tournament", "year"]].drop_duplicates()
    tournament_years = tournament_years[tournament_years["tournament"].notna()]
    tournament_years["display_name"] = tournament_years["tournament"].apply(format_tournament_display)
    tournament_years["sort_name"] = tournament_years["display_name"].apply(tournament_sort_key)
    tournament_years = tournament_years.sort_values(["sort_name", "year"], ascending=[True, False])

    options = [f"{row['display_name']} ({int(row['year'])})" for _, row in tournament_years.iterrows()]
    mapping = {
        f"{row['display_name']} ({int(row['year'])})": (row["tournament"], int(row["year"]))
        for _, row in tournament_years.iterrows()
    }
    return options, mapping
