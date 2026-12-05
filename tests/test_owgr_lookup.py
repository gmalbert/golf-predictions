from __future__ import annotations

import pandas as pd

from features.build_owgr_features import find_owgr_rank_at_date, find_owgr_rank_fast, prepare_owgr_lookup


def _owgr_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["p1", "p1", "p1"],
            "source_year": [2024, 2024, 2024],
            "source_week": [1, 10, 20],
            "rank_this_week": [10, 8, 6],
            "rank_last_week": [11, 9, 7],
            "avg_points": [5.0, 6.0, 7.0],
            "total_points": [200.0, 240.0, 280.0],
            "events_played_actual": [40, 40, 40],
        }
    )


def test_fast_owgr_lookup_matches_reference_lookup():
    owgr = _owgr_frame()
    prepared = prepare_owgr_lookup(owgr)
    tournament_date = pd.Timestamp("2024-03-15", tz="UTC")

    for weeks_back in (0, 4, 12):
        fast = find_owgr_rank_fast(tournament_date, prepared["p1"], weeks_back)
        reference = find_owgr_rank_at_date("p1", tournament_date, owgr, weeks_back)
        assert (fast is None) == (reference is None)
        if reference is None:
            continue
        assert fast is not None
        assert fast["rank_this_week"] == reference["rank_this_week"]
        assert fast["days_before_tournament"] == reference["days_before_tournament"]


def test_fast_owgr_lookup_returns_none_before_series():
    prepared = prepare_owgr_lookup(_owgr_frame())
    assert find_owgr_rank_fast(pd.Timestamp("2023-12-01", tz="UTC"), prepared["p1"], 0) is None
    assert find_owgr_rank_fast(pd.Timestamp("2024-03-15", tz="UTC"), None, 0) is None
