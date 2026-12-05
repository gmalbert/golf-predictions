from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from utils.betting_tools import optimize_golf_lineup, project_dk_points


def _pool() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": [f"P{i}" for i in range(10)],
            "salary": [3_000, 3_400, 3_800, 4_200, 4_600, 5_000, 5_400, 5_800, 6_200, 6_600],
            "proj_dk_pts": [90.0, 88.0, 85.0, 82.0, 79.0, 76.0, 72.0, 68.0, 64.0, 60.0],
        }
    )


def _brute_force_points(players: pd.DataFrame, cap: float, captain: bool) -> float:
    best = -np.inf
    for combo in combinations(range(len(players)), 6):
        base_salary = players["salary"].iloc[list(combo)].sum()
        base_points = players["proj_dk_pts"].iloc[list(combo)].sum()
        if not captain:
            if base_salary <= cap:
                best = max(best, base_points)
            continue
        for index in combo:
            salary = base_salary + 0.5 * players["salary"].iloc[index]
            points = base_points + 0.5 * players["proj_dk_pts"].iloc[index]
            if salary <= cap:
                best = max(best, points)
    return float(best)


def test_lineup_matches_brute_force_optimum():
    pool, cap = _pool(), 35_000
    lineup = optimize_golf_lineup(pool, captain=False, salary_cap=cap)

    assert len(lineup) == 6
    assert set(lineup["slot"]) == {"FLEX"}
    assert lineup["salary_used"].sum() <= cap
    assert lineup["points_used"].sum() == pytest.approx(_brute_force_points(pool, cap, captain=False))


def test_captain_lineup_matches_brute_force_and_charges_1_5x():
    pool, cap = _pool(), 35_000
    lineup = optimize_golf_lineup(pool, captain=True, salary_cap=cap)

    assert len(lineup) == 6
    assert (lineup["slot"] == "Captain").sum() == 1
    assert lineup["salary_used"].sum() <= cap
    assert lineup["points_used"].sum() == pytest.approx(_brute_force_points(pool, cap, captain=True))

    captain = lineup[lineup["slot"] == "Captain"].iloc[0]
    assert captain["salary_used"] == pytest.approx(captain["salary"] * 1.5)
    assert captain["points_used"] == pytest.approx(captain["proj_dk_pts"] * 1.5)


def test_optimizer_is_deterministic():
    pool = _pool()
    first = optimize_golf_lineup(pool, captain=True, salary_cap=35_000)
    second = optimize_golf_lineup(pool, captain=True, salary_cap=35_000)
    assert list(first["name"]) == list(second["name"])
    assert list(first["slot"]) == list(second["slot"])


def test_infeasible_cap_raises():
    with pytest.raises(ValueError, match="No lineup"):
        optimize_golf_lineup(_pool(), salary_cap=10_000)


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="Missing lineup columns"):
        optimize_golf_lineup(pd.DataFrame({"name": ["A"], "salary": [1000]}))


def test_project_dk_points_is_bounded_and_monotone():
    probabilities = np.array([0.30, 0.12, 0.05, 0.001, 0.0])
    projected = project_dk_points(probabilities, base=45.0, spread=45.0)

    assert projected[0] == pytest.approx(90.0)
    assert np.all(projected >= 45.0) and np.all(projected <= 90.0)
    assert np.all(np.diff(projected) <= 1e-9)
