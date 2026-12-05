"""Course-demand weighting and explainable SG course-fit scores."""
from __future__ import annotations

import pandas as pd

DEFAULT_WEIGHTS = {"sg_ott": .25, "sg_app": .35, "sg_arg": .20, "sg_putt": .20}
COURSE_WEIGHTS = {
    "Augusta National": {"sg_ott": .30, "sg_app": .40, "sg_arg": .15, "sg_putt": .15},
    "Pebble Beach": {"sg_ott": .20, "sg_app": .35, "sg_arg": .20, "sg_putt": .25},
    "Muirfield": {"sg_ott": .25, "sg_app": .40, "sg_arg": .20, "sg_putt": .15},
    "Carnoustie": {"sg_ott": .30, "sg_app": .35, "sg_arg": .20, "sg_putt": .15},
    "Torrey Pines (South)": {"sg_ott": .25, "sg_app": .35, "sg_arg": .20, "sg_putt": .20},
}


def course_weights(course: str) -> dict[str, float]:
    return COURSE_WEIGHTS.get(course, DEFAULT_WEIGHTS)


def compute_course_fit_score(player_sg: dict, course: str) -> float:
    return round(sum(float(player_sg.get(key, 0) or 0) * weight for key, weight in course_weights(course).items()), 3)


def course_fit_decomposition(player_sg: dict, course: str) -> dict[str, float]:
    weights = course_weights(course)
    return {key: round(float(player_sg.get(key, 0) or 0) * weight, 3) for key, weight in weights.items()}


def rank_field_by_course_fit(players: pd.DataFrame, course: str) -> pd.DataFrame:
    result = players.copy()
    result["course_fit"] = result.apply(lambda row: compute_course_fit_score(row.to_dict(), course), axis=1)
    return result.sort_values("course_fit", ascending=False).reset_index(drop=True)
