from __future__ import annotations

import numpy as np
import pandas as pd

from monitoring.alerts import detect_live_value_bet_alerts
from utils.betting_tools import each_way_expected_value, h2h_win_probability, pick6_recommendation
from utils.course_fit import compute_course_fit_score
from utils.data_coverage import coverage_report
from utils.frontier import competing_risk_status, crps_ensemble, simulate_hole_scores
from utils.probability import normalize_within_field, tournament_metrics
from utils.tournament_hub import estimate_cut_line, normalize_tee_times


def test_field_probabilities_normalize_and_handle_zero() -> None:
    assert np.isclose(normalize_within_field([.2, .3, .5]).sum(), 1)
    assert np.allclose(normalize_within_field([0, 0]), [.5, .5])


def test_tournament_metrics_handles_a_dead_heat() -> None:
    frame = pd.DataFrame({"pred_prob": [.5, .3, .2], "won": [1, 1, 0]})
    result = tournament_metrics(frame)
    assert result["field_log_loss"] > 0
    assert result["top5_capture"]


def test_course_fit_and_h2h_are_coherent() -> None:
    assert compute_course_fit_score({"sg_ott": 1, "sg_app": 1, "sg_arg": 1, "sg_putt": 1}, "Unknown") == 1
    frame = pd.DataFrame([{"player":"A","sg_total":2,"sg_ott":1,"sg_app":1,"sg_arg":1,"sg_putt":1},{"player":"B","sg_total":0,"sg_ott":0,"sg_app":0,"sg_arg":0,"sg_putt":0}])
    result = h2h_win_probability("A", "B", frame, "Unknown")
    assert result["p_a_wins"] > .5


def test_betting_tools_are_explicit_about_passes() -> None:
    assert each_way_expected_value(.01, .10, 10)["recommendation"] == "PASS"
    assert pick6_recommendation(10, 4, 1)["recommendation"] == "UNDER"


def test_hub_cut_line_and_tee_waves() -> None:
    line = estimate_cut_line(pd.DataFrame({"total_score": ["E", "+1", "+2"]}), field_size=2)
    assert line["cut_score"] == 1
    tees = normalize_tee_times(pd.DataFrame({"name":["A","B"], "tee_time":["2026-01-01T08:00:00Z", "2026-01-01T13:00:00Z"]}))
    assert set(tees.wave) == {"early", "late"}


def test_frontier_simulation_and_competing_risk() -> None:
    states = pd.DataFrame([{"player":"A","sg_ott":1,"sg_app":1,"sg_arg":0,"sg_putt":0},{"player":"B","sg_ott":0,"sg_app":0,"sg_arg":0,"sg_putt":0}])
    result = simulate_hole_scores(states, [{"sg_ott":.4,"sg_app":.6}], simulations=200)
    assert np.isclose(result.win_probability.sum(), 1)
    assert competing_risk_status(None, 1) == "NO_BET: withdrawal risk unavailable"
    assert crps_ensemble(np.array([1., 2., 3.]), 2.) >= 0


def test_live_alert_detection_only_matches_value_players() -> None:
    board = pd.DataFrame({"name":["A","B"], "position":["1","2"], "today":[62, 62]})
    alerts = detect_live_value_bet_alerts(board, pd.DataFrame({"name":["A"]}))
    assert len(alerts) == 2


def test_coverage_gate_requires_actionable_forecast_columns() -> None:
    assert coverage_report(pd.DataFrame())["status"].startswith("NO_BET")
    result = coverage_report(pd.DataFrame({"player": ["A"], "win_probability": [.2]}))
    assert result["status"].startswith("NO_BET")
