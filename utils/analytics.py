"""Course, hole, putting, field-strength, and LIV analytics."""
from __future__ import annotations
import pandas as pd

LIV_PLAYERS = {"Dustin Johnson", "Bryson DeChambeau", "Brooks Koepka", "Patrick Reed", "Phil Mickelson", "Cam Smith", "Talor Gooch", "Harold Varner III", "Charl Schwartzel"}

def analyze_hole_performance(hole_scores: pd.DataFrame) -> pd.DataFrame:
    field = hole_scores.groupby("hole", as_index=False).score.mean().rename(columns={"score":"field_avg"})
    player = hole_scores.groupby(["player","hole"], as_index=False).score.mean().rename(columns={"score":"player_avg"})
    result = player.merge(field, on="hole"); result["vs_field"] = result.player_avg - result.field_avg; return result.sort_values(["player", "hole"])

def build_putt_distance_profile(putts: pd.DataFrame) -> pd.DataFrame:
    data = putts.copy(); data["distance_bracket"] = pd.cut(data.putt_distance_ft, [0,5,10,15,20,30,float("inf")], labels=["0-5ft","5-10ft","10-15ft","15-20ft","20-30ft","30ft+"])
    profile = data.groupby(["player","distance_bracket"], observed=False).made.agg(attempts="count", makes="sum").reset_index(); profile["make_rate"] = profile.makes / profile.attempts.clip(lower=1)
    average = data.groupby("distance_bracket", observed=False).made.mean().rename("tour_avg").reset_index(); profile = profile.merge(average, on="distance_bracket"); profile["vs_tour"] = profile.make_rate-profile.tour_avg; return profile

def estimate_putts_gained(player: str, profile: pd.DataFrame) -> float:
    data = profile[profile.player.eq(player)]; return 0.0 if data.empty else float(data.vs_tour.mean() * 18)

def compute_field_strength(tournament_players: pd.DataFrame, owgr: pd.DataFrame) -> float:
    return float(tournament_players.merge(owgr[["player","owgr"]], on="player", how="left").owgr.fillna(500).mean())

def field_strength_adjustment(raw_sg: float, field_strength: float, avg_field_strength: float = 100.) -> float:
    return raw_sg + (avg_field_strength-field_strength)/avg_field_strength*.2

def tag_liv_status(players: pd.DataFrame) -> pd.DataFrame:
    data = players.copy(); data["is_liv"] = data.player.isin(LIV_PLAYERS); exemptions = data.get("has_major_exemption", False); data["major_eligible"] = ~data.is_liv | exemptions; return data

def filter_eligible_field(players: pd.DataFrame, event_type: str) -> pd.DataFrame:
    return players[players.major_eligible] if event_type in {"major", "players_championship"} else players
