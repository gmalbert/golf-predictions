"""OWGR threshold-crossing alerts usable from the weekly workflow."""
from __future__ import annotations
import pandas as pd

THRESHOLDS=(10,50,100,150)
def check_ranking_changes(previous: pd.DataFrame, current: pd.DataFrame) -> list[dict]:
    prev=previous.rename(columns={"rank":"rank_prev"}); new=current.rename(columns={"rank":"rank_new"}); merged=prev.merge(new,on="player",how="inner"); alerts=[]
    for _, row in merged.iterrows():
        for threshold in THRESHOLDS:
            if row.rank_prev > threshold >= row.rank_new: alerts.append({"player":row.player,"type":f"Entered top-{threshold}","from":row.rank_prev,"to":row.rank_new})
            elif row.rank_prev <= threshold < row.rank_new: alerts.append({"player":row.player,"type":f"Fell out of top-{threshold}","from":row.rank_prev,"to":row.rank_new})
    return alerts
