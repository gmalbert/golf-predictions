"""Timestamped futures prices and major-season Monte Carlo simulations."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FUTURES_PATH = ROOT / "data_files" / "futures_prices.parquet"

def record_futures_prices(prices: pd.DataFrame, path: Path = FUTURES_PATH, captured_at=None) -> pd.DataFrame:
    required = {"tournament", "player", "odds"}; missing = required - set(prices)
    if missing: raise ValueError(f"Futures prices missing columns: {sorted(missing)}")
    data = prices.copy(); data["captured_at"] = pd.Timestamp.now(tz="UTC") if captured_at is None else pd.Timestamp(captured_at)
    prior = pd.read_parquet(path) if path.exists() else pd.DataFrame(); result = pd.concat([prior, data], ignore_index=True); path.parent.mkdir(exist_ok=True); result.to_parquet(path, index=False); return result

def major_simulation(events: list[dict], players: list[str], win_probabilities, simulations: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed); wins = np.zeros(len(players), dtype=int); top10 = np.zeros(len(players), dtype=int)
    for event in events:
        probs = np.asarray(win_probabilities(event, players), dtype=float); probs = probs / probs.sum()
        draws = rng.choice(len(players), size=simulations, p=probs); wins += np.bincount(draws, minlength=len(players))
        # A coherent approximate top-10: sample weighted without replacement per simulated tournament.
        for _ in range(simulations): top10[rng.choice(len(players), size=min(10,len(players)), replace=False, p=probs)] += 1
    return pd.DataFrame({"player":players, "major_win_probability":wins/(simulations*max(len(events),1)), "major_top10_rate":top10/(simulations*max(len(events),1))}).sort_values("major_win_probability", ascending=False)
