"""Open-Meteo forecast retrieval and scoring/wave scenario adjustments."""
from __future__ import annotations
import pandas as pd
import requests

TOURNAMENT_COORDS = {"Augusta National": (33.5021, -82.0197), "St Andrews (Old Course)": (56.343, -2.8037), "Pebble Beach": (36.568, -121.9488), "TPC Sawgrass": (30.2003, -81.3974), "Bethpage Black": (40.7535, -73.4566)}

def fetch_tournament_weather(course: str, dates: list[str]) -> pd.DataFrame:
    lat, lon = TOURNAMENT_COORDS.get(course, (33.5, -82.0))
    rows = []
    for date in dates:
        fallback = {"date": date, "wind_mph": 10.0, "precip_mm": 0.0, "temp_f": 70.0, "gusts_mph": 15.0, "source": "fallback"}
        try:
            response = requests.get("https://api.open-meteo.com/v1/forecast", params={"latitude": lat, "longitude": lon, "daily": "precipitation_sum,wind_speed_10m_max,temperature_2m_max,wind_gusts_10m_max", "timezone": "auto", "start_date": date, "end_date": date}, timeout=15)
            daily = response.json()["daily"]
            rows.append({"date": date, "wind_mph": daily["wind_speed_10m_max"][0] * .621371, "precip_mm": daily["precipitation_sum"][0], "temp_f": daily["temperature_2m_max"][0] * 9 / 5 + 32, "gusts_mph": daily["wind_gusts_10m_max"][0] * .621371, "source": "open-meteo"})
        except Exception:
            rows.append(fallback)
    return pd.DataFrame(rows)

def wind_scoring_adjustment(wind_mph: float) -> float:
    return 0.0 if wind_mph < 10 else (wind_mph - 10) * .05 if wind_mph < 20 else .5 + (wind_mph - 20) * .10

def wave_scenarios(weather: pd.DataFrame) -> pd.DataFrame:
    """Create early/late tee-time weather scenarios instead of a daily average."""
    rows = []
    for _, day in weather.iterrows():
        for wave, multiplier in (("early", .85), ("late", 1.15)):
            wind = float(day["wind_mph"]) * multiplier
            rows.append({"date": day["date"], "wave": wave, "wind_mph": round(wind, 1), "scoring_adjustment": round(wind_scoring_adjustment(wind), 3)})
    return pd.DataFrame(rows)
