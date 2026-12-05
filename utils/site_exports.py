"""Static-site data exports for the React front end.

The Streamlit app computed predictions and statistics on every page load.  The
React site is a static Cloudflare Pages bundle, so the same data is exported to
JSON by a nightly GitHub Actions workflow.  This module contains the reusable
export logic; ``scripts/export_site_data.py`` is the CLI entry point.

Every function here is intentionally Streamlit-free.  The output schemas mirror
the tables and widgets that used to live in ``predictions.py`` and ``pages/``.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_files"
MODEL_DIR = ROOT / "models" / "saved_models"

FEATURE_CANDIDATES = (
    DATA_DIR / "espn_with_extended_features.parquet",
    DATA_DIR / "espn_with_owgr_features.parquet",
    DATA_DIR / "espn_player_tournament_features.parquet",
)

TOURNAMENT_TO_EVENT_LABEL = {
    "masters": "masters",
    "pga championship": "pga_champ",
    "u.s. open": "us_open",
    "us open": "us_open",
    "the open": "open",
    "open championship": "open",
}

MAJOR_OPTIONS = {
    "Masters (Apr 2026)": "masters",
    "PGA Championship (May 2026)": "pga_champ",
    "US Open (Jun 2026)": "us_open",
    "The Open (Jul 2026)": "open",
    "All Majors": "all",
}

PERFORMANCE_COLUMNS = (
    "name",
    "date",
    "tournament",
    "year",
    "numeric_total_score",
    "tournament_rank",
    "prior_count",
    "prior_avg_score",
    "prior_std_score",
    "prior_avg_score_5",
    "prior_avg_score_10",
    "prior_std_score_5",
    "prior_std_score_10",
    "prior_top10_rate_5",
    "prior_top10_rate_10",
    "last_event_score",
    "last_event_rank",
    "days_since_last_event",
    "tournaments_last_365d",
    "season_to_date_avg_score",
    "course_history_avg_score",
    "career_best_rank",
    "played_last_30d",
    "owgr_rank_current",
    "owgr_rank_4w_ago",
    "owgr_rank_12w_ago",
    "owgr_rank_52w_ago",
    "owgr_points_current",
    "owgr_rank_change_4w",
    "owgr_rank_change_12w",
    "owgr_rank_change_52w",
    "owgr_data_staleness_days",
)

PREDICTION_COLUMNS = (
    "name",
    "win_probability",
    "top10_probability",
    "owgr_rank_current",
    "tournament_rank",
    "dk_odds",
    "best_odds",
    "best_book",
    "avg_novig_prob",
    "edge_pp",
    "value_bet",
    "withdrawn",
)


# ── Serialization helpers ────────────────────────────────────────────────────


def _clean(value: Any) -> Any:
    """Convert pandas/numpy scalars into JSON-safe Python values."""
    if value is None:
        return None
    if value is pd.NaT:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    return value


def _json_default(value: Any) -> Any:
    cleaned = _clean(value)
    if cleaned is value:
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    return cleaned


def write_json(path: Path, payload: Any, *, compact: bool = False) -> int:
    """Write a JSON file atomically and return its size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=_json_default, allow_nan=False)
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)
    return len(text) + 1


def records(frame: pd.DataFrame | None, columns: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records with optional column selection."""
    if frame is None or frame.empty:
        return []
    data = frame
    if columns is not None:
        keep = [column for column in columns if column in data.columns]
        data = data[keep]
    return [{str(key): _clean(value) for key, value in row.items()} for row in data.to_dict("records")]


def columnar(frame: pd.DataFrame | None, columns: Iterable[str]) -> dict[str, Any]:
    """Encode a table as columns + row arrays.

    Repeating every column name in every row made the feature explorer an order
    of magnitude larger than necessary.  The React data layer hydrates this
    compact shape back into row objects on load.
    """
    if frame is None or frame.empty:
        return {"columns": [], "rows": []}
    keep = [column for column in columns if column in frame.columns]
    values = []
    for column in keep:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            values.append([_iso(value) for value in series])
        else:
            values.append([_clean(value) for value in series])
    return {
        "columns": keep,
        "rows": [list(row) for row in zip(*values)] if values else [],
    }


def _n(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _i(value: Any) -> int | None:
    number = _n(value)
    return None if number is None else int(round(number))


def _text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _iso(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(stamp):
        return None
    return stamp.isoformat()


def feature_path() -> Path | None:
    for candidate in FEATURE_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def cache_key(tournament_id: Any = None, tournament_name: str = "", year: int | None = None) -> str:
    if tournament_id:
        return str(tournament_id)
    slug = re.sub(r"[^a-z0-9]+", "_", (tournament_name or "").lower()).strip("_")[:80]
    return f"{slug}_{year}" if year is not None else slug


def tournament_slug(name: str) -> str:
    """Stable, collision-free file key for a tournament name."""
    import hashlib

    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:90]
    digest = hashlib.sha1((name or "").encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}" if slug else digest


def resolve_event_label(tournament_name: str) -> str | None:
    if not tournament_name:
        return None
    lowered = tournament_name.lower()
    for key, label in TOURNAMENT_TO_EVENT_LABEL.items():
        if key in lowered:
            return label
    return None


# ── Predictions ─────────────────────────────────────────────────────────────


def player_key(name: Any) -> str:
    """Normalize a player name for odds/field matching.

    Handles accents, punctuation, and the trailing ``N`` that appears on some
    OWGR names (for example ``Rory McIlroy N``).
    """
    text = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9 ]+", " ", text.lower())
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+[a-z]$", "", text)
    return text


def restrict_to_field(predictions: pd.DataFrame, field_names: Iterable[Any]) -> pd.DataFrame:
    """Keep predictions for players actually in a tournament field.

    The upcoming-model helper assumes a 156-player field.  For an in-progress
    event we know the real field from ESPN, so filtering prevents non-entrants
    (and their missing odds) from dominating the table.
    """
    if predictions is None or predictions.empty:
        return predictions
    keys = {player_key(name) for name in field_names if player_key(name)}
    if len(keys) < 2:
        return predictions
    mask = predictions["name"].apply(lambda name: player_key(name) in keys)
    filtered = predictions[mask].drop_duplicates(subset=["name"], keep="first").copy()
    # A near-total mismatch usually means a provider schema change, not a
    # genuinely tiny field; keep the original predictions in that case.
    if len(filtered) < max(2, int(0.5 * len(keys))):
        return predictions
    return filtered


def _normalize_book(name: Any) -> Any:
    if pd.isna(name):
        return name
    key = str(name).strip().lower()
    mapping = {
        "mgm": "BetMGM",
        "betmgm": "BetMGM",
        "bet_mgm": "BetMGM",
        "betrivers": "BetRivers",
        "bet_rivers": "BetRivers",
        "draftkings": "DraftKings",
        "draft_kings": "DraftKings",
        "fanduel": "FanDuel",
        "fan_duel": "FanDuel",
        "caesars": "Caesars",
        "hardrock": "Hard Rock",
        "thescore": "TheScore",
        "the_score": "TheScore",
        "score": "TheScore",
    }
    return mapping.get(key, str(name).strip().title())


def enrich_predictions_with_odds(predictions: pd.DataFrame, tournament_name: str) -> pd.DataFrame:
    """Merge consensus market odds into a predictions frame.

    Mirrors the Streamlit helper, including support for both the current
    RotoWire schema (``player_name``/``event_name``) and the legacy Odds API
    schema (``player``/``event_label``).
    """
    odds_path = DATA_DIR / "odds_consensus_latest.parquet"
    if not odds_path.exists() or predictions is None or predictions.empty:
        return predictions

    try:
        odds = pd.read_parquet(odds_path)
        cols = set(odds.columns)

        if "player_name" in cols and "event_name" in cols:
            lowered = (tournament_name or "").lower()
            mask = odds["event_name"].str.lower().apply(
                lambda event: any(part in event for part in lowered.split() if len(part) > 3)
                or any(part in lowered for part in event.lower().split() if len(part) > 3)
            )
            odds_filtered = odds[mask].copy()
            # Do not fall back to every row in the file: a single-event odds
            # snapshot would otherwise attach Hero World Challenge prices to
            # unrelated tournaments whenever a player name overlaps.
            if odds_filtered.empty:
                return predictions
            odds_filtered = odds_filtered.rename(columns={"player_name": "player"})
        elif "player" in cols and "event_label" in cols:
            event_label = resolve_event_label(tournament_name)
            if not event_label:
                return predictions
            odds_filtered = odds[odds["event_label"] == event_label].copy()
            if odds_filtered.empty:
                return predictions
        else:
            return predictions

        if odds_filtered.empty:
            return predictions

        if "best_book" in odds_filtered.columns:
            odds_filtered["best_book"] = odds_filtered["best_book"].apply(_normalize_book)

        odds_filtered["player_key"] = odds_filtered["player"].apply(player_key)
        for column in ("dk_odds", "best_odds", "best_book", "avg_novig_prob"):
            if column not in odds_filtered.columns:
                odds_filtered[column] = None

        merged = predictions.copy()
        merged["player_key"] = merged["name"].apply(player_key)
        merge_cols = [c for c in ("player_key", "dk_odds", "best_odds", "best_book", "avg_novig_prob") if c in odds_filtered.columns]
        merged = merged.merge(odds_filtered[merge_cols], on="player_key", how="left").drop(columns=["player_key"])
        merged["edge_pp"] = (merged["win_probability"] - merged["avg_novig_prob"]) * 100

        def value_label(row: pd.Series) -> str:
            if pd.isna(row.get("avg_novig_prob")):
                return "–"
            edge = row["edge_pp"]
            return f"YES +{edge:.1f}pp" if edge > 0 else f"no ({edge:.1f}pp)"

        merged["value_bet"] = merged.apply(value_label, axis=1)
        return merged
    except Exception:
        return predictions


def prepare_predictions(frame: pd.DataFrame, tournament_name: str, *, enrich: bool = True) -> pd.DataFrame:
    """Add derived fields and market columns used by the React tables."""
    if frame is None:
        return pd.DataFrame()
    result = frame.copy()
    if enrich:
        result = enrich_predictions_with_odds(result, tournament_name)
    if "win_probability" in result.columns:
        result["top10_probability"] = 1 - (1 - pd.to_numeric(result["win_probability"], errors="coerce")) ** 10
    return result


def prediction_payload(
    frame: pd.DataFrame,
    *,
    record_type: str,
    display: str,
    tournament: str,
    year: int | None = None,
    tournament_id: Any = None,
    tournament_date: Any = None,
    cached: bool = False,
) -> dict[str, Any]:
    """Build one prediction JSON document."""
    data = prepare_predictions(frame, tournament)
    if not data.empty and "win_probability" in data.columns:
        probabilities = pd.to_numeric(data["win_probability"], errors="coerce").fillna(0).clip(lower=0)
        total = probabilities.sum()
        if total > 0:
            # A tournament has one winner. Historical model output is row-wise
            # and can sum well above 1; normalize it so the UI's field
            # probability, top-10 heuristic, and values are coherent.
            data["win_probability"] = probabilities / total
        data["top10_probability"] = 1 - (1 - data["win_probability"]) ** 10
    rows: list[dict[str, Any]] = []
    if not data.empty:
        for rank, (_, row) in enumerate(data.iterrows(), start=1):
            rows.append(
                {
                    "rank": rank,
                    "name": _text(row.get("name")) or "Unknown",
                    "win_probability": _n(row.get("win_probability")),
                    "top10_probability": _n(row.get("top10_probability")),
                    "owgr_rank_current": _n(row.get("owgr_rank_current")),
                    "tournament_rank": _n(row.get("tournament_rank")),
                    "dk_odds": _n(row.get("dk_odds")),
                    "best_odds": _n(row.get("best_odds")),
                    "best_book": _text(row.get("best_book")),
                    "avg_novig_prob": _n(row.get("avg_novig_prob")),
                    "edge_pp": _n(row.get("edge_pp")),
                    "value_bet": _text(row.get("value_bet")),
                    "withdrawn": bool(row.get("withdrawn")) if not pd.isna(row.get("withdrawn", False)) else False,
                    "sg_ott": _n(row.get("sg_ott", row.get("sg_off_tee_season"))),
                    "sg_app": _n(row.get("sg_app", row.get("sg_approach_season"))),
                    "sg_arg": _n(row.get("sg_arg", row.get("sg_around_green_season"))),
                    "sg_putt": _n(row.get("sg_putt", row.get("sg_putting_season"))),
                    "sg_total": _n(row.get("sg_total", row.get("sg_total_season"))),
                }
            )

    has_odds = bool(rows and any(row["avg_novig_prob"] is not None for row in rows))
    has_dk = bool(rows and any(row["dk_odds"] is not None for row in rows))
    field_probability = sum((row["win_probability"] or 0.0) for row in rows)

    return {
        "type": record_type,
        "display": display,
        "tournament": tournament,
        "year": year,
        "tournament_id": str(tournament_id) if tournament_id else None,
        "tournament_date": _iso(tournament_date),
        "cached": cached,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "field_size": len(rows),
        "field_probability": field_probability,
        "has_odds": has_odds,
        "has_dk": has_dk,
        "rows": rows,
    }


def export_predictions(out_dir: Path) -> dict[str, Any]:
    """Generate every historical and upcoming prediction document."""
    from models.predict_tournament import load_model, predict_field

    path = feature_path()
    if path is None:
        empty = {"historical": [], "upcoming": [], "defaultHistorical": None, "defaultUpcoming": None}
        write_json(out_dir / "predictions" / "index.json", empty)
        return empty

    features = pd.read_parquet(path)
    historical: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []

    model = feature_cols = None
    try:
        model, feature_cols = load_model()
    except Exception as exc:  # pragma: no cover - model is present in CI
        print(f"[export] model unavailable: {exc}")

    combos = features[["tournament", "year"]].dropna().drop_duplicates()
    for _, combo in combos.iterrows():
        tournament = str(combo["tournament"])
        year = int(combo["year"])
        field = features[(features["tournament"] == combo["tournament"]) & (features["year"] == combo["year"])].copy()
        if field.empty:
            continue
        key = cache_key(None, tournament, year)
        cached_path = DATA_DIR / "predictions_cache" / f"{key}.parquet"
        cached = cached_path.exists()
        if cached:
            try:
                predictions = pd.read_parquet(cached_path)
            except Exception:
                predictions = None
        else:
            predictions = None
        if predictions is None:
            if model is None or feature_cols is None:
                continue
            try:
                predictions = predict_field(field, model, feature_cols)
            except Exception as exc:
                print(f"[export] prediction failed for {tournament} {year}: {exc}")
                continue

        from utils.tournament_display import format_tournament_display

        display = f"{format_tournament_display(tournament)} ({year})"
        payload = prediction_payload(
            predictions,
            record_type="historical",
            display=display,
            tournament=tournament,
            year=year,
            cached=cached,
        )
        write_json(out_dir / "predictions" / "historical" / f"{key}.json", payload, compact=True)
        historical.append(
            {
                "key": key,
                "display": display,
                "tournament": tournament,
                "year": year,
                "fieldSize": payload["field_size"],
            }
        )

    # Upcoming events come from the same ESPN schedule feed the app used.
    try:
        from models.predict_upcoming import get_upcoming_tournaments, predict_upcoming_tournament

        events = get_upcoming_tournaments(days_ahead=90, force_refresh=True)
    except Exception as exc:
        print(f"[export] upcoming schedule unavailable: {exc}")
        events = pd.DataFrame()

    event_rows: list[dict[str, Any]] = []
    if events is not None and not events.empty:
        event_rows = events.to_dict("records")
    else:
        # A tournament in progress is not "upcoming" by the schedule definition,
        # but it is the most useful default when the next season is unpublished.
        try:
            from live.tournament_tracker import get_active_event_ids

            for event in get_active_event_ids():
                if event.get("active"):
                    event_rows.append(
                        {
                            "id": event.get("id"),
                            "name": event.get("name"),
                            "date": pd.Timestamp.now(tz="UTC"),
                            "activeFallback": True,
                        }
                    )
                    break
        except Exception as exc:
            print(f"[export] active event fallback unavailable: {exc}")

    from models.predict_upcoming import predict_upcoming_tournament

    for event in event_rows:
        name = str(event.get("name") or "")
        event_id = event.get("id")
        event_date = event.get("date")
        key = cache_key(event_id, name)
        cached_path = DATA_DIR / "predictions_cache" / f"{key}.parquet"
        cached = cached_path.exists()
        predictions = None
        if cached:
            try:
                predictions = pd.read_parquet(cached_path)
            except Exception:
                predictions = None
        if predictions is None:
            try:
                predictions = predict_upcoming_tournament(name, event_id, event_date)
            except Exception as exc:
                print(f"[export] upcoming prediction failed for {name}: {exc}")
                continue
        if predictions is None or predictions.empty:
            continue

        if event.get("activeFallback") and event_id:
            try:
                from live.tournament_tracker import get_leaderboard

                leaderboard = get_leaderboard(str(event_id))
                if leaderboard is not None and not leaderboard.empty and "name" in leaderboard.columns:
                    predictions = restrict_to_field(predictions, leaderboard["name"].tolist())
            except Exception as exc:
                print(f"[export] could not restrict {name} to the ESPN field: {exc}")

        date_text = pd.to_datetime(event_date, errors="coerce", utc=True)
        date_label = date_text.strftime("%b %d, %Y") if pd.notna(date_text) else ""
        display = f"{name} - {date_label}" if date_label else name
        payload = prediction_payload(
            predictions,
            record_type="upcoming",
            display=display,
            tournament=name,
            tournament_id=event_id,
            tournament_date=event_date,
            cached=True,
        )
        payload["active_fallback"] = bool(event.get("activeFallback"))
        write_json(out_dir / "predictions" / "upcoming" / f"{key}.json", payload, compact=True)
        upcoming.append(
            {
                "key": key,
                "display": display,
                "name": name,
                "id": str(event_id) if event_id else None,
                "date": _iso(event_date),
                "dateLabel": date_label,
                "hasOdds": payload["has_odds"],
                "fieldSize": payload["field_size"],
                "activeFallback": bool(event.get("activeFallback")),
            }
        )

    from utils.tournament_display import tournament_sort_key

    historical.sort(key=lambda item: (tournament_sort_key(item["display"].rsplit(" (", 1)[0]), -int(item["year"])))
    upcoming.sort(key=lambda item: (item.get("date") or "", item["display"]))

    index = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "historical": historical,
        "upcoming": upcoming,
        "defaultHistorical": historical[0]["key"] if historical else None,
        "defaultUpcoming": upcoming[0]["key"] if upcoming else None,
        "eventOptions": list(MAJOR_OPTIONS.keys()),
    }
    write_json(out_dir / "predictions" / "index.json", index)
    return index


# ── Model quality and backtesting ───────────────────────────────────────────


def export_model_quality(out_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "available": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall": None,
        "top_n": [],
        "calibration": None,
        "feature_importance": [],
        "feature_importance_short": [],
        "backtesting": {"rows": [], "years": []},
    }

    importance_path = MODEL_DIR / "feature_importance_v2.csv"
    if importance_path.exists():
        try:
            short = pd.read_csv(importance_path).head(20)
            short.columns = ["feature", "importance"]
            payload["feature_importance_short"] = records(short)
        except Exception:
            pass

    try:
        from models.evaluate_model_stats import (
            compute_calibration_bins,
            compute_overall_metrics,
            compute_top_n_accuracy,
            get_feature_importance,
            get_predictions,
            load_and_prepare_data,
            load_model_and_features,
        )

        model, feature_cols = load_model_and_features()
        _, validation, test, feature_cols = load_and_prepare_data(feature_cols)
        validation_proba, y_validation = get_predictions(model, validation, feature_cols)
        test_proba, y_test = get_predictions(model, test, feature_cols)

        overall = pd.DataFrame(
            {
                "Validation": compute_overall_metrics(y_validation, validation_proba),
                "Test": compute_overall_metrics(y_test, test_proba),
            }
        ).T
        payload["overall"] = {
            "rows": records(overall.reset_index().rename(columns={"index": "split"})),
            "validation": _clean(compute_overall_metrics(y_validation, validation_proba)),
            "test": _clean(compute_overall_metrics(y_test, test_proba)),
        }

        top_n = compute_top_n_accuracy(test, test_proba, feature_cols)
        payload["top_n"] = records(top_n)

        calibration, ece = compute_calibration_bins(y_test, test_proba, n_bins=10)
        payload["calibration"] = {"rows": records(calibration), "ece": _n(ece)}

        importance = get_feature_importance(model, feature_cols)
        payload["feature_importance"] = records(importance.head(20))

        # Backtesting: actual winner in the model's top-N, grouped by year.
        combined = pd.concat([validation, test], ignore_index=True)
        backtest_rows: list[dict[str, Any]] = []
        for year, year_frame in combined.groupby("year"):
            proba, truth = get_predictions(model, year_frame, feature_cols)
            scored = year_frame.copy()
            scored["_p"] = proba
            scored["_w"] = truth
            for n in (1, 3, 5, 10, 20):
                hits = total = 0
                for _, tournament_frame in scored.groupby("tournament"):
                    if tournament_frame["_w"].sum() == 0:
                        continue
                    top = tournament_frame["_p"].nlargest(n).index
                    hits += int(tournament_frame.loc[tournament_frame.index.isin(top), "_w"].sum() > 0)
                    total += 1
                if total:
                    backtest_rows.append({"year": int(year), "topN": f"Top {n}", "accuracy": hits / total})
        payload["backtesting"] = {
            "rows": _clean(backtest_rows),
            "years": sorted({row["year"] for row in backtest_rows}),
        }

        payload["available"] = True
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"

    write_json(out_dir / "model_quality.json", payload)
    return payload


# ── Feature explorer ────────────────────────────────────────────────────────


def _eastern_display(values: pd.Series) -> list[str | None]:
    stamps = pd.to_datetime(values, errors="coerce", utc=True)
    converted = stamps.dt.tz_convert("America/New_York")
    return [
        None if pd.isna(value) else value.strftime("%Y-%m-%d")
        for value in converted
    ]


def export_features(out_dir: Path) -> dict[str, Any]:
    path = feature_path()
    if path is None:
        write_json(out_dir / "features" / "index.json", {"summary": None, "years": [], "tournamentsByYear": {}, "players": []})
        return {}

    frame = pd.read_parquet(path)
    years = sorted(int(year) for year in frame["year"].dropna().unique())
    has_owgr = "owgr_rank_current" in frame.columns
    owgr_coverage = float(frame["owgr_rank_current"].notna().mean()) if has_owgr else 0.0

    tournaments_by_year: dict[str, list[str]] = {}
    for year in years:
        tournaments_by_year[str(year)] = sorted(
            str(value) for value in frame.loc[frame["year"] == year, "tournament"].dropna().unique()
        )

    players = sorted(
        (str(value) for value in frame["name"].dropna().astype(str).unique()),
        key=lambda value: value.lower(),
    )

    leaderboard = frame.dropna(subset=["prior_avg_score"]).nsmallest(10, "prior_avg_score")[
        ["name", "prior_avg_score", "prior_count"]
    ].drop_duplicates()

    index = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "rows": int(len(frame)),
            "years": years,
            "players": int(frame["player_id"].nunique()) if "player_id" in frame.columns else int(frame["name"].nunique()),
            "hasOwgr": has_owgr,
            "owgrCoverage": owgr_coverage,
        },
        "years": years,
        "tournamentsByYear": tournaments_by_year,
        "players": players,
        "leaderboard": records(leaderboard.rename(columns={"name": "player", "prior_avg_score": "priorAvgScore", "prior_count": "previousTournaments"})),
    }
    write_json(out_dir / "features" / "index.json", index)

    for year in years:
        subset = frame[frame["year"] == year].copy()
        if "date" in subset.columns:
            subset["dateDisplay"] = _eastern_display(subset["date"])
        subset["date"] = [None if pd.isna(value) else pd.to_datetime(value, errors="coerce", utc=True).isoformat() for value in subset["date"]] if "date" in subset.columns else None
        keep = [column for column in PERFORMANCE_COLUMNS if column in subset.columns]
        keep += [column for column in ("dateDisplay",) if column in subset.columns]
        write_json(
            out_dir / "features" / f"{year}.json",
            {"year": year, "table": columnar(subset, keep)},
            compact=True,
        )

    return index


# ── Player & course analytics ───────────────────────────────────────────────


def export_player_course(out_dir: Path) -> dict[str, Any]:
    path = feature_path()
    if path is None:
        write_json(out_dir / "player_course" / "index.json", {"tournaments": [], "majorsByPlayer": {}})
        return {}

    frame = pd.read_parquet(path)
    tournaments = sorted(str(value) for value in frame["tournament"].dropna().unique())
    majors = frame[frame.get("is_major", pd.Series(0, index=frame.index)).fillna(0).astype(int) == 1].copy()

    majors_by_player: dict[str, list[dict[str, Any]]] = {}
    for _, row in majors.iterrows():
        name = _text(row.get("name"))
        if not name:
            continue
        majors_by_player.setdefault(name, []).append(
            {
                "year": _i(row.get("year")),
                "tournament": _text(row.get("tournament")),
                "tournament_rank": _n(row.get("tournament_rank")),
            }
        )
    for values in majors_by_player.values():
        values.sort(key=lambda item: (item["year"] or 0), reverse=True)

    columns = [
        "name",
        "year",
        "date",
        "tournament_rank",
        "numeric_total_score",
        "sg_total_season",
        "sg_off_tee_season",
        "sg_approach_season",
        "sg_around_green_season",
        "sg_putting_season",
        "driving_distance_season",
        "driving_accuracy_season",
        "gir_pct_season",
        "owgr_rank_current",
        "course_history_avg_score",
        "course_avg_finish_l5",
        "is_major",
    ]

    index_rows = []
    for tournament in tournaments:
        field = frame[frame["tournament"] == tournament].copy()
        field["date"] = [None if pd.isna(value) else pd.to_datetime(value, errors="coerce", utc=True).isoformat() for value in field["date"]]
        keep = [column for column in columns if column in field.columns]
        key = tournament_slug(tournament)
        write_json(
            out_dir / "player_course" / f"{key}.json",
            {"tournament": tournament, "table": columnar(field, keep)},
            compact=True,
        )
        index_rows.append(
            {
                "key": key,
                "name": tournament,
                "rows": int(len(field)),
                "hasSG": all(column in field.columns for column in ("sg_off_tee_season", "sg_approach_season", "sg_around_green_season", "sg_putting_season")),
                "hasDriving": "driving_distance_season" in field.columns,
            }
        )

    index = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tournaments": index_rows,
        "majorsByPlayer": majors_by_player,
    }
    write_json(out_dir / "player_course" / "index.json", index)
    return index


# ── Live leaderboard ────────────────────────────────────────────────────────


def export_live(out_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "events": [],
        "active": [],
        "leaderboards": {},
        "trajectories": {},
        "error": None,
    }
    try:
        from live.tournament_tracker import TRAJECTORY_DIR, get_active_event_ids, get_leaderboard

        events = get_active_event_ids()
        payload["events"] = _clean(events)
        for event in events:
            if not event.get("active"):
                continue
            event_id = str(event.get("id"))
            payload["active"].append({"id": event_id, "name": event.get("name")})
            scores = get_leaderboard(event_id)
            if scores is not None and not scores.empty:
                payload["leaderboards"][event_id] = records(scores)
            trajectory = TRAJECTORY_DIR / f"{event_id}.parquet"
            if trajectory.exists():
                try:
                    payload["trajectories"][event_id] = records(pd.read_parquet(trajectory))
                except Exception:
                    pass
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"

    write_json(out_dir / "live.json", payload)
    return payload


# ── Performance, OWGR and futures ───────────────────────────────────────────


def export_performance(out_dir: Path) -> dict[str, Any]:
    from utils.performance import load_picks_history, roi_summary, settlement_report

    history = settlement_report(load_picks_history())
    summary = roi_summary(history)
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": _clean(summary),
        "history": records(history),
        "owgr": None,
        "futures": [],
    }

    owgr_path = DATA_DIR / "owgr_rankings.parquet"
    if owgr_path.exists():
        try:
            owgr = pd.read_parquet(owgr_path)
            rank_col = next((column for column in ("rank", "owgr_rank", "rank_this_week", "ranking") if column in owgr), None)
            date_col = next((column for column in ("date", "ranking_date", "week_date", "date_str") if column in owgr), None)
            name_col = next((column for column in ("player", "name", "player_name") if column in owgr), None)
            has_week = {"source_year", "source_week"}.issubset(owgr.columns)
            if rank_col and name_col and (date_col or has_week):
                keep = [name_col, rank_col]
                if date_col:
                    keep.append(date_col)
                if has_week:
                    keep += ["source_year", "source_week"]
                data = owgr[keep].copy()
                data = data.rename(columns={name_col: "name", rank_col: "rank", date_col: "date"} if date_col else {name_col: "name", rank_col: "rank"})
                data["name"] = data["name"].astype(str).str.replace(r"\s+N$", "", regex=True)
                data["rank"] = pd.to_numeric(data["rank"], errors="coerce")
                parsed_date = pd.to_datetime(data["date"], errors="coerce", utc=True) if date_col else pd.Series(pd.NaT, index=data.index)
                if has_week:
                    weeks = (
                        data["source_year"].astype("Int64").astype(str)
                        + "-W"
                        + data["source_week"].astype("Int64").astype(str).str.zfill(2)
                        + "-0"
                    )
                    week_date = pd.to_datetime(weeks, format="%Y-W%U-%w", errors="coerce", utc=True)
                    parsed_date = parsed_date.fillna(week_date)
                data["date"] = parsed_date.dt.date
                data = data.dropna(subset=["name", "date", "rank"])
                top = data[data["rank"] <= 50]
                latest_date = top["date"].max()
                latest = top[top["date"] == latest_date].nsmallest(50, "rank")
                names = list(dict.fromkeys(latest["name"].astype(str)))
                dates = sorted(top["date"].unique())
                lookup = {(str(row["name"]), row["date"]): float(row["rank"]) for _, row in top.iterrows()}
                series = []
                for name in names:
                    values = [lookup.get((name, day)) for day in dates]
                    series.append({"name": name, "ranks": values})
                payload["owgr"] = {
                    "dates": [day.isoformat() for day in dates],
                    "players": series,
                }
        except Exception as exc:
            payload["owgrError"] = f"{type(exc).__name__}: {exc}"

    futures_path = DATA_DIR / "futures_prices.parquet"
    if futures_path.exists():
        try:
            payload["futures"] = records(pd.read_parquet(futures_path).tail(2000))
        except Exception:
            pass

    write_json(out_dir / "performance.json", payload)
    return payload


# ── Value bets ──────────────────────────────────────────────────────────────


def export_value_bets(out_dir: Path) -> dict[str, Any]:
    odds_path = DATA_DIR / "odds_consensus_latest.parquet"
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "oddsAvailable": odds_path.exists(),
        "oddsUpdatedAt": None,
        "options": MAJOR_OPTIONS,
        "events": {},
    }
    if not odds_path.exists():
        write_json(out_dir / "value_bets.json", payload)
        return payload

    try:
        payload["oddsUpdatedAt"] = datetime.fromtimestamp(odds_path.stat().st_mtime, tz=timezone.utc).isoformat()
    except Exception:
        pass

    try:
        from tools.odds_comparison import build_comparison, load_model_predictions, load_odds

        for label in ("masters", "pga_champ", "us_open", "open"):
            try:
                predictions = load_model_predictions(label)
                odds = load_odds(label)
                comparison = build_comparison(predictions, odds)
                keep = [
                    "event_label",
                    "name",
                    "model_prob",
                    "avg_novig_prob",
                    "edge_pp",
                    "dk_odds",
                    "best_odds",
                    "best_book",
                    "half_kelly_pct",
                ]
                payload["events"][label] = {"rows": records(comparison, keep)}
            except Exception as exc:
                payload["events"][label] = {"rows": [], "error": f"{type(exc).__name__}: {exc}"}

        all_rows = []
        for label in ("masters", "pga_champ", "us_open", "open"):
            all_rows.extend(payload["events"].get(label, {}).get("rows", []))
        payload["events"]["all"] = {"rows": all_rows}
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"

    write_json(out_dir / "value_bets.json", payload)
    return payload


# ── Tournament intelligence ─────────────────────────────────────────────────


def _case_insensitive_lookup(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    lowered = (key or "").strip().lower()
    for name, value in mapping.items():
        if str(name).strip().lower() == lowered and isinstance(value, dict):
            return value
    return {}


def export_intelligence(out_dir: Path) -> dict[str, Any]:
    path = feature_path()
    metadata = {}
    metadata_path = DATA_DIR / "course_metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}

    tournaments: list[str] = []
    overviews: dict[str, Any] = {}
    if path is not None:
        frame = pd.read_parquet(path)
        tournaments = sorted(str(value) for value in frame["tournament"].dropna().unique())
        for tournament in tournaments:
            subset = frame[frame["tournament"] == tournament]
            winners = subset[subset.get("tournament_rank", pd.Series(dtype=float)).eq(1)].copy()
            if "year" in winners.columns:
                winners = winners.sort_values("year", ascending=False)
            meta = _case_insensitive_lookup(metadata, tournament)
            course_bits = []
            if meta.get("course_type"):
                course_bits.append(str(meta["course_type"]).title())
            if meta.get("yardage"):
                course_bits.append(f"{int(meta['yardage']):,} yd")
            course = meta.get("course") or meta.get("name") or (" · ".join(course_bits) if course_bits else None)
            purse = meta.get("purse")
            if not purse and meta.get("purse_tier"):
                purse = f"Purse tier {meta['purse_tier']}"
            overviews[tournament] = {
                "course": course,
                "purse": purse,
                "fieldSize": int(subset[["year", "name"]].drop_duplicates().shape[0])
                if {"year", "name"}.issubset(subset.columns)
                else int(len(subset)),
                "recentWinners": records(winners.head(5), ["year", "name", "tournament_rank"]),
            }

    # Forecast scenarios are pre-computed nightly, including a fallback block
    # for tournaments that are not in the Open-Meteo coordinate catalogue.
    weather: dict[str, Any] = {}
    try:
        from utils.tournament_weather import TOURNAMENT_COORDS, fetch_tournament_weather, wave_scenarios

        dates = [str((datetime.now(timezone.utc) + pd.Timedelta(days=offset)).date()) for offset in range(4)]
        courses = list(TOURNAMENT_COORDS.keys()) + ["__fallback__"]
        from concurrent.futures import ThreadPoolExecutor

        def scenarios(course: str) -> tuple[str, list[dict[str, Any]]]:
            actual = "Augusta National" if course == "__fallback__" else course
            return course, records(wave_scenarios(fetch_tournament_weather(actual, dates)))

        with ThreadPoolExecutor(max_workers=5) as pool:
            for course, rows in pool.map(scenarios, courses):
                weather[course] = rows
    except Exception as exc:
        weather["error"] = f"{type(exc).__name__}: {exc}"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tournaments": tournaments,
        "overviews": overviews,
        "weather": weather,
        "courseWeights": {
            "default": {"sg_ott": 0.25, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.20},
            "Augusta National": {"sg_ott": 0.30, "sg_app": 0.40, "sg_arg": 0.15, "sg_putt": 0.15},
            "Pebble Beach": {"sg_ott": 0.20, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.25},
            "Muirfield": {"sg_ott": 0.25, "sg_app": 0.40, "sg_arg": 0.20, "sg_putt": 0.15},
            "Carnoustie": {"sg_ott": 0.30, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.15},
            "Torrey Pines (South)": {"sg_ott": 0.25, "sg_app": 0.35, "sg_arg": 0.20, "sg_putt": 0.20},
        },
    }
    write_json(out_dir / "intelligence.json", payload)
    return payload


# ── Meta ────────────────────────────────────────────────────────────────────


def export_meta(out_dir: Path, *, predictions: dict[str, Any] | None = None) -> dict[str, Any]:
    path = feature_path()
    summary: dict[str, Any] = {}
    if path is not None:
        available = set(pd.read_parquet(path).columns)
        columns = [column for column in ("year", "name", "player_id") if column in available]
        frame = pd.read_parquet(path, columns=columns)
        summary = {
            "rows": int(len(frame)),
            "years": sorted(int(year) for year in frame["year"].dropna().unique()) if "year" in frame else [],
            "players": int(frame["player_id"].nunique()) if "player_id" in frame.columns else int(frame["name"].nunique()),
        }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "modelAvailable": (MODEL_DIR / "winner_predictor_v2.joblib").exists(),
        "oddsAvailable": (DATA_DIR / "odds_consensus_latest.parquet").exists(),
        "featureFile": path.name if path else None,
        "data": summary,
        "predictions": {
            "historical": len((predictions or {}).get("historical", [])),
            "upcoming": len((predictions or {}).get("upcoming", [])),
        },
    }
    write_json(out_dir / "meta.json", payload)
    return payload


def export_all(out_dir: Path | str = ROOT / "web" / "public" / "data") -> dict[str, Any]:
    """Run every exporter and return a summary of document sizes."""
    import shutil

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # Generated-only tree: remove stale shards so a renamed tournament cannot
    # leave an orphaned document behind.
    for generated in ("predictions", "features", "player_course"):
        target = destination / generated
        if target.exists():
            shutil.rmtree(target)

    predictions = export_predictions(destination)
    export_model_quality(destination)
    export_features(destination)
    export_player_course(destination)
    export_live(destination)
    export_performance(destination)
    export_value_bets(destination)
    export_intelligence(destination)
    export_meta(destination, predictions=predictions)

    files = sorted(destination.rglob("*.json"))
    return {
        "out_dir": str(destination),
        "files": len(files),
        "bytes": sum(file.stat().st_size for file in files),
        "predictions": {
            "historical": len(predictions.get("historical", [])),
            "upcoming": len(predictions.get("upcoming", [])),
        },
    }
