from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from utils.site_exports import columnar, player_key, prediction_payload, restrict_to_field

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "web" / "public" / "data"
WEB_SRC = ROOT / "web" / "src"


def _load(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def test_no_python_file_imports_streamlit():
    offenders = []
    for path in ROOT.rglob("*.py"):
        if any(part in {"node_modules", ".git", "__pycache__", "venv", ".venv"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"\bimport\s+streamlit\b|\bfrom\s+streamlit\b|\bst\.set_page_config\b", text):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"Streamlit imports remain: {offenders}"


def test_streamlit_frontend_files_are_gone():
    assert not (ROOT / "predictions.py").exists()
    assert not (ROOT / "footer.py").exists()
    assert not (ROOT / "pages").exists()
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "streamlit" not in requirements
    assert "plotly" not in requirements


def test_react_app_has_footer_branding_and_routes():
    layout = (WEB_SRC / "components" / "Layout.tsx").read_text(encoding="utf-8")
    for label in (
        "Tournament Predictions",
        "Live Leaderboard",
        "Player & Course",
        "Player Stats & Features",
        "Performance & Futures",
        "Data Dictionary",
    ):
        assert label in layout
    assert "Betting Oracle" in layout
    app = (WEB_SRC / "App.tsx").read_text(encoding="utf-8")
    for route in ('path="live"', 'path="analytics"', 'path="features"', 'path="dictionary"', 'path="performance"'):
        assert route in app
    assert (WEB_SRC / "pages" / "DataDictionaryPage.tsx").exists()
    package = _load(ROOT / "web" / "package.json")
    assert package["scripts"]["build"]
    assert package["scripts"]["test"]


def test_prediction_payload_normalizes_historical_field():
    frame = pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "win_probability": [0.6, 0.4, 0.2],
            "owgr_rank_current": [1, 2, 3],
            "tournament_rank": [1, 2, 3],
        }
    )
    payload = prediction_payload(
        frame,
        record_type="historical",
        display="Test Event (2025)",
        tournament="Nonexistent Test Event",
        year=2025,
    )
    total = sum(row["win_probability"] for row in payload["rows"])
    assert abs(total - 1.0) < 1e-6
    assert payload["field_probability"] == payload["field_probability"]  # not NaN
    assert all(0 <= row["top10_probability"] <= 1 for row in payload["rows"])


def test_player_key_normalizes_accents_and_owgr_suffix():
    assert player_key("Rory McIlroy N") == player_key("Rory McIlroy")
    assert player_key("Ludvig Åberg") == player_key("Ludvig Aberg")
    assert player_key("J.J. Spaun") == player_key("J J Spaun")


def test_restrict_to_field_filters_non_entrants_and_renormalizes():
    frame = pd.DataFrame(
        {
            "name": ["Scottie Scheffler", "Collin Morikawa", "Xander Schauffele", "Ludvig Åberg"],
            "win_probability": [0.4, 0.3, 0.2, 0.1],
        }
    )
    field = ["Scottie Scheffler", "Xander Schauffele", "Ludvig Aberg"]
    filtered = restrict_to_field(frame, field)
    assert list(filtered["name"]) == ["Scottie Scheffler", "Xander Schauffele", "Ludvig Åberg"]
    payload = prediction_payload(
        filtered,
        record_type="upcoming",
        display="Test Event",
        tournament="Nonexistent Test Event",
    )
    assert abs(sum(row["win_probability"] for row in payload["rows"]) - 1) < 1e-6


def test_restrict_to_field_is_a_noop_for_tiny_or_empty_fields():
    frame = pd.DataFrame({"name": ["A", "B"], "win_probability": [0.6, 0.4]})
    assert restrict_to_field(frame, []) is frame
    assert restrict_to_field(frame, ["Only One"]) is frame


def test_columnar_round_trip_shape():
    frame = pd.DataFrame({"name": ["A", "B"], "value": [1.0, None]})
    table = columnar(frame, ["name", "value"])
    assert table["columns"] == ["name", "value"]
    assert table["rows"] == [["A", 1.0], ["B", None]]


def test_site_export_includes_2026_and_dedicated_features_page():
    features = _load(DATA / "features" / "index.json")
    index = _load(DATA / "predictions" / "index.json")
    assert 2026 in features["summary"]["years"]
    assert "2026" in features["tournamentsByYear"]
    assert features["tournamentsByYear"]["2026"]
    assert any(option["year"] == 2026 for option in index["historical"])
    assert (WEB_SRC / "pages" / "FeaturesPage.tsx").exists()


def test_exported_site_data_is_complete():
    meta = _load(DATA / "meta.json")
    index = _load(DATA / "predictions" / "index.json")
    quality = _load(DATA / "model_quality.json")
    features = _load(DATA / "features" / "index.json")
    live = _load(DATA / "live.json")
    performance = _load(DATA / "performance.json")
    value_bets = _load(DATA / "value_bets.json")
    intelligence = _load(DATA / "intelligence.json")

    assert meta["data"]["rows"] > 0
    assert len(index["historical"]) > 100
    assert quality["available"] is True
    assert features["summary"]["rows"] > 0
    assert len(features["players"]) > 200
    assert "leaderboards" in live
    assert "summary" in performance
    assert "events" in value_bets
    assert len(intelligence["tournaments"]) > 50

    # Every prediction document referenced by the index must exist and parse.
    for option in index["historical"][:5] + index["upcoming"][:2]:
        folder = "historical" if "tournament" in option else "upcoming"
        document = _load(DATA / "predictions" / folder / f"{option['key']}.json")
        assert document["rows"], option["key"]
        assert all(row["name"] for row in document["rows"])
