# Fairway Oracle

⛳ **PGA Tournament Winner Predictions for Smarter Betting**

Fairway Oracle is a data-driven platform that predicts PGA Tour tournament winners using machine learning models trained on 5–10 years of historical data. It compares model probabilities against market odds to surface value, and presents the results in a fast static React site designed for Cloudflare Pages.

> **No Streamlit server.** The front end is a static Vite/React bundle. Python remains the data and modelling pipeline; a nightly GitHub Actions workflow exports the model output to JSON under `web/public/data/`.

---

## Features

- **Tournament Predictions** — Top-N winner probabilities for upcoming and historical PGA events, with OWGR context and actual finishes.
- **Value Bet Detection** — Model win probability vs. market no-vig implied probability, edge in percentage points, and half-Kelly stake sizing.
- **Player Analytics** — Strokes Gained, form trends, course history, world-ranking data, course fit, and major championship history.
- **Model Diagnostics** — Feature importance, AUC/log-loss/Brier metrics, calibration bins, Top-N accuracy, and year-by-year backtesting.
- **Tournament Intelligence** — Active field metrics, data-coverage gates, recent winners, weather-wave scenarios, each-way and Pick 6 calculators, long-shot candidates, and head-to-head matchups.
- **Player Stats & Features** — Dedicated player/field explorer with year, tournament, and player filters, form/course trends, and CSV/PDF exports.
- **Live Leaderboard** — ESPN leaderboard snapshots, indicative cut line, and win-probability trajectories.
- **Performance & Futures** — Paper-pick ledger, ROI/CLV/drawdown, Top-50 OWGR movement with a player filter, and timestamped futures prices.
- **Data Dictionary** — In-app definitions for calculator results, course fit, and every feature-explorer column.
- **Static, nightly-updated data** — Cloudflare Pages serves the site; GitHub Actions refreshes predictions, odds, rankings, leaderboards, and JSON exports. Data currently covers the 2018–2026 seasons.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Front end | React 18 + TypeScript + Vite |
| Charts | Recharts |
| Icons | Lucide + Bootstrap Icons |
| Exports | CSV (browser) + PDF (jsPDF/AutoTable) |
| Styling | Hand-authored responsive CSS |
| Hosting | Cloudflare Pages (static) |
| Static data | JSON exported from Parquet/model artifacts |
| Language / pipeline | Python 3.10+ |
| ML models | scikit-learn, XGBoost, LightGBM, PyTorch |
| Data storage | Parquet |
| Scheduling | GitHub Actions / cron |

---

## Quick Start

### 1. Python data pipeline

```powershell
python -m venv venv
& venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Populate or refresh the data:

```powershell
python scrapers/espn_golf.py --start 2018 --end 2026
python tools/update_owgr_weekly.py            # latest OWGR PDF via content API
python features/apply_player_ids.py           # must run before feature building
python features/build_features.py             # auto-merges every espn_pga_YYYY file
python features/build_owgr_features.py
python features/build_extended_features.py
python models/train_improved_model.py
```

`build_features.py` automatically merges all per-season `data_files/espn_pga_YYYY.parquet` files, so a newly scraped season is included without maintaining a separate combined file.

### 2. Export the static data

```powershell
python scripts/pregenerate_predictions.py --days-ahead 90
python scripts/export_site_data.py
```

This writes `web/public/data/` (predictions, model quality, feature shards, player/course shards, live leaderboard, performance, value bets, and tournament intelligence). The export is deterministic and safe to commit.

The Player Stats & Features page exports the full filtered dataset as CSV (all displayed columns) or a readable 12-column PDF report.

### 3. Run the React site

```powershell
cd web
npm install
npm run dev          # http://localhost:5173
```

Production build:

```powershell
npm run typecheck
npm test
npm run build        # emits web/dist
npm run preview
```

---

## Project Structure

```
golf-predictions/
├── web/                          # Static React site (Cloudflare Pages)
│   ├── src/
│   │   ├── pages/                # Predictions, Live, Player & Course, Features, Dictionary, Performance
│   │   ├── components/           # Layout, icons, tables, charts, tabs, expanders
│   │   └── lib/                  # typed data loader, formatting, stats helpers
│   ├── public/data/              # Generated JSON (committed by nightly workflows)
│   ├── public/_redirects         # SPA fallback for Cloudflare Pages
│   ├── public/_headers           # Cache and security headers
│   └── wrangler.toml
├── scripts/
│   ├── export_site_data.py       # CLI: write web/public/data/*
│   └── pregenerate_predictions.py
├── utils/                        # Shared pricing, course-fit, probability helpers
├── data_files/                   # Scraped Parquet, odds, rankings, logo
├── models/                       # Training, prediction, calibration
├── features/                     # Feature engineering
├── scrapers/                     # ESPN, OWGR, RotoWire, PGA Tour
├── live/                         # ESPN leaderboard tracker
├── monitoring/                   # Alerts
└── tests/                        # Python tests + static-site contract tests
```

The Python package layout is unchanged: `models/`, `features/`, `scrapers/`, `live/`, `utils/`, `monitoring/`, `evaluation/`, `betting/`, and `data_files/`.

---

## Data Flow

1. **Schedule/Results**: `scrapers/espn_golf.py` → ESPN Golf API → player stats, tournament results, schedules.
2. **World rankings**: `tools/update_owgr_weekly.py` → OWGR content API → ranking PDF → `owgr_rankings*.parquet`.
3. **Feature matrix**: `features/build_*.py` → player history, strokes gained, course history, OWGR merge → Parquet.
4. **Training**: `models/train_improved_model.py` → XGBoost + LightGBM → win probabilities.
5. **Predictions**: `scripts/pregenerate_predictions.py` and `models/predict_upcoming.py` → prediction cache.
6. **Odds**: `scrapers/rotowire_odds.py` → consensus market prices and no-vig probabilities.
7. **Static export**: `scripts/export_site_data.py` → `web/public/data/**/*.json`.
8. **Front end**: React reads JSON from `/data/` and renders tables, charts, calculators, and CSV/PDF exports entirely in the browser.

---

## Nightly GitHub Actions

The workflow **Update Static Site Data** runs nightly and:

1. Installs Python dependencies.
2. Refreshes ESPN results, OWGR rankings (content API), RotoWire odds, and the prediction cache.
3. Rebuilds features in the correct order: player IDs, base features, OWGR features, extended features.
4. Runs `python scripts/export_site_data.py`.
5. Commits updated Parquet/model artifacts and `web/public/data/**` with `[skip ci]`.

Existing data workflows (`Weekly Data Pipeline`, `Refresh Tournament Odds`, `Pre-generate Predictions Cache`, `Update OWGR Rankings Weekly`) also run the export step so the static site never lags an upstream artifact.

The workflow **Web CI** typechecks, unit-tests, and builds the React app on every pull request and push.

---

## Deploying to Cloudflare Pages

### Option A — Cloudflare Pages Git integration (recommended)

Create a Pages project connected to this repository with:

| Setting | Value |
|---|---|
| Root directory | `web` |
| Build command | `npm ci && npm run build` |
| Build output directory | `dist` |
| Node version | 20 or newer |

`web/public/_redirects` provides the SPA fallback (`/* /index.html 200`), and `web/public/_headers` sets cache/security headers. Nightly commits to `web/public/data` trigger a fresh Pages deployment automatically.

### Option B — GitHub Actions deploy

Add repository secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. The **Deploy Web to Cloudflare Pages** workflow builds `web/` and runs:

```bash
npx wrangler pages deploy dist --project-name=fairway-oracle
```

`web/wrangler.toml` pins `pages_build_output_dir = "dist"`.

---

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `ODDS_API_KEY` | The Odds API — legacy DraftKings golf odds | Optional (RotoWire is the default odds source) |

No secrets are required to build or serve the static site.

---

## Data Sources

All data is sourced from free, public APIs and websites:

- **PGA Tour Stats** (pgatour.com) — Strokes Gained, driving, putting
- **ESPN Golf API** (espn.com) — Tournament results, schedules, leaderboards
- **OWGR** (owgr.com) — World golf rankings via the public content API
- **Open-Meteo** (open-meteo.com) — Weather scenarios (no API key)
- **RotoWire** — Tournament winner market prices

See [docs/02_data_sources.md](docs/02_data_sources.md) for details. Field definitions for the betting calculators, course fit, and feature explorer are in the [Data Dictionary](docs/DATA_DICTIONARY.md).

---

## Tests

```powershell
python -m pytest -q
cd web
npm test
npm run typecheck
npm run build
```

Python tests cover the data/model helpers, OWGR lookups, and the static-site contract: generated JSON is complete, the 2026 season is included, historical probabilities are normalized, and no Streamlit code or dependency remains. Browser tests cover course-fit/course-weight helpers and the betting calculators.

---

## Roadmap

The project follows a phased development plan:

| Phase | Focus |
|-------|-------|
| [Short-Term](docs/05_short_term_plan.md) | MVP scraping, features, baseline model |
| [Medium-Term](docs/06_medium_term_plan.md) | Advanced models, odds integration, value bets |
| [Long-Term](docs/07_long_term_plan.md) | Deep learning, live tracking, production deployment |

See [docs/01_roadmap_overview.md](docs/01_roadmap_overview.md) for the full vision.

---

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
