> **AI Onboarding Guide** — See also `copilot-instructions.md` in the repo root for coding conventions.

# Golf Predictions — Site Summary

## What This App Does

Fairway Oracle is a static analytics site for PGA Tour betting predictions. Python trains XGBoost/LightGBM models on strokes-gained stats and player history; a nightly GitHub Actions workflow exports predictions, market edges, model diagnostics, course/player analytics, and live leaderboards to JSON. The React front end is hosted on Cloudflare Pages and does all rendering and interaction in the browser.

## Quick Start

```bash
# 1. Python pipeline / data export
python scripts/pregenerate_predictions.py --days-ahead 90
python scripts/export_site_data.py

# 2. Run the React site
cd web
npm install
npm run dev
```

Nightly GitHub Actions refresh player stats, tournament data, rankings, and odds, then re-export `web/public/data/` and commit it. For manual refresh, run the scraper/feature scripts and `python scripts/export_site_data.py`.

## Tech Stack

| Layer | Technology |
|---|---|
| UI | React 18 + TypeScript + Vite |
| Charts | Recharts |
| Icons | Lucide |
| Hosting | Cloudflare Pages (static) |
| Static data | JSON generated from Parquet/model artifacts |
| ML | XGBoost + LightGBM ensemble, Optuna hyperparameter tuning |
| Data sources | ESPN Golf API, OWGR (world rankings), PGA Tour SG stats, RotoWire odds |
| Data storage | Parquet |
| Scheduling | GitHub Actions |

## Key Files

| File | Purpose |
|---|---|
| `web/src/pages/PredictionsPage.tsx` | Main predictions, model diagnostics, value bets, intelligence hub |
| `web/src/pages/LivePage.tsx` | Static ESPN leaderboard snapshots and trajectories |
| `web/src/pages/PlayerCoursePage.tsx` | Course DNA, course fit, player cards, majors |
| `web/src/pages/FeaturesPage.tsx` | Player/field explorer with year, event, and player filters |
| `web/src/pages/PerformancePage.tsx` | Ledger, OWGR movement with player filter, futures |
| `scripts/export_site_data.py` | CLI entry point for static JSON export |
| `utils/site_exports.py` | All export logic and JSON schemas |
| `docs/DATA_DICTIONARY.md` | Field definitions for calculators, course fit, and feature columns |
| `scrapers/espn_golf.py` | ESPN Golf API: PGA schedules, leaderboards, player stats |
| `features/build_features.py` | Feature engineering: player history, OWGR merge, SG stats |
| `features/build_owgr_features.py` | World golf rankings feature builder |
| `models/train_improved_model.py` | XGBoost + LightGBM training, Optuna tuning |
| `live/tournament_tracker.py` | Live round-by-round leaderboard updates |
| `web/public/data/` | Committed static JSON consumed by the site |

## Data Flow

1. **Schedule/Results**: `scrapers/espn_golf.py` → ESPN Golf API → player stats, upcoming tournaments
2. **World rankings**: `features/build_owgr_features.py` → OWGR (scraped) → ranking features
3. **Feature matrix**: `features/build_features.py` → player history, strokes gained, course history, OWGR merge → Parquet
4. **Training**: `models/train_improved_model.py` → XGBoost + LightGBM → win% / top-5 / top-20 models
5. **Predictions**: `scripts/pregenerate_predictions.py` → `data_files/predictions_cache/`
6. **Value bets**: model probability vs market no-vig implied probability → edge per player
7. **Static export**: `utils/site_exports.py` / `scripts/export_site_data.py` → `web/public/data/**/*.json`
8. **UI**: React loads JSON and renders predictions, live leaderboard, analytics, and performance surfaces

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `ODDS_API_KEY` | The Odds API — legacy DraftKings golf odds | Optional (RotoWire is the default odds source) |

## Deployment

- Cloudflare Pages project root: `web`
- Build command: `npm ci && npm run build`
- Output: `dist`
- SPA fallback: `web/public/_redirects` (`/* /index.html 200`)
- Optional GitHub Actions deploy: `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`

## Critical Conventions

- Strokes gained categories (SG: Off-Tee, Approach, Around-Green, Putting) are the most predictive features — always include them
- Course history features (course_avg_finish_l5) are high-value but require sufficient historical data per player-course pair
- Use `pathlib.Path` for all Python file paths
- Keep `utils/site_exports.py` Streamlit-free; it is the contract between the Python pipeline and the static UI
- Historical prediction probability vectors are normalized to one winner per field during export

## Common Gotchas

- OWGR scraper may break when the OWGR website updates its layout — check `features/build_owgr_features.py` first when rankings seem stale
- ESPN Golf API is unofficial and may change; `scrapers/espn_golf.py` wraps these calls and `live/tournament_tracker.py` handles the current score/status schema
- Player name normalization between ESPN, OWGR, and PGA Tour is a common source of missing matches — verify after adding new data sources
- After changing export schemas, run `python scripts/export_site_data.py` and update the TypeScript types in `web/src/lib/types.ts`
