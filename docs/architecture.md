# Fairway Oracle — Architecture

## Overview
Static React site predicting PGA/LIV tournament winners and surfacing betting market value using OWGR world rankings, historical performance data, and live odds. Python builds models and data; GitHub Actions exports JSON nightly; Cloudflare Pages serves the site.

## Data Flow
```
OWGR PDF (weekly)          RotoWire / Odds API          ESPN API
      ↓                            ↓                        ↓
tools/update_owgr_weekly.py   scrapers/rotowire_odds.py  scrapers/espn_golf.py
      ↓                            ↓                        ↓
data_files/owgr_rankings.parquet  odds_consensus_latest.parquet
      ↓                            ↓
      └──────────────┬─────────────┘
                     ↓
          features/build_*.py → feature Parquet
                     ↓
        models/train_improved_model.py → XGBoost model
                     ↓
        scripts/pregenerate_predictions.py → predictions_cache/
                     ↓
        scripts/export_site_data.py → web/public/data/*.json
                     ↓
        React (Vite) → Cloudflare Pages
                     ↓
        scripts/export_best_bets.py → data_files/best_bets_today.json
```

## ML Model
- **scikit-learn + XGBoost** tournament winner probability
- Features: OWGR world ranking, course form, recent tournament results, strokes gained
- `avg_novig_prob` = no-vig consensus market probability
- Edge = model win probability − market no-vig probability
- Historical fields are normalized to one winner per tournament during static export

## API Integrations
| Source | Purpose | Key |
|--------|---------|-----|
| OWGR | World rankings PDF | None (scraped weekly) |
| RotoWire | Tournament winner markets | None (public endpoint) |
| The Odds API (legacy) | Tournament winner markets | `ODDS_API_KEY` |
| ESPN API | Player / event / leaderboard data | None (public) |
| Open-Meteo | Weather-wave scenarios | None |

## Odds Schema (`odds_consensus_latest.parquet`)
Key columns: `player_name`, `event_name`, `event_id`, `best_odds`, `best_book`, `dk_odds`, `avg_novig_prob`, `fetched_at`

## Key Components
- `web/src/App.tsx` — React routes and app shell
- `web/src/pages/` — Predictions, Live Leaderboard, Player & Course, Features, Performance
- `utils/site_exports.py` — all static JSON export logic (Streamlit-free)
- `scripts/export_site_data.py` — CLI for the export
- `utils/tournament_options.py` — historical tournament labels/options
- `live/tournament_tracker.py` — live ESPN leaderboard fetch and probability overlay
- `scripts/export_best_bets.py` — reads consensus odds + prediction cache, writes `best_bets_today.json`

## Odds API Sport Keys (legacy)
| Tournament | Sport Key |
|------------|-----------|
| Masters | `golf_masters_tournament_winner` |
| PGA Championship | `golf_pga_championship_winner` |
| US Open | `golf_us_open_winner` |
| The Open | `golf_the_open_championship_winner` |

## Storage
- `web/public/data/` — committed static JSON (predictions, model quality, features, player/course, live, performance, value bets, intelligence)
- `data_files/odds_consensus_latest.parquet` — consensus odds
- `data_files/predictions_cache/` — per-event Parquet predictions
- `data_files/best_bets_today.json` — Sports Picks Grid feed
- `data_files/live_trajectories/` — live win-probability snapshots
