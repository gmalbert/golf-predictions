# Fairway Oracle — GitHub Copilot Instructions

## Project Overview

**App name:** Fairway Oracle
**Purpose:** Static React site for PGA tournament winner predictions and betting market value.
**Entry points:** `web/src/App.tsx` (UI), `scripts/export_site_data.py` (static JSON export)
**Hosting:** Cloudflare Pages
**Part of:** Betting Oracle suite

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | React 18 + TypeScript + Vite |
| Charts | Recharts |
| Hosting | Cloudflare Pages (static) |
| Static data | JSON exported from Parquet/model artifacts |
| ML | scikit-learn, XGBoost (tournament win probability) |
| Data | pandas, OWGR PDF scraping, ESPN API |
| Odds | RotoWire (default), legacy The Odds API |
| Scheduling | GitHub Actions |
| Python | 3.10+ |

---

## File Conventions

### Key files
- `web/src/App.tsx` — React routes and app shell.
- `web/src/pages/` — Predictions, Live Leaderboard, Player & Course, Features, Performance.
- `web/src/components/` — Layout, shared tables/charts/tabs/expanders, page sections.
- `web/src/lib/` — typed data loader, formatting, and stats helpers.
- `utils/site_exports.py` — all static JSON export logic (Streamlit-free).
- `scripts/export_site_data.py` — CLI wrapper for the export.
- `utils/tournament_options.py` — historical tournament labels/options.
- `live/tournament_tracker.py` — ESPN leaderboard fetch and live probability overlay.
- `scripts/export_best_bets.py` — exports `data_files/best_bets_today.json` for Sports Picks Grid.

### Data files
- `web/public/data/` — committed static JSON consumed by the site.
- `data_files/odds_consensus_latest.parquet` — consensus odds: `player_name`, `event_name`, `dk_odds`, `best_odds`, `best_book`, `avg_novig_prob`, `fetched_at`.
- `data_files/odds_raw_latest.parquet` — raw per-bookmaker odds.
- `data_files/predictions_cache/` — per-player model predictions by event ID (Parquet files).
- `data_files/best_bets_today.json` — unified schema for Sports Picks Grid aggregator.
- `data_files/logo.png` — app logo.

### Subdirectories
- `utils/` — tournament display, exports, pricing, course-fit, probability helpers
- `scrapers/` — data fetch scripts
- `scripts/` — automation scripts (export, pregenerate, OWGR update)

---

## Golf Domain Knowledge

### Tournament bet types
- `tournament_winner` — outright tournament winner (most common)
- Picks are player names; `game` is tournament name (e.g. `"Masters Tournament Winner"`)
- `confidence` = avg_novig_prob (no-vig model probability)
- `edge` = avg_novig_prob - dk_implied_raw (positive edge = value bet)

### Odds API sport keys (legacy)
- Masters: `golf_masters_tournament_winner`
- PGA Championship: `golf_pga_championship_winner`
- US Open: `golf_us_open_winner`
- The Open: `golf_the_open_championship_winner`

### OWGR Data
- `tools/update_owgr_weekly.py` scrapes the official OWGR PDF for world rankings
- Rankings are used as a model feature for win probability
- Run weekly before tournaments begin

### Edge calculation
- Edge = avg_novig_prob - market_implied_prob
- Positive edge = model believes player is under-priced by market
- EV_THRESHOLD = 0.03 (3% minimum edge to flag as value bet)

---

## Coding Conventions

### Front-end patterns
- Keep `web/src/lib/types.ts` in sync with the JSON produced by `utils/site_exports.py`.
- Use the shared `DataTable`, `Section`, `Tabs`, and `Expander` components instead of ad-hoc markup.
- Run `npm run typecheck`, `npm test`, and `npm run build` before committing UI changes.
- All data is loaded from `/data/*.json`; no server-side rendering or Streamlit server.

### Python pipeline patterns
- Keep `utils/site_exports.py` Streamlit-free and JSON-serializable.
- Normalize historical win-probability vectors to one winner per field during export.
- Check `path.exists()` before loading files.
- Return empty DataFrame on API failure, never raise in data loaders.
- Wrap OWGR scraping in try/except (PDF format can change).

### Security
- API keys via environment variables; never hardcode secrets.
- `.env` is gitignored.

---

## Export Scripts

`python scripts/export_site_data.py` writes predictions, model quality, feature shards, player/course shards, live leaderboard, performance, value bets, and intelligence JSON to `web/public/data/`.

`scripts/export_best_bets.py` reads odds and prediction caches and writes `data_files/best_bets_today.json` in the unified Sports Picks Grid schema:
```json
{
  "meta": {"sport": "Golf", "generated_at": "ISO8601", "model_version": "1.0.0", "season": "YYYY"},
  "bets": [{"game_date": "YYYY-MM-DD", "game": "tournament", "bet_type": "tournament_winner", ...}]
}
```
Run: `python scripts/export_best_bets.py`
