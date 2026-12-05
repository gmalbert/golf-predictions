# Copilot Instructions

Purpose
-------
Short guidance for using GitHub Copilot and for contributors working on this repository.

Quick links
-----------
- Repository entry points: [web/src/App.tsx](web/src/App.tsx) (React site), [scripts/export_site_data.py](scripts/export_site_data.py) (static JSON export)
- Feature builders: [features/build_features.py](features/build_features.py), [features/build_owgr_features.py](features/build_owgr_features.py)
- Models: [models/transformer_golfer.py](models/transformer_golfer.py), [models/course_embeddings.py](models/course_embeddings.py)
- Backtesting / bankroll: [evaluation/backtester.py](evaluation/backtester.py), [betting/bankroll.py](betting/bankroll.py)
- Live & alerts: [live/tournament_tracker.py](live/tournament_tracker.py), [monitoring/alerts.py](monitoring/alerts.py)
- Requirements: [requirements.txt](requirements.txt)

Environment setup (Windows PowerShell)
-----------------------------------
Run these commands to create and activate the virtual environment and install deps:

```powershell
python -m venv venv
& venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the main app
----------------
Export the static JSON, then start the React dev server:

```powershell
python scripts/export_site_data.py
cd web
npm install
npm run dev
```

- Useful command‑line helpers
---------------------------
```powershell
# train deep sequence model (Transformer/LSTM)
python models/transformer_golfer.py --epochs 10

# learn course embeddings and optionally cluster
python models/course_embeddings.py --cluster

# backtest historical performance + bankroll sim
python evaluation/backtester.py --start-year 2020 --kelly 0.25

# run live leaderboard tracker during an event
python live/tournament_tracker.py --event-id 401703511

# send a test Discord/email alert
python -c "from monitoring.alerts import send_discord_alert; send_discord_alert('test')"
```
Editing guidelines for Copilot / contributors
-------------------------------------------
- Keep changes minimal and focused to solve the stated issue.
- Follow existing code style and naming conventions used in the repository.
- If you modify behavior, update the related docs under the `docs/` folder.
- When adding dependencies, update `requirements.txt` and explain why.
- Front-end guidelines:
  - The UI is React/TypeScript under `web/`; do not add Streamlit pages or dependencies.
  - Keep `web/src/lib/types.ts` in sync with `utils/site_exports.py` when export schemas change.
  - Run `npm run typecheck`, `npm test`, and `npm run build` before committing UI changes.

Debugging / data-workflow shortcuts
-----------------------------------
- Inspect ESPN API responses locally:
  - `python scrapers/test_espn_api.py` (quick JSON smoke test)
  - `python tools/inspect_espn_api.py` (detailed structure inspector)

- Run OWGR weekly update locally:
  - `python tools/update_owgr_weekly.py` (downloads PDF, parses, adds IDs, rebuilds OWGR features)

- Check OWGR feature coverage:
  - `python tools/check_owgr_features.py`

- Run the React UI:
  - `cd web && npm run dev`
  - Refresh the JSON first with `python scripts/export_site_data.py`

Tests
-----
- Python: `python -m pytest -q` (includes static-export contract tests)
- Web: `cd web && npm run typecheck && npm test && npm run build`

If you're unsure
---------------
Open a short issue describing the desired change before implementing large refactors.

Patch & commit workflow
-----------------------
- Make small, atomic commits with a short description prefix: `feat:`, `fix:`, `chore:`.
- Prefer descriptive commit bodies for non-trivial changes.
- **Branch separation:** keep topic branches isolated; do **not** merge or rebase them into main when pushing.  Instead, use `git push origin <branch>` and open a pull request when you’re ready to merge.  This makes it easier to track independent lines of work and roll back if needed.

Testing & verification
----------------------
- Run both suites before committing. The Python suite checks model/data helpers and the static-site JSON contract; the web suite checks calculators and export schema assumptions.
- For UI changes, run the Vite dev server and verify the affected route at desktop and mobile widths.

Security & data
---------------
- Do not add secrets, API keys, or personal data to the repo. Use environment variables or local config files excluded via `.gitignore`.

If you're unsure
---------------
Open a short issue describing the desired change before implementing large refactors.

Thank you — keep changes small and well-documented.
