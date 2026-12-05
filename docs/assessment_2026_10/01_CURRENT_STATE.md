# Fairway Oracle: comprehensive assessment

Assessment date: October 1, 2026 (America/New_York). Scope: the current working tree, including existing uncommitted enhancements, saved feature lists, model metadata, CSV artifacts, UI source, ingestion, workflows, and mathematical probes. This report adds documentation only.

## Recommendation

Build the most transparent tournament research workspace in golf: show the confirmed field, the evidence behind every probability, the exact price being compared, and what changed since the last forecast. The repository has sufficient product breadth to support this direction. Forecast integrity and dependable data publishing are the immediate constraints.

The strongest differentiation would be an **evidence trail plus scenario replay**. A user should be able to answer: “What did the app know Tuesday, what changed Wednesday, and which part of my thesis survived Thursday?” This is a product hypothesis, not a claim of demonstrated demand.

## What was actually inspected

- `predictions.py`: a 1,346-line Streamlit entry point combining predictions, historical exploration, model evaluation, backtesting, upcoming events, features, odds, and a second intelligence hub.
- The three `pages/` entries and `utils/intelligence_hub.py`; probability, weather, course-fit, betting, coverage, futures, and performance utilities.
- Feature builders, current/historical prediction paths, training, calibration, cut/major/Bayesian prototypes, ensemble, live tracker, database, scraper adapters, Docker files, GitHub Actions, existing tests and roadmap documents.
- Saved v2/v3 feature lists and CSVs. Both lists contain current-season SG and historical realized weather features. Runtime inspection of Parquet was unavailable because the supplied Python runtime has no Parquet engine.
- Primary public websites, GitHub READMEs, research abstracts/methodology, and official framework documentation; see [the annotated sources](06_RESEARCH_AND_INSPIRATION.md).

No deployed URL was supplied during initial inspection, no page was attached, and Streamlit/XGBoost/scikit-learn/pytest are absent from the supplied runtime. The visual assessment is therefore a source-based information architecture review, not a rendered desktop/mobile usability audit. No training, full pytest run, production load test, security penetration test, or deployment verification was performed. Existing model metrics are cited as repository-reported results, not independently reproduced results. The Streamlit discovery skill was attempted; version-matched local references were unavailable, so UI examples use official public documentation and require verification against the installed project version.

## Strengths worth preserving

| Strength | Evidence | Practical value |
|---|---|---|
| Stable player identity groundwork | `features/player_ids.py`, persistent registry | A foundation for cross-provider joins |
| Chronological evaluation intent | `models/train_improved_model.py:create_time_based_splits`, `evaluation/backtester.py:run_backtest` | Better than random splitting tournament rows |
| Native model artifacts | `models/predict_tournament.py:load_model` | Avoids some pickle portability issues |
| Shared probability helpers | `utils/probability.py` | A natural location for field invariants |
| Existing data cache | `predictions.py:load_cached_predictions` | Reduces startup work when correctly versioned |
| Price, withdrawal, tee-time entities | `db/schema.py` | An initial schema for an evidence ledger |
| Useful breadth of prototypes | Cut, course-fit, DFS, futures, Bayesian, hole simulation | Enables incremental experiments without starting over |
| Existing operational scripts | OWGR update, preview report, export, live tracker | Useful automation seams |

## Findings and severity

P0 means correctness or integrity blocks dependable public recommendations. P1 means the next development cycle. P2 means validated expansion. P3 means a gated experiment. These are implementation priorities, not exploit severity scores.

| Finding | Priority | Exact evidence / mechanism | Consequence and recommendation |
|---|---|---|---|
| Upcoming field is a ranking-based approximation | P0 | `models/predict_upcoming.py:predict_upcoming_tournament` selects up to 156 players by OWGR/current history; `tournament_id` does not select entrants | A normalized forecast can include nonparticipants and exclude qualifiers. Require a versioned event entry list; F01/B01/M01. |
| Cross-event odds fallback | P0 | `predictions.py:enrich_predictions_with_odds`, lines 64–75, matches name tokens and uses all odds when no event matches | Unrelated prices can create false value signals. Join exact provider-mapped event IDs, market, player ID; B02/F02. |
| Full-season feature leakage | P0 | `features/build_extended_features.py:add_sg_features` joins same-year full-season aggregates; `models/train_improved_model.py:select_features` includes them | A historical early-season row can know later results. Remove them pending timestamped snapshots; M01/M02. Both saved feature lists contain affected columns. |
| Official outcome labels are reconstructed | P0 | `features/build_features.py` line 68 ranks `numeric_total_score` within `tournament_id` | Mixed round counts, tied totals and playoff outcomes need official finish/status reconciliation. Do not assume every reconstructed rank-1 row is the official outright winner; M02. |
| Realized weather used for pre-event training | P0 | `features/build_extended_features.py:_fetch_weather` uses the archive API at event date; weather is in the saved feature lists | Future realized weather differs from available forecasts. Store forecast issue time and evaluate archived forecasts or omit weather from pre-event training; M01/M09. |
| Upcoming contexts copied from another event | P0 | `build_current_player_features` takes each player's latest row; upcoming prediction replaces tournament/date but does not rebuild all course, season, field, rest, and weather columns | Training/serving mismatch; stale features can describe the previous event. Use the same forecast-time builder in both paths; B06/M02. Latest pre-event rolling features also omit the newly completed event unless rebuilt. |
| Calibration is changed after fitting | P0 | `models/calibration.py` fits balanced logistic regression on raw probabilities; upcoming path applies an OWGR points power multiplier afterward | Balanced weights alter the prevalence target; multiplier changes the final distribution. Validate final served outputs; M04. Normalization alone does not establish calibration. |
| Backtest betting uses invented prices | P0 | `evaluation/backtester.py:run_backtest` fixes `estimated_odds = 21.0` and stakes from raw classifier probabilities | Bankroll curves cannot establish real profitability. Turn this into an explicitly illustrative simulator; use dated actual offers for ROI; M03/F03. |
| Historical and upcoming output contracts differ | P0 | `predict_tournament` calls raw `predict_field`; upcoming applies calibration, multipliers and field normalization | Same label can mean different numerical quantities. One forecast contract and shared finalization; B03/M04. |
| Withdrawal status lacks event scoping | P0 | Upcoming path loads `current_tournament_wds.json` and matches names without event checks | A status from another event can remove the wrong golfer. Event/player status keys and observation timestamps; B01/B02/M11. |
| All-zero probabilities become uniform | P0 | `utils/probability.py:normalize_within_field` falls back to equal shares | An all-withdrawn or invalid-score field can receive positive probabilities. Validate active roster before normalization; M04. |
| Each-way and longshot EV arithmetic | P0 | `utils/betting_tools.py:each_way_expected_value` multiplies decimal odds by place fraction; `find_longshot_value` uses an approximate edge expression | Correct fractional place odds are `1 + (decimal - 1) * fraction`; binary unit-stake EV is `p * decimal - 1`. Handle terms and dead heats explicitly; F02/M03. |
| Drawdown misses initial losses | P1 | `utils/performance.py:settlement_report` uses P&L cumulative maximum without initial zero | Understates maximum drawdown; include starting bankroll/zero high water. Separate pending and settled selections; F03. |
| Global feature gain is labelled confidence | P1 | `predictions.py` lines 797–812 | Importance explains aggregate model use, not uncertainty about this forecast. Separate explanatory drivers, interval estimates and validation status; D06/M15. |
| Evaluation is run inside collapsed expander | P1 | `predictions.py` lines 816–841, model/data loading and predictions execute in the block | A collapsed expander is not a computation gate. Use explicit demand loading or stored evaluation artifacts; D03/B07. Measure actual latency before asserting speedups. |
| Weather fallback fabricates plausible values | P0 | `utils/tournament_weather.py` defaults unknown course to Augusta coordinates and failed calls to 10 mph/70 F; wave values use 0.85/1.15 multipliers | “Scenario” can look like an observed local forecast. Unknown location must be missing; synthetic assumptions must remain clearly labelled and cannot drive published edges; B01/M09/D07. |
| Live probabilities are an unvalidated heuristic | P1 | `live/tournament_tracker.py:update_live_probabilities` applies fixed score/position exponential weights; holes remaining are not used | Unequal progress and final-round states are not modeled. Keep experimental until round/hole replay validation; M10/F08. |
| Shared simulation shock cancels in ranks | P1 | `utils/frontier.py:simulate_hole_scores` adds identical event shock to every player at every hole | It shifts absolute totals but creates no differential finish uncertainty; use player-specific tournament form and varied weather exposure; M08/M09. |
| CRPS has quadratic memory | P1 | `utils/frontier.py:crps_ensemble` creates pairwise sample matrix | 60,000 draws would mean 3.6 billion pairwise elements before intermediates. Sorted formulation gives equivalent empirical CRPS with O(n log n) time; M15. |
| DFS enumeration is unsuitable for full fields | P2 | `utils/betting_tools.py:optimize_golf_lineup` evaluates every six-player combination | 156 choose 6 = 18,161,699,556 combinations. Use constrained optimization with exposure/ownership; F10. |
| Weak model provenance | P1 | v3 artifacts copied to v2 paths; calibration has one independent default filename; cache key is event/name/year | Aliases can hide model identity and combine mismatched artifacts. Publish a manifest containing hashes, training cutoff, calibrator and schema; B03/B04. |
| Publication is not transaction-safe | P1 | Prediction manifest, Parquet pick ledger, live trajectory append all overwrite shared files | Concurrent writers or interruption can lose data or expose mixed versions. Atomic bundle publication and transactional ledger; B04/B05. |
| Container healthcheck depends on missing binary | P1 | `Dockerfile` installs build-essential/libgomp1 but calls curl; compose also calls curl | Runtime healthcheck may fail despite an available app. Use Python standard library or install curl intentionally; B15. |
| Build context has no explicit secret exclusion | P1 | `Dockerfile:COPY . .`; repository root contains `.env`; no `.dockerignore` in inventory | `.gitignore` does not exclude Docker build context. Confirm deployed image contents and add explicit build exclusions; B15. Secret contents were not read. |
| CI validation failures are ignored | P1 | `.github/workflows/update-owgr-weekly.yml` uses `|| true` on tests and checks | Publication can continue after failure. Require scoped data/forecast checks; B09. |
| Database schema is groundwork, not fully integrated persistence | P1 | Schema lacks canonical event key, foreign keys, uniqueness on forecast runs; init uses create_all | Move incrementally to constraints/migrations, not a wholesale backend rewrite; B05. |
| Dense and duplicated workflows | P1 | Main page has many top-level sections plus intelligence tabs and separate pages | Create clear Research, Live, Compare and Track journeys; D01–D04. |
| Experimental cut/major models need explicit scope | P2 | Cut features include R1/R2 scores; major trainer pools all `is_major` rows despite a named output | Distinguish pre-event and post-round forecasts; use pooled major interactions and evaluate per-major slices; M06/M12. |

The existing audit reports test AUC 0.7803/AP 0.0520 for the full model and AUC 0.7967/AP 0.0585 for a reduced model. These figures are provisional: full-season/realized-weather features and the difference between evaluated and served transformations must be resolved before relying on them. Duplicate winner labels require provider reconciliation; PGA individual stroke-play winners are usually decided by a playoff, so duplicated rank-1 rows should not automatically become legitimate outright dead heats. Placement dead heats and outright official winners are different targets.

## Read-only mathematical probes performed

| Probe on current code | Observed | Correct interpretation |
|---|---|---|
| Two consecutive one-unit losses | Drawdowns `[0, -1]` | Starting from zero P&L, drawdowns are `[-1, -2]` |
| Each-way: win p=.10, top-five p=.40, decimal=11, fraction=.25 | Total unit-stake EV .10 | Correct EV .25 before dead-heat/void rules |
| Longshot: p=.02, American +10000 | EV 1.00990099009901 | Correct unit-stake EV 1.02 |
| All-zero vector | `[.5, .5]` | Valid generic fallback only if the active-field contract intentionally permits it; never restore excluded players |
| Uniform wind: 0 versus 30 mph, identical random seed | Unchanged finish probabilities | Identical additive shifts cancel in relative rankings |
| Saved Genesis 2026 CSV | 156 rows, probability sum ≈1 | Sum invariant passes; entrant correctness remains unverified |
| Saved `latest_predictions.csv` | 80 rows, probability sum 2.00406844834 | This artifact is not a coherent single-winner field distribution; freshness/intended use unknown |

These probes establish implementation behavior, not predictive performance. No source, odds or model files were modified.

## Suggested delivery order

1. Correct forecast-time data, event identity, active-field invariants, payout calculations and the backtest price contract.
2. Publish versioned snapshots; show source/freshness/status in one focused tournament page.
3. Capture a forward paper ledger and evaluate the **final served** probabilities against simple baselines.
4. Build comparison, probability-change explanations, weather scenarios and replay on that foundation.
5. Gate DFS, one-and-done and cross-tour expansion on data coverage and measured user demand.

See [the index and ranked backlog](README.md) for all 64 proposals and [the delivery plan](07_DELIVERY_PLAN.md) for dependencies and release criteria.
