# Delivery plan and release gates

This is a proposed sequence, not an authorization to implement or deploy. Efforts estimate focused engineering time for an initial version; data access, review, provider changes and forward validation can dominate elapsed time. Do not add estimates across the backlog as if every proposal were independent.

## First ten actions in order

| Order | Work | IDs | Reviewable output |
|---|---|---|---|
| 1 | Reconcile official event/entrant/player/status identity | B01, B02, F01 | Confirmed roster fixture with unmapped-player policy |
| 2 | Remove feature leakage and correct outcome labels | M01, M02, B06 | Point-in-time dataset and future-mutation verification |
| 3 | Define the final served forecast bundle | B03, M04 | One field probability contract and matching calibrator |
| 4 | Correct pricing and reject unrelated/stale offers | B08, F02 | Exact-event offered-price research table |
| 5 | Make evaluation replay the same pipeline | M03, M15, M16 | Baseline comparison with clustered intervals |
| 6 | Publish immutable snapshots and validate them | B04, B09 | Atomic latest pointer and blocking integrity checks |
| 7 | Show evidence state before recommendation | D02, D06, D07 | Event context and freshness ribbon |
| 8 | Capture forward decisions in a durable journal | B05, F03 | Frozen paper ledger and settlement report |
| 9 | Focus navigation and defer expensive work | D01, D03, B07 | Four journeys and measured warm/cold load times |
| 10 | Fix container context, readiness and dependencies | B10, B15 | Reproducible deployable image with secrets excluded |

## Phase A — Make existing research dependable

Indicative focused effort: 2–4 weeks if roster/outcome/price data are already obtainable. Historical forecast/SG snapshot gaps may require removing features rather than filling gaps with guessed observations.

Deliver confirmed field, cutoff-safe model baseline, corrected price calculations, one forecast contract and explicit unavailable states. Retain current UI until correctness is reviewable; then reorganize navigation. Start price and prediction snapshots immediately to avoid losing forward evidence while other work proceeds.

Gate: official entrant and winner reconciliation; no cross-event joins; no future features/labels; no reintroduction of withdrawn players; final-output calibration evaluated on untouched events. Historical betting curves that use fixed assumed prices must say “illustrative,” never “historical ROI.”

## Phase B — Build the evidence workspace

Indicative focused effort: 3–6 weeks, partly overlapping Phase A once contracts settle.

Deliver compare/select workflows (F05/D12), recipes (F13), movement bridge (F04), journal/postmortems (F03/F15), accessible research table/cards and reliable published reads. Add observability, idempotence and tested backups. Measure whether users can identify an event, explain one probability and reproduce a decision.

Gate: source/cutoff/run IDs survive navigation/export; pending bets excluded from settled metrics; restore reproduces one report; warm filter interactions never run acquisition or fitting; rendered desktop/mobile and keyboard audit performed. Candidate latency targets: warm event view <1 second and published snapshot view <3 seconds on the chosen hardware, measured at p50/p95 rather than claimed from source review.

## Phase C — Coherent simulation and differentiated live tools

Indicative focused effort: 4–8 weeks with round-level data; longer with provider licensing or historical forecast gaps.

Build M05–M11: component shrinkage, course demand, variance, cut/finish distributions, weather exposure and live updates. Start with round simulation before hole geometry. Deliver scenario exploration and replay once checkpoint data is trustworthy. Reduce simulation memory/time by batching rather than trying to fit every player/hole/draw into one array.

Gate: shared-draw markets obey probability invariants and settlement terms; live models account for remaining holes; official completion states resolve correctly; wind-wave and checkpoint calibration evaluated. Publish simulation error separately from uncertainty about model assumptions. Hole-level precision requires actual hole/shot data, not invented weights with precise-looking probabilities.

## Phase D — Selective expansion

Build one-and-done (F09), DFS portfolios (F10), course atlas (F12) and distributional challengers (M13) in order of measured demand and data coverage. Cross-tour scouting (F16) remains P3 until identity, permissions, adjustment estimates and out-of-tour validation are available.

Gate: new capabilities compare against simple baselines and report their own data completeness. A new market is not enabled merely because an existing outright model can produce a number.

## Reference architecture

```mermaid
flowchart LR
    P[Provider adapters] --> R[Immutable raw observations]
    R --> Q[Identity and quality checks]
    Q --> S[Point-in-time feature snapshots]
    S --> W[Prediction and simulation worker]
    A[Versioned model bundle] --> W
    W --> V[Forecast contract validation]
    V --> I[Immutable run artifacts]
    I --> L[Atomic published pointer]
    L --> U[Streamlit research workspace]
    I --> E[Evaluation and replay]
    U --> J[Transactional paper journal]
    J --> E
    O[Timestamped offers and terms] --> W
    O --> J
```

Start with one serialized worker and SQLite for durable user decisions. Immutable Parquet remains appropriate for analytical snapshots. Add PostgreSQL for concurrent writes, object storage for multi-instance artifact sharing, and a read API only when clients need it. Redis, Airflow, Kubernetes and a frontend rewrite are not prerequisites for this product direction.

## Experimental protocol

Use chronological event folds with labels available before each decision. Separate fitting, tuning, calibration and untouched test periods. Save every experiment's input/bundle hashes, feature contract, dataset cutoff and metric report. Compare the final served probability distribution, not just raw classifier scores.

Keep four baselines: equal field, OWGR-only, adjusted SG with simple variance, and contemporaneous complete-market probability where available. A market-informed challenger must be labelled as such. Candidate gains need paired event comparisons plus course/rookie/high-wind/checkpoint slices; a good average can conceal a broken slice.

Selection counts are evidence volume, not magic proof. The existing audit's “two seasons and 500 selections” can be a conservative target but does not guarantee calibration or profit. Preregister the decision policy, retain all eligible opportunities (including passes), and report uncertainty and data exclusions. Use forward paper records before drawing money-return conclusions.

## Suggested decisions now

Adopt the evidence-first product direction and Phase A/B foundations. Retain Streamlit. Prioritize timestamped data and final probability validation over more neural architectures. Choose one differentiated experience—forecast-change detective plus replay—as the next flagship after the basics are reliable. Review data-provider access before committing to shot-level, cross-tour or historical-weather features.
