# Fairway Oracle assessment and enhancement backlog

October 1, 2026 · 64 proposals · 16 each for features, design, backend and prediction models.

**Recommendation:** prioritize confirmed entrants, point-in-time data, exact event/price matching and calibration of the final published probabilities. Then build an evidence-focused tournament workspace with forecast-change explanations, scenario comparison and live replay.

Every proposal includes code, priority, effort, an integration seam and an acceptance check. Examples are reviewable implementation sketches, not changes already installed in the app. Existing application changes were preserved.

## Read the reports

| Report | Purpose |
|---|---|
| [Current state](01_CURRENT_STATE.md) | Strengths, concrete defects, evidence and practical implications |
| [Features](02_FEATURE_ENHANCEMENTS.md) | 16 product proposals, F01–F16 |
| [Design](03_DESIGN_ENHANCEMENTS.md) | 16 interface proposals, D01–D16 |
| [Backend](04_BACKEND_ENHANCEMENTS.md) | 16 data and operational proposals, B01–B16 |
| [Models](05_MODEL_ENHANCEMENTS.md) | 16 statistical and evaluation proposals, M01–M16 |
| [Research and inspiration](06_RESEARCH_AND_INSPIRATION.md) | Comparable sites, GitHub projects, papers and experts |
| [Delivery plan](07_DELIVERY_PLAN.md) | First ten actions, dependencies, architecture and release gates |
| [Verification](08_VERIFICATION.md) | What was checked and what remains unverified |

## Priority and effort

- **P0:** resolve before dependable public price recommendations; correctness and evidence integrity.
- **P1:** next development cycle; trust, usability, reliability and core differentiation.
- **P2:** expansion after foundations validate.
- **P3:** exploratory work gated on evidence, access and demand.

**S:** 1–2 focused days. **M:** 3–7 focused days. **L:** 2–4 focused weeks. **XL:** 4–8+ focused weeks. These are initial implementation estimates, excluding forward statistical validation and provider-access delays. Shared dependencies mean the estimates are not additive.

Higher-priority foundations precede lower-priority features even when the latter are more visually exciting. Within a tier, follow the delivery plan rather than treating file numbering as rank.

## Complete prioritized backlog


| Priority | ID | Category | Proposal | Effort |
|---|---|---|---|---|
| P0 | B01 | Backend | [Provider contracts and quarantined bad batches](04_BACKEND_ENHANCEMENTS.md#b01--provider-contracts-and-quarantined-bad-batches) | M |
| P0 | B02 | Backend | [Canonical event, course and provider identities](04_BACKEND_ENHANCEMENTS.md#b02--canonical-event-course-and-provider-identities) | M |
| P0 | B03 | Backend | [Forecast bundles with real provenance](04_BACKEND_ENHANCEMENTS.md#b03--forecast-bundles-with-real-provenance) | M |
| P0 | B06 | Backend | [One point-in-time feature retrieval path](04_BACKEND_ENHANCEMENTS.md#b06--one-point-in-time-feature-retrieval-path) | L |
| P0 | B08 | Backend | [Timestamped offers and contract-aware de-vigging](04_BACKEND_ENHANCEMENTS.md#b08--timestamped-offers-and-contract-aware-de-vigging) | M |
| P0 | M01 | Model | [Forecast-time dataset and label availability audit](05_MODEL_ENHANCEMENTS.md#m01--forecast-time-dataset-and-label-availability-audit) | L |
| P0 | M02 | Model | [Rebuild next-event features and official outcome targets](05_MODEL_ENHANCEMENTS.md#m02--rebuild-next-event-features-and-official-outcome-targets) | L |
| P0 | M03 | Model | [Same-pipeline, priced walk-forward evaluation](05_MODEL_ENHANCEMENTS.md#m03--same-pipeline-priced-walk-forward-evaluation) | L |
| P0 | M04 | Model | [Tournament-level final-output calibration](05_MODEL_ENHANCEMENTS.md#m04--tournament-level-final-output-calibration) | M |
| P0 | F01 | Feature | [Confirmed-field tournament command center](02_FEATURE_ENHANCEMENTS.md#f01--confirmed-field-tournament-command-center) | M |
| P0 | F02 | Feature | [Exact-price decision lab](02_FEATURE_ENHANCEMENTS.md#f02--exact-price-decision-lab) | M |
| P0 | F03 | Feature | [Forward paper-pick journal with honest settlement](02_FEATURE_ENHANCEMENTS.md#f03--forward-paper-pick-journal-with-honest-settlement) | M |
| P0 | D02 | Design | [Persistent event and evidence ribbon](03_DESIGN_ENHANCEMENTS.md#d02--persistent-event-and-evidence-ribbon) | S |
| P0 | D06 | Design | [Evidence cards instead of misleading confidence](03_DESIGN_ENHANCEMENTS.md#d06--evidence-cards-instead-of-misleading-confidence) | S |
| P0 | D07 | Design | [Explicit missing, stale and synthetic states](03_DESIGN_ENHANCEMENTS.md#d07--explicit-missing-stale-and-synthetic-states) | S |
| P1 | B04 | Backend | [Atomic snapshot publication](04_BACKEND_ENHANCEMENTS.md#b04--atomic-snapshot-publication) | M |
| P1 | B05 | Backend | [Transactional picks and settlement ledger](04_BACKEND_ENHANCEMENTS.md#b05--transactional-picks-and-settlement-ledger) | M |
| P1 | B07 | Backend | [Thin UI backed by cached published views](04_BACKEND_ENHANCEMENTS.md#b07--thin-ui-backed-by-cached-published-views) | M |
| P1 | B09 | Backend | [Required data and forecast gates in CI](04_BACKEND_ENHANCEMENTS.md#b09--required-data-and-forecast-gates-in-ci) | S |
| P1 | B10 | Backend | [Reproducible serving, training and test environments](04_BACKEND_ENHANCEMENTS.md#b10--reproducible-serving-training-and-test-environments) | S |
| P1 | B11 | Backend | [Bounded HTTP acquisition with retry budgets](04_BACKEND_ENHANCEMENTS.md#b11--bounded-http-acquisition-with-retry-budgets) | S |
| P1 | B12 | Backend | [Idempotent background runs and alert outbox](04_BACKEND_ENHANCEMENTS.md#b12--idempotent-background-runs-and-alert-outbox) | M |
| P1 | B14 | Backend | [Data-freshness observability and reasoned abstention](04_BACKEND_ENHANCEMENTS.md#b14--data-freshness-observability-and-reasoned-abstention) | M |
| P1 | B15 | Backend | [Safe build context and functioning readiness checks](04_BACKEND_ENHANCEMENTS.md#b15--safe-build-context-and-functioning-readiness-checks) | S |
| P1 | B16 | Backend | [Retention, recoverable backups and licensing inventory](04_BACKEND_ENHANCEMENTS.md#b16--retention-recoverable-backups-and-licensing-inventory) | M |
| P1 | M05 | Model | [Component-specific latent SG shrinkage](05_MODEL_ENHANCEMENTS.md#m05--component-specific-latent-sg-shrinkage) | M |
| P1 | M06 | Model | [One coherent finish distribution for every market](05_MODEL_ENHANCEMENTS.md#m06--one-coherent-finish-distribution-for-every-market) | L |
| P1 | M07 | Model | [Learned, shrunk course-demand interactions](05_MODEL_ENHANCEMENTS.md#m07--learned-shrunk-course-demand-interactions) | L |
| P1 | M08 | Model | [Player-specific tournament form and heterogeneous variance](05_MODEL_ENHANCEMENTS.md#m08--player-specific-tournament-form-and-heterogeneous-variance) | L |
| P1 | M09 | Model | [Hourly forecast ensembles and player weather sensitivity](05_MODEL_ENHANCEMENTS.md#m09--hourly-forecast-ensembles-and-player-weather-sensitivity) | L |
| P1 | M10 | Model | [Live posterior update with holes remaining](05_MODEL_ENHANCEMENTS.md#m10--live-posterior-update-with-holes-remaining) | L |
| P1 | M11 | Model | [Withdrawal and noncompletion as competing outcomes](05_MODEL_ENHANCEMENTS.md#m11--withdrawal-and-noncompletion-as-competing-outcomes) | L |
| P1 | M14 | Model | [Adaptive form state instead of fixed staleness decay](05_MODEL_ENHANCEMENTS.md#m14--adaptive-form-state-instead-of-fixed-staleness-decay) | M |
| P1 | M15 | Model | [Proper scores, scalable CRPS and uncertainty by event](05_MODEL_ENHANCEMENTS.md#m15--proper-scores-scalable-crps-and-uncertainty-by-event) | M |
| P1 | M16 | Model | [Champion/challenger laboratory with promotion gates](05_MODEL_ENHANCEMENTS.md#m16--championchallenger-laboratory-with-promotion-gates) | M |
| P1 | F04 | Feature | [“Why did the forecast move?” detective](02_FEATURE_ENHANCEMENTS.md#f04--why-did-the-forecast-move-detective) | M |
| P1 | F05 | Feature | [Compare golfers using equivalent evidence](02_FEATURE_ENHANCEMENTS.md#f05--compare-golfers-using-equivalent-evidence) | S |
| P1 | F06 | Feature | [Field-change sandbox](02_FEATURE_ENHANCEMENTS.md#f06--field-change-sandbox) | S |
| P1 | F07 | Feature | [Tee-time weather exposure explorer](02_FEATURE_ENHANCEMENTS.md#f07--tee-time-weather-exposure-explorer) | L |
| P1 | F08 | Feature | [Live replay and checkpoint laboratory](02_FEATURE_ENHANCEMENTS.md#f08--live-replay-and-checkpoint-laboratory) | L |
| P1 | F11 | Feature | [Matchup lab with ties, voids and shared draws](02_FEATURE_ENHANCEMENTS.md#f11--matchup-lab-with-ties-voids-and-shared-draws) | M |
| P1 | F13 | Feature | [Saved research recipes and local watchlists](02_FEATURE_ENHANCEMENTS.md#f13--saved-research-recipes-and-local-watchlists) | S |
| P1 | F14 | Feature | [Sustainable-form versus hot-putting explorer](02_FEATURE_ENHANCEMENTS.md#f14--sustainable-form-versus-hot-putting-explorer) | M |
| P1 | F15 | Feature | [Post-event thesis autopsy](02_FEATURE_ENHANCEMENTS.md#f15--post-event-thesis-autopsy) | M |
| P1 | D01 | Design | [Four clear journeys: Research, Live, Compare, Track](03_DESIGN_ENHANCEMENTS.md#d01--four-clear-journeys-research-live-compare-track) | M |
| P1 | D03 | Design | [Demand-loaded advanced analysis](03_DESIGN_ENHANCEMENTS.md#d03--demand-loaded-advanced-analysis) | S |
| P1 | D04 | Design | [Compact mobile research mode](03_DESIGN_ENHANCEMENTS.md#d04--compact-mobile-research-mode) | M |
| P1 | D05 | Design | [Numeric tables with purposeful columns](03_DESIGN_ENHANCEMENTS.md#d05--numeric-tables-with-purposeful-columns) | S |
| P1 | D08 | Design | [Form microcharts with sample sizes](03_DESIGN_ENHANCEMENTS.md#d08--form-microcharts-with-sample-sizes) | S |
| P1 | D09 | Design | [Charts that explain their denominator](03_DESIGN_ENHANCEMENTS.md#d09--charts-that-explain-their-denominator) | S |
| P1 | D10 | Design | [Accessible status language](03_DESIGN_ENHANCEMENTS.md#d10--accessible-status-language) | S |
| P1 | D11 | Design | [Restrained golf-inspired visual tokens](03_DESIGN_ENHANCEMENTS.md#d11--restrained-golf-inspired-visual-tokens) | S |
| P1 | D12 | Design | [Select-to-compare workspace](03_DESIGN_ENHANCEMENTS.md#d12--select-to-compare-workspace) | M |
| P1 | D13 | Design | [Reproducible, shareable research URLs](03_DESIGN_ENHANCEMENTS.md#d13--reproducible-shareable-research-urls) | S |
| P1 | D14 | Design | [Calm live mode with targeted refresh](03_DESIGN_ENHANCEMENTS.md#d14--calm-live-mode-with-targeted-refresh) | M |
| P1 | D15 | Design | [Inline glossary and first-use research guide](03_DESIGN_ENHANCEMENTS.md#d15--inline-glossary-and-first-use-research-guide) | S |
| P2 | B13 | Backend | [Small versioned read-only forecast API](04_BACKEND_ENHANCEMENTS.md#b13--small-versioned-read-only-forecast-api) | M |
| P2 | M12 | Model | [Partial pooling for majors, rookies and tours](05_MODEL_ENHANCEMENTS.md#m12--partial-pooling-for-majors-rookies-and-tours) | L |
| P2 | M13 | Model | [Bounded distributional-model challenger](05_MODEL_ENHANCEMENTS.md#m13--bounded-distributional-model-challenger) | M |
| P2 | F09 | Feature | [One-and-done season planner](02_FEATURE_ENHANCEMENTS.md#f09--one-and-done-season-planner) | L |
| P2 | F10 | Feature | [DFS portfolios with exposure and downside views](02_FEATURE_ENHANCEMENTS.md#f10--dfs-portfolios-with-exposure-and-downside-views) | L |
| P2 | F12 | Feature | [Tournament passport and hole-demand atlas](02_FEATURE_ENHANCEMENTS.md#f12--tournament-passport-and-hole-demand-atlas) | M |
| P2 | D16 | Design | [Print-ready research brief with evidence footer](03_DESIGN_ENHANCEMENTS.md#d16--print-ready-research-brief-with-evidence-footer) | M |
| P3 | F16 | Feature | [Cross-tour newcomer scouting bridge](02_FEATURE_ENHANCEMENTS.md#f16--cross-tour-newcomer-scouting-bridge) | XL |

Priority counts: P0: 15, P1: 41, P2: 7, P3: 1.

## Scope and confidence

This assesses the current working tree, not just the last commit. Findings are grounded in code paths and read-only mathematical probes; existing model metrics were not independently reproduced. A deployed URL and runnable Streamlit/ML environment were unavailable, so design conclusions are source-based, and screenshots/full model tests remain outstanding.

Research inspiration is labelled separately from demonstrated improvements. No proposed feature claims established predictive lift or betting profitability. The smallest dependable system remains Streamlit plus a serialized worker, immutable analytical snapshots and a transactional decision ledger.
