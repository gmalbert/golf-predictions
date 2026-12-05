# Verification and limits

Completed for the October 1, 2026 assessment. The assessment changed only new files under `docs/assessment_2026_10/`; existing modified and untracked application work was preserved. No commit, push, deployment, provider acquisition or alert delivery was performed.

## Documentation checks

- Four enhancement categories contain exactly 16 numbered proposals each: **64 total**.
- Every proposal has a priority, effort, code block and acceptance criterion, plus integration/dependency context.
- All **58 Python code blocks** parse successfully. TOML examples parse with the standard library.
- SQL identity/ledger schemas were executed in a scratch SQLite database.
- Local report links and backlog anchors are checked during final inspection; web links were obtained through browsing, not assumed from memory. Primary source pages are annotated in the research report.

## Focused code-sketch checks

The [verification script](verify_assessment.py) executed these original examples:

| Examples | Behavior verified |
|---|---|
| F02 | Exact unit-stake EV and fractional-to-decimal placement price |
| F03 | Starting-loss drawdown and exclusion of pending picks from ROI |
| F06 | Withdrawn players stay zero; all-inactive scenarios rejected |
| F09 | Two-event allocation beats greedy selection without reusing golfers |
| F11 | Matchup win/tie/loss probabilities partition outcomes |
| D10/D13 | Unavailable evidence state and safe URL encoding |
| B08 | Complete one-winner book normalization; incomplete book rejected |
| B04 | Latest pointer switches to new run; temporary files cleaned |
| B02/B05/B16 | SQL schemas execute; backup reproduces a ledger record and passes integrity check |
| M04 | Field-softmax sums to one and is invariant to constant score shifts |
| M06 | Tied-leader winner shares sum to one; win/top-N nesting |
| M10/M14 | Evidence updates skill and variance; elapsed-time uncertainty affects updates |
| M15 | Efficient CRPS matches the pairwise definition, including a singleton |
| M16 | Paired event improvement interval on aligned example losses |

The first backup check exposed an unclosed SQLite connection on Windows. The example and verifier now explicitly close connections, and the verification script passes. These checks validate selected algorithms and integration boundaries; they do not establish model performance or production readiness.

## Current-application probes

Read-only calls to existing `utils.performance`, `utils.betting_tools`, `utils.frontier` and `utils.probability` reproduced the pricing/drawdown and uniform-shock findings. Saved CSV probability sums were inspected. Their numerical outcomes appear in [the assessment](01_CURRENT_STATE.md#read-only-mathematical-probes-performed).

## Reproduce the documentation checks

Run with Python 3.11+ and NumPy/pandas available:

```powershell
python docs/assessment_2026_10/verify_assessment.py
```

In this session, the desktop-bundled Python executable was used because Python was not available by its short command name. No new dependency was installed.

## Outstanding verification

Streamlit, XGBoost, scikit-learn, pytest, Plotly, a Parquet engine and optional proposed frameworks are unavailable in the supplied runtime. Therefore:

- UI screenshots, accessibility, mobile layout and actual interaction latency were not verified.
- Existing project tests, retraining, Parquet coverage and ML integration examples were not executed.
- Docker builds, GitHub Actions/YAML execution and deployed readiness were not tested.
- Archived/live provider data completeness, market terms, redistribution rights and historical forecast availability need a provider review.
- Statistical gains, actual betting ROI and user demand are hypotheses to test during implementation.

No deployed site URL was supplied for a rendered review. The report remains useful as a comprehensive code/architecture and research assessment; visual conclusions are explicitly source-based.
