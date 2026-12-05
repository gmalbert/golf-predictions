# Research, experts, comparable products and GitHub inspiration

Reviewed October 1, 2026. These are primary sources. Product observations refer to public pages; authenticated tools were not exhaustively tested. GitHub patterns are inspiration, not performance endorsements. Source code examples elsewhere in this assessment are original sketches. Inspect licenses, provider terms, and data permissions before adopting code/data; public viewing does not establish a right to redistribute it.

## Comparable sites

### S01 — Data Golf: method, field updates and uncertainty

[Predictive methodology](https://datagolf.com/predictive-model-methodology/) and [FAQ](https://datagolf.com/frequently-asked-questions).

Their methodology explains differences in predictability across SG components and how recent round performance updates player estimates. The FAQ describes field/tee-time updates and simulation error. Adapt the idea of separating baseline skill from event-specific adjustments; publish our own assumptions and simulation precision. Applies to F01/F04/F14, M05/M07/M08/M09/M10. This is method inspiration, not evidence Fairway Oracle will match their accuracy. Shot-level access cannot be assumed for this project.

### S02 — Data Golf: public live-model evaluation

[Live model evaluation](https://datagolf.com/live-model-evaluation).

The page evaluates outcome probabilities at different tournament checkpoints and explains dependence among repeated live snapshots. Adapt checkpoint-specific calibration and tournament-clustered uncertainty. Applies to F03/F08, M06/M10/M15/M16.

### S03 — Betsperts: condition filters and rolling views

[Rolling averages](https://betspertsgolf.com/golf-betting/new-rabbit-hole-feature-rolling-averages) and [finishing-position exploration](https://betspertsgolf.com/golf-betting/dive-into-the-data-use-the-rabbit-holes-finishing-position-page).

Public descriptions show rolling statistical exploration and condition filtering. Adapt comparison windows and reusable research filters, with explicit sample sizes to avoid tiny-sample storytelling. Applies to F05/F13/F14, D05/D08/D12.

### S04 — PGA TOUR: contextual live viewing

[TOURCAST AI commentary announcement](https://beta.pgatour.com/article/news/latest/2025/03/10/pga-tour-is-debuting-ai-shot-commentary-in-tourcast-powered-by-shotlink-the-players-championship-tpc-sawgrass).

The TOUR describes written context for shots. Adapt grounded probability-change narratives and useful event context; start with deterministic summaries. A 3D shot-tracking clone would depend on expensive data rights and graphics work. Applies to F04/F08/F12, D14. No generative-AI service is necessary for the first implementation.

## GitHub repositories

### S05 — OpenGolfApp

[cner-smith/opengolfapp](https://github.com/cner-smith/opengolfapp).

Repository documentation describes course/holes/tees, shot analysis, migrations and resumable course crawling. Adapt course identity and progressive course-map experiences, not an unrelated consumer shot-tracking product. Applies to F12/B02. Course geometry sources have separate data licenses.

### S06 — Golf pipeline

[aImErYbArRaUlT/golf-pipeline](https://github.com/aImErYbArRaUlT/golf-pipeline).

Its README describes raw-to-conformed-to-analysis layers and data-quality gates for launch-monitor records. Adapt the layered data pattern and provider contracts. The BigQuery/Airflow/Spark stack would be disproportionate here initially; Parquet plus a small relational ledger is enough. Applies to B01/B06/B08/B10.

### S07 — MLflow

[mlflow/mlflow](https://github.com/mlflow/mlflow).

Adapt experiment/model lineage and promotion gates. Begin with a JSON manifest; introduce MLflow when several competing runs need coordination. Applies to B03/M16.

### S08 — Feast

[feast-dev/feast](https://github.com/feast-dev/feast).

Adapt point-in-time feature retrieval and consistent training/serving contracts. A bespoke timestamped feature table is a reasonable first step; installing a feature-store service is optional. Applies to B06/M01/M02.

### S09 — Optuna

[optuna/optuna](https://github.com/optuna/optuna).

Use bounded experiment search after temporal folds and objective functions are correct. The repository already includes Optuna; prioritize evaluating existing models over more architecture choices. Applies to M13/M16.

### S10 — NGBoost

[stanfordmlgroup/ngboost](https://github.com/stanfordmlgroup/ngboost) and [Duan et al., ICML 2020](https://proceedings.mlr.press/v119/duan20a.html).

Distributional boosting is a candidate for learning both expected round scores and predictive dispersion. Compare to a simple residual model first. Applies to M08/M13. A paper benchmark does not establish golf profitability.

### S11 — Streamlit

[streamlit/streamlit](https://github.com/streamlit/streamlit), [navigation](https://docs.streamlit.io/develop/api-reference/navigation/st.navigation), [fragments](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment), [dataframes](https://docs.streamlit.io/develop/api-reference/data/st.dataframe), [themes](https://docs.streamlit.io/develop/concepts/configuration/theming).

Use native navigation, selectable tables, forms, demand-loaded panels, cached reads and isolated live refreshes. API availability should be checked in the project's installed version; requirements currently allow versions older than the latest docs. Applies throughout the design report and B07. Native primitives avoid fragile internal CSS selectors.

## Research and expert implications

### S12 — Mark Broadie: strokes gained

[Assessing Golfer Performance on the PGA TOUR, Interfaces 2012](https://business.columbia.edu/sites/default/files-efs/pubfiles/4996/assessing_golfer_performance.full.pdf).

Broadie's work decomposes performance into comparable shot contributions. Prefer explainable SG states and opportunity-adjusted features to raw total tournament scores, which mix round counts and course difficulty. Applies to F14/M05/M07/M08. The PDF was identified from the author's university source; this assessment does not reproduce its tables or claim to replicate its empirical results.

### S13 — Ryan S. Brill and Abraham J. Wyner: putting uncertainty

[Putting Skill as Nearly Indistinguishable from Noise, 2025 preprint](https://arxiv.org/abs/2506.21822).

The abstract reports that putting ability is less reliably estimated than tee-to-green skill in their analysis. Use this as a hypothesis for component-specific shrinkage and noisy-form displays. Do not conclude putting is irrelevant or set its coefficient to zero by fiat. Applies to F14/M05/M07. Preprint status and applicability to our sample remain limitations.

### S14 — Guo, Pleiss, Sun and Weinberger: calibration

[On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html).

The paper motivates post-hoc temperature calibration. For this project, fit tournament-level temperature on forward validation after all forecast transformations, then evaluate the untouched test period. It studied different model/data settings; our event-softmax sketch is an adaptation, not their golf-tested implementation. Applies to M04.

### S15 — Gneiting and Raftery: proper scoring rules

[Strictly Proper Scoring Rules, Prediction, and Estimation, JASA 2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf).

Use log score, Brier and distributional scores to reward honest probabilities. Ranking hits and betting returns answer other questions; none substitutes for calibration. Applies to M03/M04/M15/M16.

### S16 — Gibbs and Candès: adaptive uncertainty

[Adaptive Conformal Inference Under Distribution Shift, 2021](https://arxiv.org/abs/2106.00170).

The paper studies online prediction sets when distributions change. Golf has dependent observations and changing conditions; a simple rolling residual interval is a useful diagnostic but not automatically guaranteed conformal coverage. Validate event/time slices before stronger claims. Applies to M14/M15.

### S17 — Accessible interfaces

[W3C WCAG 2.2 quick reference](https://www.w3.org/WAI/WCAG22/quickref/).

Use visible labels, keyboard access, readable contrast and non-color indicators. Run a rendered audit; code review cannot certify accessibility. Applies to D04/D09/D10/D11/D14.

## What to borrow and what to postpone

Borrow transparent methodology, cohort filters, checkpoint evaluation, context-preserving navigation, durable IDs and immutable data snapshots. Postpone proprietary shot-tracking replicas, large orchestration stacks, autonomous wagering, and a neural-model upgrade until the simpler system is measured and trustworthy. These postponements are scope recommendations based on this repository, not claims about the cited products.
