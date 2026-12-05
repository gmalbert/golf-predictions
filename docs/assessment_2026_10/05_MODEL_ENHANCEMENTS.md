# 16 model enhancements with implementation sketches

The goal is a calibrated distribution for the actual event under the information available when the forecast was published. These are original statistical sketches, not fitted replacements. Priors, coefficients, thresholds and model choices require forward validation; examples do not establish a betting edge. Sources S01–S17 are in [the research report](06_RESEARCH_AND_INSPIRATION.md).

## M01 — Forecast-time dataset and label availability audit

**Priority: P0 · Effort: L · Integration: training, features and backtester.** Remove full-season SG and realized event weather from pre-event training until genuine historical snapshots exist. Split by event, and require training labels to have been published before the next forecast. A date-based split alone cannot remove future information inside a feature. S08/S15.

```python
import pandas as pd

def forward_partition(rows, cutoff, heldout_event_id):
    train = rows.loc[rows.result_available_at.lt(cutoff)
                     & rows.feature_available_at.le(rows.decision_at)
                     & rows.event_id.ne(heldout_event_id)].copy()
    test = rows.loc[rows.event_id.eq(heldout_event_id)].copy()
    if not test.feature_available_at.le(test.decision_at).all():
        raise ValueError('Held-out event has future features')
    if set(train.event_id) & set(test.event_id):
        raise ValueError('Event straddles train and test')
    return train, test
```

**Acceptance:** mutate all future observations and verify earlier forecasts remain identical; event-grouped train/tune/calibration/test partitions; overlapping-event labels withheld until available. Existing AUC/AP claims remain provisional pending rerun. Dependencies: B01/B06.

## M02 — Rebuild next-event features and official outcome targets

**Priority: P0 · Effort: L · Integration: `build_features`, `build_current_player_features`.** Preserve official finishes/playoff winners and completed-round counts instead of deriving final places from mixed-length cumulative scores. Use round SG or course/field-adjusted score, then rebuild current form after completed events. Refresh all target-event context and use training-fitted preprocessing. S12/S08.

```python
import pandas as pd

def pre_event_round_features(rounds, cutoff, window=20):
    known = rounds.loc[rounds.result_available_at.lt(cutoff)
                       & rounds.status.eq('complete')].copy()
    known = known.sort_values(['player_id', 'round_start'])
    recent = known.groupby('player_id').tail(window)
    return recent.groupby('player_id').agg(
        sg_total_mean=('sg_total_adjusted', 'mean'),
        sg_total_std=('sg_total_adjusted', 'std'),
        measured_rounds=('sg_total_adjusted', 'count'),
        last_round_at=('round_start', 'max'))
```

**Acceptance:** a newly completed event enters the next forecast once; missed-cut players have explicit status/round count; official winner identity reconciled; missing features never become performance zeros. `features/build_features.py` currently reconstructs ranks from `numeric_total_score`; evaluate against official provider finishes before trusting labels.

## M03 — Same-pipeline, priced walk-forward evaluation

**Priority: P0 · Effort: L · Integration: `evaluation/backtester.py`.** Replay the exact serving pipeline and join prices that existed at decision time. Eliminate the fixed 21.0 payout from claimed ROI. Benchmark forecast quality separately when historical prices are absent. S15/S02.

```python
import pandas as pd

def offers_at_decision(decisions, offers):
    keys = ['event_id', 'player_id', 'market', 'book']
    return pd.merge_asof(
        decisions.sort_values('decision_at'), offers.sort_values('captured_at'),
        by=keys, left_on='decision_at', right_on='captured_at',
        direction='backward', tolerance=pd.Timedelta('30min'))

def binary_net_return(probability, offered_decimal):
    return probability * offered_decimal - 1
```

**Acceptance:** exact event/market/terms, no future or suspended offer, decision policy frozen before testing; withdrawal, commission and dead-heat settlement; missing offers yield no priced selection. Thirty minutes is a configurable initial tolerance, not a universally correct latency policy. Report tournament-clustered return intervals, selection count and drawdown. Dependencies: B08/F03.

## M04 — Tournament-level final-output calibration

**Priority: P0 · Effort: M · Integration: replace detached balanced calibration and OWGR boost.** Fit field-softmax temperature on a later calibration interval using the same final scores as serving. Avoid reweighting rare outcomes to 50/50 when fitting probabilities. If OWGR is useful, learn its contribution within the pipeline and evaluate it. S14/S15.

```python
import numpy as np

def field_softmax(scores, temperature):
    z = np.asarray(scores, dtype=float)
    if z.size == 0 or not np.isfinite(z).all() or temperature <= 0:
        raise ValueError('Valid active-field scores and temperature required')
    z = z / temperature
    z -= z.max(); exp = np.exp(z)
    return exp / exp.sum()

def fit_temperature(calibration_fields):
    # Each entry: (active-player scores, official winner positional index).
    candidates = np.geomspace(.1, 10, 81)
    losses = [np.mean([-np.log(max(field_softmax(s, t)[winner], 1e-12))
                       for s, winner in calibration_fields]) for t in candidates]
    return float(candidates[int(np.argmin(losses))])
```

**Acceptance:** untouched future field log score/calibration improve; no multiplier applied afterward; withdrawn golfers excluded before softmax and reattached at zero; empty/all-inactive fields unavailable. For legitimate multiwinner event formats define another target. Normalized row probabilities alone are not proof of calibrated winner probabilities. Dependencies: B03/M01.

## M05 — Component-specific latent SG shrinkage

**Priority: P1 · Effort: M · Integration: SG feature state.** Estimate OTT/APP/ARG/PUTT separately, accounting for measurement variance and effective weighted rounds. Short-term putting variance may warrant stronger shrinkage, but estimate this from prior data. S01/S12/S13.

```python
import numpy as np

def latent_component(values, weights, prior_mean, prior_var, round_var):
    x, w = np.asarray(values), np.asarray(weights, dtype=float)
    valid = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not valid.any() or prior_var <= 0 or round_var <= 0:
        raise ValueError('Need valid measurements and positive variances')
    x, w = x[valid], w[valid]; w /= w.sum()
    effective_n = 1 / np.square(w).sum()
    measurement_var = round_var / effective_n
    gain = prior_var / (prior_var + measurement_var)
    return {'mean': prior_mean + gain * (np.dot(w, x) - prior_mean),
            'variance': (1 - gain) * prior_var, 'effective_rounds': effective_n}
```

**Acceptance:** hyperparameters fitted using past events, new-player coverage tested, improvement by SG component reported; account for correlated rounds when estimating effective evidence. Dependencies: M02/B06.

## M06 — One coherent finish distribution for every market

**Priority: P1 · Effort: L · Integration: replace disconnected win/cut/top-N heuristics.** Simulate integer round scores, cut rules, withdrawals and official playoff winner under one tournament state. Derive all markets from shared draws. Below summarizes completed-player score draws; the cut/withdrawal engine is a separate required part. S01/S02.

```python
import numpy as np

def completed_finish_probabilities(score_draws):
    scores = np.asarray(score_draws, dtype=float)
    if scores.ndim != 2 or 0 in scores.shape or not np.isfinite(scores).all():
        raise ValueError('Use completed-player score draws only')
    # Strictly better scores define tied finish position.
    rank = 1 + (scores[:, :, None] > scores[:, None, :]).sum(axis=2)
    first = rank == 1
    # Equal playoff skill is an explicit temporary assumption for tied leaders.
    win_share = first / first.sum(axis=1, keepdims=True)
    return {'win': win_share.mean(axis=0),
            'top5': (rank <= 5).mean(axis=0),
            'top10': (rank <= 10).mean(axis=0)}
```

**Acceptance:** win probabilities sum to one; win ≤ top5 ≤ top10 ≤ completion/make-cut where rules imply it. Inclusive tied top-N probabilities need not sum to N; payout share is calculated separately. Monte Carlo precision reported; production rank implementation should avoid quadratic player matrices for huge batches. Dependencies: M08/M11.

## M07 — Learned, shrunk course-demand interactions

**Priority: P1 · Effort: L · Integration: `utils/course_fit.py`, course embeddings.** Replace hand-weighted tournament-name defaults with learned course traits and player-component interactions. Share information across courses and keep course-history residuals separate. S01/S12.

```python
import pandas as pd
from sklearn.linear_model import Ridge

def interaction_design(skill, course_traits):
    # Frames aligned one-to-one by event/player index before calling.
    if not skill.index.equals(course_traits.index):
        raise ValueError('Player and event context misaligned')
    interactions = {f'{s}__{c}': skill[s] * course_traits[c]
                    for s in skill.columns for c in course_traits.columns}
    return pd.concat([skill, course_traits, pd.DataFrame(interactions)], axis=1)

def fit_course_adjustment(design, next_round_sg, penalty=20):
    return Ridge(alpha=penalty).fit(design, next_round_sg)
```

**Acceptance:** held-out course and forward-event performance improves over skill-only baseline; regularization chosen on past folds; features scaled/preprocessed on training only. Interaction availability tied to target venue, not the player's last venue. Dependencies: B02/M02/M05.

## M08 — Player-specific tournament form and heterogeneous variance

**Priority: P1 · Effort: L · Integration: round simulator/`utils/frontier.py`.** Add a player-specific event-form draw shared across that player's rounds; draw round noise separately. A common event offset shifts totals but cancels in player rankings. Learn variance by golfer/course/sample coverage. S01/S10.

```python
import numpy as np

def simulate_round_totals(expected_scores, round_sd, form_sd,
                          simulations=10000, rounds=4, seed=42):
    means = np.asarray(expected_scores, dtype=float)
    rng = np.random.default_rng(seed)
    form = rng.normal(size=(simulations, len(means))) * np.asarray(form_sd)
    round_noise = rng.normal(size=(simulations, rounds, len(means)))
    round_noise *= np.asarray(round_sd)
    scores = means[None, None, :] + form[:, None, :] + round_noise
    return scores.sum(axis=1)
```

**Acceptance:** within-player round covariance and tail outcomes match held-out data; form/round SD learned, not asserted; score discretization, cuts, holes remaining and weather exposures added for production. Common random numbers aid paired scenario comparisons. Dependencies: M05/M07.

## M09 — Hourly forecast ensembles and player weather sensitivity

**Priority: P1 · Effort: L · Integration: weather features and scenario engine.** Use archived issued forecasts, tee-time progress and hole direction. Let identical weather affect golfers differently through traits/exposure, rather than a constant shift for everyone. S01.

```python
import numpy as np

def weather_adjustments(wind_draws, exposure_weights,
                        player_sensitivity, neutral_wind=8):
    # wind_draws [simulation,hour], weights [player,hour] sum to 1 by player.
    wind, weights = np.asarray(wind_draws), np.asarray(exposure_weights)
    if not np.allclose(weights.sum(axis=1), 1) or (weights < 0).any():
        raise ValueError('Need valid per-player exposure weights')
    weighted_excess = np.maximum(wind - neutral_wind, 0) @ weights.T
    return weighted_excess * np.asarray(player_sensitivity)[None, :]
```

**Acceptance:** location/time/unit validation; weather-issue cutoff; held-out high-wind/wave calibration; coefficient uncertainty propagated. Neutral wind 8 is illustrative and must be learned/validated. Without historical forecast snapshots, label this a scenario experiment rather than backtested pre-event advantage. Dependencies: B02/B06/F07.

## M10 — Live posterior update with holes remaining

**Priority: P1 · Effort: L · Integration: live tracker.** Infer evolving skill from observed SG with measurement uncertainty, then simulate only unfinished holes under current scores and remaining course assignments. Unequal holes played cannot be handled by leaderboard position alone. S01/S02.

```python
def update_live_skill(prior_mean, prior_variance, observed_sg_per_round,
                      observation_variance):
    if prior_variance <= 0 or observation_variance <= 0:
        raise ValueError('Need positive skill and measurement variances')
    gain = prior_variance / (prior_variance + observation_variance)
    return {'mean': prior_mean + gain * (observed_sg_per_round - prior_mean),
            'variance': (1 - gain) * prior_variance}

def final_score_draws(current_strokes, remaining_hole_draws):
    # Inputs [player] and [simulation, remaining_hole, player].
    return current_strokes[None, :] + remaining_hole_draws.sum(axis=1)
```

**Acceptance:** “not started,” WD/DQ, suspension, complete event and multi-course rotations; checkpoint-specific calibration, unequal-progress replay and missing-feed abstention. Posterior update is a Gaussian starting model, not a validated pressure/clutch effect. Dependencies: B04/M06/M08/F08.

## M11 — Withdrawal and noncompletion as competing outcomes

**Priority: P1 · Effort: L · Integration: player status and simulator.** Separate start, complete, miss-cut, WD and DQ states with event-scoped records. Do not impose an arbitrary universal missing-injury no-bet rule; distinguish known status from estimated hazard and unknown evidence. S01.

```python
def completion_adjusted_probability(p_win_given_completion, p_starts,
                                    p_completes_given_start):
    values = [p_win_given_completion, p_starts, p_completes_given_start]
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError('Probabilities must lie in [0,1]')
    return {'p_complete': p_starts * p_completes_given_start,
            'p_win': p_starts * p_completes_given_start * p_win_given_completion}
```

**Acceptance:** dependencies between skill/completion modeled in shared simulation; no naive rescaling presented as coherent full-field probabilities; void-before-start rules separated from loss-after-start rules. Train hazards only with reliably timestamped sources and report uncertain coverage. Dependencies: B01/B02/M06.

## M12 — Partial pooling for majors, rookies and tours

**Priority: P2 · Effort: L · Integration: Bayesian/major prototypes.** Share information across groups rather than training tiny separate major datasets or overwriting missing rookie features. The current named major output pools all major rows; make scope explicit. S01/S13.

```python
import numpy as np

def shrink_group_residual(group_mean, group_rounds, group_round_variance,
                          global_mean, between_group_variance):
    n = np.asarray(group_rounds, dtype=float)
    variance = np.asarray(group_round_variance, dtype=float)
    if (n <= 0).any() or (variance <= 0).any() or between_group_variance <= 0:
        raise ValueError('Positive counts and variances required')
    weight = between_group_variance / (between_group_variance + variance / n)
    return global_mean + weight * (np.asarray(group_mean) - global_mean)
```

**Acceptance:** group variances estimated on past data; per-major/tour/cold-start evaluation; compare pooled model to no-group baseline. Correlated rounds reduce effective n; named models must describe their actual training population. Dependencies: M05/M16.

## M13 — Bounded distributional-model challenger

**Priority: P2 · Effort: M · Integration: model experiments.** Benchmark NGBoost or quantile boosting for round distributions against XGBoost plus a simple residual variance model. Save mean and dispersion, not only win ranking. New optional dependency: NGBoost. S09/S10.

```python
from ngboost import NGBRegressor
from ngboost.distns import Normal
from ngboost.scores import LogScore

def fit_round_distribution(X_train, y_train, X_validation, y_validation):
    model = NGBRegressor(Dist=Normal, Score=LogScore, n_estimators=500,
                         learning_rate=.03, random_state=42, verbose=False)
    model.fit(X_train, y_train, X_val=X_validation, Y_val=y_validation,
              early_stopping_rounds=30)
    return model
```

**Acceptance:** compare CRPS/log score/calibration and runtime on the same event folds; Gaussian tail adequacy checked; do not use the final holdout for hyperparameter selection. Run under a resolved dependency version. Dependencies: M01/M02/M15.

## M14 — Adaptive form state instead of fixed staleness decay

**Priority: P1 · Effort: M · Integration: replace global median decay after 90 days.** Let uncertainty grow with time away and update skill according to observed evidence. Learn drift/noise separately by component. This is a state-space sketch, not an injury predictor. S01/S16.

```python
def state_update(mean, variance, days_since_measurement,
                 drift_variance_per_day, measured_sg, measurement_variance):
    if min(variance, drift_variance_per_day, days_since_measurement) < 0:
        raise ValueError('State inputs cannot be negative')
    if measurement_variance <= 0:
        raise ValueError('Need positive measurement variance')
    predicted_variance = variance + days_since_measurement * drift_variance_per_day
    gain = predicted_variance / (predicted_variance + measurement_variance)
    return (mean + gain * (measured_sg - mean),
            (1 - gain) * predicted_variance)
```

**Acceptance:** returning-player forecasts have wider uncertainty; compare to existing fixed decay out of sample; optional age/regression dynamics learned on past data. Drift raises uncertainty but does not by itself shrink mean toward tour average. Dependencies: M05/B06.

## M15 — Proper scores, scalable CRPS and uncertainty by event

**Priority: P1 · Effort: M · Integration: probability/evaluation utilities.** Report field log score and multiclass Brier against the official winner, CRPS on modeled score distributions, and clustered intervals. Resolve duplicated labels upstream rather than automatically treating every duplicate as a dead heat. S02/S15/S16.

```python
import numpy as np

def crps_sorted(samples, observation):
    x = np.sort(np.asarray(samples, dtype=float))
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError('Finite nonempty score draws required')
    n = len(x); coefficients = 2 * np.arange(1, n + 1) - n - 1
    return float(np.abs(x - observation).mean() - (coefficients @ x) / n**2)

def event_bootstrap_interval(event_scores, repetitions=2000, seed=42):
    x = np.asarray(event_scores, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Need finite event-level scores')
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (repetitions, len(x)), replace=True).mean(axis=1)
    return np.quantile(means, [.025, .975])
```

**Acceptance:** sorted CRPS equals pairwise formula on small arrays; clusters are events, not all repeated live rows; chronological dependence may require season/block bootstrap as sensitivity. Bootstrap forecast uncertainty is not the same as Monte Carlo sampling error. Dependencies: M03/M06.

## M16 — Champion/challenger laboratory with promotion gates

**Priority: P1 · Effort: M · Integration: saved models/evaluation reports.** Always compare equal-field, OWGR-only, simple adjusted-SG and timestamped market baselines. Promote from paired event scores, calibration, latency and data reliability. Existing neural and Bayesian models are challengers until measured. S07/S09/S15.

```python
import numpy as np

def paired_improvement(champion_loss, challenger_loss,
                       repetitions=2000, seed=42):
    delta = np.asarray(champion_loss) - np.asarray(challenger_loss)
    if delta.size == 0 or not np.isfinite(delta).all():
        raise ValueError('Need aligned finite held-out event losses')
    rng = np.random.default_rng(seed)
    estimates = rng.choice(delta, (repetitions, len(delta)), replace=True).mean(axis=1)
    interval = np.quantile(estimates, [.025, .975])
    return {'mean_improvement': float(delta.mean()),
            'interval': interval.tolist(), 'supports_improvement': bool(interval[0] > 0)}
```

**Acceptance:** align identical events and availability cutoffs; record all tried experiments to avoid winner's curse; require no material deterioration in calibration/cold-start/weather slices. The bootstrap is one gate, not automatic authorization to promote; untouched forward performance and operational reliability also matter. Price-market models and independent skill models should be evaluated separately so market borrowing is transparent.
