# 16 feature enhancements with implementation sketches

These are proposals, not installed features. Each code block is an original core implementation sketch; input contracts are stated with the entry. Production integration also needs persistence, access control where relevant, and the listed acceptance checks. Priorities and effort definitions are in [the index](README.md). Sources S01–S17 link to [the research report](06_RESEARCH_AND_INSPIRATION.md).

## F01 — Confirmed-field tournament command center

**Priority: P0 · Effort: M · Type: harden existing hub.** A golfer's odds only mean something in the actual field. Replace ranking-selected entrants with a timestamped roster and put field changes, cut rules, venue and prices in one event workspace. Integrate `models/predict_upcoming.py`, `utils/tournament_hub.py`; depends on B01/B02/M01. S01 inspiration.

```python
import pandas as pd

def roster_status(event_id, roster, features):
    # roster: event_id, player_id, status, observed_at
    entrants = roster.loc[roster.event_id.eq(event_id)].copy()
    entrants = entrants.sort_values('observed_at').drop_duplicates(
        ['event_id', 'player_id'], keep='last')
    active = entrants.loc[entrants.status.eq('entered')]
    if active.empty:
        raise ValueError('No confirmed entrants; forecast unavailable')
    return active.merge(features, on='player_id', how='left',
                        validate='one_to_one', indicator=True)
```

**Acceptance:** entrants match the provider event; qualifiers without historical features remain visible with a cold-start state. Missing fields yield unavailable forecasts, not a fabricated top-156 list.

## F02 — Exact-price decision lab

**Priority: P0 · Effort: M · Type: replace unsafe value labels.** Show fair price, actual offer, timestamp, market terms and expected unit-stake return. A model/consensus difference is not automatically profitable at an offered price. Integrate `enrich_predictions_with_odds`, `utils/betting_tools.py`; depends on B02/B08/M04. S01/S15.

```python
import math

def price_card(probability, decimal_odds):
    p, d = float(probability), float(decimal_odds)
    if not (math.isfinite(p) and math.isfinite(d)
            and 0 < p < 1 and d > 1):
        raise ValueError('Need a valid probability and offered price')
    return {'fair_decimal': 1 / p, 'offered_decimal': d,
            'breakeven_probability': 1 / d,
            'edge_pp': 100 * (p - 1 / d), 'ev_per_unit': p * d - 1}

def place_decimal(win_decimal, fraction):
    return 1 + (win_decimal - 1) * fraction
```

**Acceptance:** .02 at decimal 101 gives EV 1.02; decimal 11 at quarter terms gives place decimal 3.5. Void, commission and placement-dead-heat settlement remain separate explicit rules.

## F03 — Forward paper-pick journal with honest settlement

**Priority: P0 · Effort: M · Type: harden existing ledger.** Freeze the decision before play; record actual available price, rule version, thesis and forecast run. Provide honest settled ROI, unresolved count and drawdown. Integrate `utils/performance.py`, `db/schema.py`; depends on B05/B08/M03. S02/S15.

```python
import pandas as pd

def journal_summary(records):
    settled = records.loc[records.status.eq('settled')].copy()
    settled = settled.sort_values(['settled_at', 'pick_id'])
    pnl = pd.to_numeric(settled.pnl, errors='raise')
    stake = pd.to_numeric(settled.stake, errors='raise')
    equity = pnl.cumsum()
    high_water = equity.cummax().clip(lower=0)
    return {'settled': len(settled),
            'pending': int(records.status.eq('pending').sum()),
            'roi': float(pnl.sum() / stake.sum()) if stake.sum() > 0 else None,
            'max_drawdown': float((equity - high_water).min())
                if len(equity) else 0.0}
```

**Acceptance:** initial losses count toward drawdown; pending bets never enter settled ROI; ingestion and settlement are idempotent and prices precede the decision.

## F04 — “Why did the forecast move?” detective

**Priority: P1 · Effort: M · Type: new.** Attribute probability changes to field, skill, course and weather by staged recomputation. The existing gain table cannot explain a player's changing probability. Integrate forecast run artifacts; depends on B03/B04/M02. S01/S04.

```python
import pandas as pd

def movement_bridge(stages):
    # Ordered mapping of stage name -> Series indexed by canonical player ID.
    frame = pd.DataFrame(stages)
    if frame.isna().any().any():
        raise ValueError('Use a common player universe; label entrants separately')
    delta = frame.diff(axis=1).iloc[:, 1:]
    return delta.assign(total_change=frame.iloc[:, -1] - frame.iloc[:, 0])
```

**Acceptance:** components add to the total change. Explain that attribution depends on stage order; use order averaging for richer analysis. Do not label these causal effects.

## F05 — Compare golfers using equivalent evidence

**Priority: P1 · Effort: S · Type: extend player analytics.** Compare two to four players over the same round/time window, with SG, variance, fit and freshness. Integrate `pages/2_Player_Course_Analytics.py`; depends on timestamped rounds. S03/S12.

```python
import pandas as pd

def compare_players(rounds, player_ids, cutoff, window=20):
    history = rounds.loc[rounds.observed_at.lt(cutoff)
                         & rounds.player_id.isin(player_ids)].copy()
    history = history.sort_values('round_start')
    history = history.groupby('player_id').tail(window)
    return history.groupby('player_id').agg(
        rounds=('sg_total', 'count'), skill=('sg_total', 'mean'),
        volatility=('sg_total', 'std'), approach=('sg_app', 'mean'),
        putting=('sg_putt', 'mean'), latest=('observed_at', 'max'))
```

**Acceptance:** identical window definitions and missing-data labels; compare opportunity-adjusted round statistics rather than mixed two-/four-round tournament totals.

## F06 — Field-change sandbox

**Priority: P1 · Effort: S · Type: new.** Explore a withdrawal or qualifier scenario and show how remaining probability mass changes. Integrate the tournament hub; depends on confirmed roster and B03. S01.

```python
import pandas as pd

def conditional_withdrawal(probabilities, removed_ids):
    # Simplified conditional model; full tournament simulation should rerun.
    p = probabilities.copy().astype(float)
    if p.isna().any() or (p < 0).any():
        raise ValueError('Invalid base distribution')
    p.loc[p.index.isin(removed_ids)] = 0
    if p.sum() <= 0:
        raise ValueError('No active probability mass remains')
    return p / p.sum()
```

**Acceptance:** excluded players remain zero; all-withdrawn scenario is unavailable; visible scenario label and no mutation of the published forecast. Conditional renormalization is not equivalent to an eligibility/skill resimulation.

## F07 — Tee-time weather exposure explorer

**Priority: P1 · Effort: L · Type: replace synthetic wave prototype.** Compare real hourly exposures and alternative forecast runs. Integrate `utils/tournament_weather.py`, tee-time data; depends on B02/M09. S01.

```python
import pandas as pd

def tee_time_exposure(tees, hourly, cutoff):
    # hourly: course_id, forecast_issued_at, valid_at, wind_mph
    allowed = hourly.loc[hourly.forecast_issued_at.le(cutoff)].copy()
    latest = allowed.groupby('course_id').forecast_issued_at.transform('max')
    allowed = allowed.loc[allowed.forecast_issued_at.eq(latest)]
    return pd.merge_asof(
        tees.sort_values('tee_time'), allowed.sort_values('valid_at'),
        left_on='tee_time', right_on='valid_at', by='course_id',
        direction='nearest', tolerance=pd.Timedelta('1h'))
```

**Acceptance:** issue time never follows decision time; local timezone/DST handled; display missing coverage. Production exposure aggregates all scheduled holes/round duration rather than just starting weather.

## F08 — Live replay and checkpoint laboratory

**Priority: P1 · Effort: L · Type: extend live trajectories.** Scrub through historical checkpoints, see current and previously published forecasts, and identify surprise swings. Integrate `live/tournament_tracker.py`, live page; depends on B04/M10. S02/S04.

```python
import pandas as pd

def replay_checkpoint(snapshots, event_id, timestamp):
    eligible = snapshots.loc[snapshots.event_id.eq(event_id)
                             & snapshots.observed_at.le(timestamp)]
    if eligible.empty:
        return eligible
    run = eligible.sort_values('observed_at').iloc[-1].run_id
    return eligible.loc[eligible.run_id.eq(run)].sort_values('position')
```

**Acceptance:** whole-run snapshots avoid mixing observation times; replay cannot access future rows; completed event official winner has probability one under an official final state.

## F09 — One-and-done season planner

**Priority: P2 · Effort: L · Type: new.** Help users allocate golfers across the season given use-once rules, purses and event schedules. Existing FedEx simulation does not solve this decision. Inputs require expected payout per player/event and a participation forecast. S03 inspiration; depends on M06/B02.

```python
from functools import lru_cache

def plan_small_season(expected_payout):
    # Small candidate matrix [event][player]; production uses MILP.
    n_events, n_players = len(expected_payout), len(expected_payout[0])
    if n_players < n_events:
        raise ValueError('Need enough eligible unused golfers')
    @lru_cache(None)
    def solve(event, used):
        if event == n_events:
            return 0.0, ()
        choices = []
        for p in range(n_players):
            if not used & (1 << p):
                value, picks = solve(event + 1, used | (1 << p))
                choices.append((expected_payout[event][p] + value, (p,) + picks))
        return max(choices)
    return solve(0, 0)
```

**Acceptance:** no golfer reused; participation uncertainty and changing rules visible; benchmark against greedy selection. Cap candidate count because this exact sketch has exponential state growth.

## F10 — DFS portfolios with exposure and downside views

**Priority: P2 · Effort: L · Type: replace exhaustive optimizer.** Optimize lineups and then diversify a portfolio using salary, ownership and simulated point distributions. Integrate `utils/betting_tools.py`; depends on M06 and timestamped salaries. Optional dependency: SciPy. S03 inspiration.

```python
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

def single_lineup(salary, projected_points, cap=50000):
    salary, points = np.asarray(salary), np.asarray(projected_points)
    n = len(salary)
    constraints = [LinearConstraint(np.ones((1, n)), 6, 6),
                   LinearConstraint(salary[None, :], -np.inf, cap)]
    result = milp(c=-points, integrality=np.ones(n),
                  bounds=Bounds(np.zeros(n), np.ones(n)),
                  constraints=constraints, options={'time_limit': 10})
    if not result.success:
        raise ValueError('No verified optimal lineup within the time limit')
    return np.flatnonzero(result.x > .5)
```

**Acceptance:** salary/roster rules hold; multi-lineup version adds exposure caps, duplicate constraints and contest-specific ownership assumptions. This sketch solves one lineup, not the entire portfolio problem.

## F11 — Matchup lab with ties, voids and shared draws

**Priority: P1 · Effort: M · Type: harden existing heuristic.** Show price-sensitive head-to-head decisions from common event simulations. Integrate `h2h_win_probability`; depends on M06/M08/B08. S01/S15.

```python
import numpy as np

def matchup_from_draws(score_a, score_b):
    a, b = np.asarray(score_a), np.asarray(score_b)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        raise ValueError('No jointly completed score draws')
    a, b = a[valid], b[valid]
    win, tie, loss = (a < b).mean(), (a == b).mean(), (a > b).mean()
    return {'win': float(win), 'tie': float(tie), 'loss': float(loss),
            'conditional_win_if_no_tie': float(win / (win + loss))
                if win + loss > 0 else None}
```

**Acceptance:** probabilities sum to one; ties and withdrawals follow provider rules; no cross-event comparison. Conditional probability is suitable only when tie-void terms apply.

## F12 — Tournament passport and hole-demand atlas

**Priority: P2 · Effort: M · Type: extend Course DNA.** Persist venue/rotation history, score distributions and a map of which skills each hole demands. Separate event branding from venue identity. Integrate course metadata and history. Depends on B02/M07; S04/S05.

```python
import pandas as pd

def course_passport(event_courses, holes, event_id):
    venues = event_courses.loc[event_courses.event_id.eq(event_id)]
    atlas = venues.merge(holes, on='course_id', how='left',
                         validate='many_to_many')
    return atlas[['course_id', 'round', 'hole_number', 'par', 'yardage',
                  'approach_weight', 'hazard_index', 'geometry_source']]
```

**Acceptance:** multi-course round assignments are explicit; no invented hole geometry or generic tournament-name course joins; show data license and capture date for geometry.

## F13 — Saved research recipes and local watchlists

**Priority: P1 · Effort: S · Type: new.** Preserve a repeatable thesis: golfers with improving approach play, enough measured rounds and a minimum available price. Start with downloadable JSON before accounts. Integrate comparison/table filters; S03.

```python
import json

def export_recipe(event_id, players, filters):
    allowed = {'window_rounds', 'min_rounds', 'min_decimal', 'min_sg_app'}
    if set(filters) - allowed:
        raise ValueError('Unknown research filter')
    return json.dumps({'schema_version': 1, 'event_id': str(event_id),
                       'player_ids': [str(p) for p in players],
                       'filters': filters}, indent=2)
```

**Acceptance:** imports validate size, schema and IDs; recipes contain no credentials; comparison is reproducible with a run ID. Session watchlists need durable user scope only when accounts are introduced.

## F14 — Sustainable-form versus hot-putting explorer

**Priority: P1 · Effort: M · Type: extend form momentum.** Explain whether recent improvement came from stable long-game skill or uncertain putting. Display shrinkage and sample count; avoid simplistic “putting does not matter” conclusions. Integrate `utils/form_momentum.py`; depends on M05/B06. S01/S12/S13.

```python
def shrunk_component(observed_mean, rounds, prior_mean,
                     observation_variance, prior_variance):
    if rounds <= 0 or prior_variance <= 0 or observation_variance <= 0:
        raise ValueError('Need positive evidence and variances')
    measurement_variance = observation_variance / rounds
    weight = prior_variance / (prior_variance + measurement_variance)
    return {'estimate': prior_mean + weight * (observed_mean - prior_mean),
            'evidence_weight': weight, 'rounds': rounds}
```

**Acceptance:** estimate tends toward prior for tiny samples; component variance is learned on prior folds; forecasts compare favorably to unshrunk form on untouched events.

## F15 — Post-event thesis autopsy

**Priority: P1 · Effort: M · Type: new.** Separate a losing selection with positive estimated EV from a bad price, stale information or model miss. Compare the frozen expected SG components with realized ones. Depends on F03/B03/M15; S15.

```python
import pandas as pd

def component_postmortem(frozen, realized):
    joined = frozen.merge(realized, on=['event_id', 'player_id'],
                          suffixes=('_forecast', '_actual'),
                          validate='one_to_one')
    for component in ['ott', 'app', 'arg', 'putt']:
        joined[f'{component}_surprise'] = (
            joined[f'sg_{component}_actual'] - joined[f'sg_{component}_forecast'])
    return joined
```

**Acceptance:** hindsight never edits the thesis or probability; “bad luck” is not assigned from one event alone; analysis includes missing shot/round coverage.

## F16 — Cross-tour newcomer scouting bridge

**Priority: P3 · Effort: XL · Type: new, gated.** Surface rookies and qualifiers whose ability is hidden by sparse PGA history. Extend to LPGA/DP World/Korn Ferry only with adequate data and documented cross-tour adjustment. Integrate registry and skill states; depends on M05/M12. S01/S08.

```python
def translate_skill(source_sg, estimated_tour_offset,
                    source_variance, offset_variance):
    # Offset and variances must be estimated on historical crossover players.
    if source_variance < 0 or offset_variance < 0:
        raise ValueError('Variances cannot be negative')
    return {'pga_equivalent_sg': source_sg + estimated_tour_offset,
            'variance': source_variance + offset_variance,
            'label': 'Cross-tour estimate; wider uncertainty'}
```

**Acceptance:** leave-player-out crossover validation, tour-specific evaluation, identity reconciliation and provider permissions precede new public markets. No transfer coefficient is hardcoded as established truth.
