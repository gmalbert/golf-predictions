# Frontier Enhancement Blueprint

Existing docs cover player identity, OWGR, scraping, strokes-gained features, baseline/deep models, course embeddings, bankroll, live tracking, alerts, and evaluation. The next step is a coherent hole-level distribution with weather-wave and withdrawal risk.

## Latent strokes-gained state model

Estimate time-varying skill by component (off tee, approach by distance, around green, putting) with hierarchical shrinkage and measurement error. Combine it with course-hole requirements instead of relying only on tournament aggregates.

```python
expected_hole = (player_state @ hole_skill_weights
                 + wind_effect(wind_speed, wind_angle, hole_bearing)
                 + lie_weather_effect(rain, firmness)
                 + course_setup)
```

Simulate hole scores with correlated player-skill draws so win/top-N/matchup probabilities remain coherent.

## Wave bias and competing risks

Use forecast distributions, not daily averages, for tee-time weather; estimate wave bias with uncertainty. Model withdrawal, missed cut, suspension, and incomplete rounds as competing risks. Do not silently treat withdrawals as ordinary poor scores.

## Data additions

- Hole geometry/setup, pin positions where available, firmness/rough, and weather by tee time.
- Shot-level dispersion and approach-distance buckets.
- Travel/rest, injury/withdrawal news, caddie/equipment changes only when reliably sourced.
- Timestamped field, tee time, and price observations across outright, placement, and matchup markets.

## Product additions

- Tee-time weather scenario comparison.
- Course-fit decomposition by skill component and hole type.
- Live cut/win probability trajectory with feed latency.
- Correlated exposure across outright, top-N, and matchup bets.
- Withdrawal/data-coverage warnings and deliberate no-bet states.

## Gates

Use tournament-forward validation and course/player cold-start slices. Report CRPS for finish distribution, log loss/calibration for top-N, matchup calibration, withdrawal hazard, CLV, and drawdown. Benchmark against OWGR, market, and simple strokes-gained baselines; require scenario calibration under high-wind and weather-delay events.
