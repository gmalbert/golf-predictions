# Data Dictionary

Definitions for the calculated Betting Tools results, course-fit metrics, and Player Stats & Features columns used by the site.

---

## Betting Tools

### Each-way calculator

Inputs: win probability, top-5 probability, decimal win odds. The place fraction is `25%` and five places are assumed.

| Field | Type | Meaning |
|---|---|---|
| `places` | integer | Number of each-way places paid (currently 5). |
| `win_ev` | float | Expected value of the win leg per 1 unit staked: `win_prob × (odds − 1) − (1 − win_prob)`. |
| `place_ev` | float | Expected value of the place leg per 1 unit staked, using place odds of `odds × 0.25`. |
| `each_way_ev` | float | Average of the win and place leg EV. |
| `recommendation` | `BET` / `PASS` | `BET` when `each_way_ev > 0.05`, otherwise `PASS`. |

### DK Pick 6 probability

Inputs: projected stat mean, projected standard deviation, and the DraftKings line.

| Field | Type | Meaning |
|---|---|---|
| `line` | float | DraftKings over/under line. |
| `over_probability` | float | Normal-approximation probability of exceeding the line: `0.5 × erfc(z / √2)`, where `z = (line − mean) / max(std, 0.1)`. |
| `under_probability` | float | `1 − over_probability`. |
| `recommendation` | `OVER` / `UNDER` / `PASS` | `OVER` when over probability ≥ 0.60, `UNDER` when ≤ 0.40, otherwise `PASS`. |

### Head-to-head matchup

Inputs: two players, their field rows, and the course name.

| Field | Type | Meaning |
|---|---|---|
| `player_a` | string | First selected player. |
| `player_b` | string | Second selected player. |
| `p_a_wins` | float | Logistic head-to-head probability for player A. |
| `p_b_wins` | float | `1 − p_a_wins`. |
| `a_course_fit` | float | Player A's course-fit score. |
| `b_course_fit` | float | Player B's course-fit score. |
| `recommendation` | string | The favoured player when `p_a_wins > 0.52` or `p_a_wins < 0.48`; otherwise `PASS`. |

The probability uses `1 / (1 + exp(−2 × diff))`, where `diff = 0.6 × (SG total A − SG total B) + 0.4 × (course fit A − course fit B)`.

---

## Course Fit

Course fit is an explanatory score built from strokes-gained components. It is not a guarantee and uses only prior tournament data.

| Field | Type | Meaning |
|---|---|---|
| `course_fit` | float | Weighted sum of `sg_ott`, `sg_app`, `sg_arg`, and `sg_putt`. Higher is better. |
| `sg_ott` | float | Strokes gained: off the tee. |
| `sg_app` | float | Strokes gained: approach. |
| `sg_arg` | float | Strokes gained: around the green. |
| `sg_putt` | float | Strokes gained: putting. |

Default weights: OTT 25%, APP 35%, ARG 20%, PUTT 20%. Course-specific overrides are defined in `utils/course_fit.py` (for example, Augusta National weights APP more heavily at 40%).

---

## Player Stats & Features

Dates are Eastern Time calendar dates (`YYYY-MM-DD`), without a time component.

### Identity and result

| Column | Meaning |
|---|---|
| `name` | Player display name. |
| `date` | Tournament start date in ET. |
| `tournament` | Tournament name. |
| `year` | Season year. |
| `numeric_total_score` | Total score relative to par. Lower is better. |
| `tournament_rank` | Finish position in the tournament. `1` is the winner. |

### Prior form

| Column | Meaning |
|---|---|
| `prior_count` | Number of prior recorded events for the player. |
| `prior_avg_score` | Average score across all prior events. |
| `prior_std_score` | Standard deviation of prior scores. |
| `prior_avg_score_5` / `_10` | Average score over the previous 5 / 10 events. |
| `prior_std_score_5` / `_10` | Score standard deviation over the previous 5 / 10 events. |
| `prior_top10_rate_5` / `_10` | Share of previous 5 / 10 events finished in the top 10. |
| `last_event_score` | Score in the player's previous event. |
| `last_event_rank` | Finish position in the previous event. |
| `days_since_last_event` | Days between the previous event and this event. |
| `tournaments_last_365d` | Number of events played in the prior 365 days. |
| `season_to_date_avg_score` | Average score earlier in the same season. |
| `course_history_avg_score` | Prior average score at this course/tournament. |
| `career_best_rank` | Best career finish in the dataset. |
| `played_last_30d` | `1` if the player competed in the prior 30 days, otherwise `0`. |

### OWGR

| Column | Meaning |
|---|---|
| `owgr_rank_current` | Official World Golf Ranking at tournament time. |
| `owgr_rank_4w_ago` / `_12w_ago` / `_52w_ago` | World rank 4 / 12 / 52 weeks earlier. |
| `owgr_points_current` | Average OWGR points at tournament time. |
| `owgr_rank_change_4w` / `_12w` / `_52w` | Rank change over the corresponding window. Negative means improvement. |
| `owgr_data_staleness_days` | Days between the ranking snapshot and the tournament date. |

---

## Exports

- **CSV** includes every displayed column and every filtered row.
- **PDF** includes 12 key columns and every filtered row, formatted as a readable A3 landscape report.
- Blank values in CSV mean the source field was unavailable for that player/tournament.
