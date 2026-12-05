import { useDocumentTitle } from "../components/Layout";
import { Caption, DataTable, PageHeader, Section, type TableColumn } from "../components/ui";

type Definition = { field: string; type: string; meaning: string };

const fieldColumns: Array<TableColumn<Definition>> = [
  { key: "field", header: "Field", render: (row) => <code>{row.field}</code>, sortValue: (row) => row.field },
  { key: "type", header: "Type", render: (row) => row.type, sortValue: (row) => row.type },
  { key: "meaning", header: "Meaning", render: (row) => row.meaning, sortValue: (row) => row.meaning },
];

const columns = (rows: Definition[]) => ({
  rows,
  columns: fieldColumns,
  dense: true,
});

const EACH_WAY: Definition[] = [
  { field: "places", type: "integer", meaning: "Number of each-way places paid (currently 5)." },
  { field: "win_ev", type: "float", meaning: "Win-leg EV: win_prob × (odds − 1) − (1 − win_prob)." },
  { field: "place_ev", type: "float", meaning: "Place-leg EV using place odds of odds × 0.25." },
  { field: "each_way_ev", type: "float", meaning: "Average of the win and place leg EV." },
  { field: "recommendation", type: "BET / PASS", meaning: "BET when each_way_ev > 0.05, otherwise PASS." },
];

const PICK6: Definition[] = [
  { field: "line", type: "float", meaning: "DraftKings over/under line." },
  { field: "over_probability", type: "float", meaning: "Normal-approximation probability of exceeding the line." },
  { field: "under_probability", type: "float", meaning: "1 − over_probability." },
  { field: "recommendation", type: "OVER / UNDER / PASS", meaning: "OVER at ≥ 60%, UNDER at ≤ 40%, otherwise PASS." },
];

const H2H: Definition[] = [
  { field: "player_a / player_b", type: "string", meaning: "The two selected players." },
  { field: "p_a_wins / p_b_wins", type: "float", meaning: "Logistic head-to-head win probabilities; they sum to 1." },
  { field: "a_course_fit / b_course_fit", type: "float", meaning: "Each player's course-fit score." },
  { field: "recommendation", type: "string", meaning: "Favoured player when the probability is outside 48–52%, otherwise PASS." },
];

const COURSE_FIT: Definition[] = [
  { field: "course_fit", type: "float", meaning: "Weighted sum of the four SG components. Higher is better." },
  { field: "sg_ott", type: "float", meaning: "Strokes gained: off the tee." },
  { field: "sg_app", type: "float", meaning: "Strokes gained: approach." },
  { field: "sg_arg", type: "float", meaning: "Strokes gained: around the green." },
  { field: "sg_putt", type: "float", meaning: "Strokes gained: putting." },
];

const FEATURE_RESULT: Definition[] = [
  { field: "name", type: "string", meaning: "Player display name." },
  { field: "date", type: "date", meaning: "Tournament start date in Eastern Time (YYYY-MM-DD)." },
  { field: "tournament", type: "string", meaning: "Tournament name." },
  { field: "year", type: "integer", meaning: "Season year." },
  { field: "numeric_total_score", type: "float", meaning: "Total score relative to par. Lower is better." },
  { field: "tournament_rank", type: "float", meaning: "Finish position. 1 is the winner." },
];

const FEATURE_FORM: Definition[] = [
  { field: "prior_count", type: "integer", meaning: "Prior recorded events for the player." },
  { field: "prior_avg_score / prior_std_score", type: "float", meaning: "Average and standard deviation of prior scores." },
  { field: "prior_avg_score_5 / _10", type: "float", meaning: "Average score over the previous 5 / 10 events." },
  { field: "prior_std_score_5 / _10", type: "float", meaning: "Score standard deviation over the previous 5 / 10 events." },
  { field: "prior_top10_rate_5 / _10", type: "float", meaning: "Top-10 finish share over the previous 5 / 10 events." },
  { field: "last_event_score / last_event_rank", type: "float", meaning: "Score and finish in the player's previous event." },
  { field: "days_since_last_event", type: "integer", meaning: "Days since the previous event." },
  { field: "tournaments_last_365d", type: "integer", meaning: "Events played in the prior 365 days." },
  { field: "season_to_date_avg_score", type: "float", meaning: "Average score earlier in the same season." },
  { field: "course_history_avg_score", type: "float", meaning: "Prior average score at this course/tournament." },
  { field: "career_best_rank", type: "float", meaning: "Best career finish in the dataset." },
  { field: "played_last_30d", type: "0 / 1", meaning: "Whether the player competed in the prior 30 days." },
];

const FEATURE_OWGR: Definition[] = [
  { field: "owgr_rank_current", type: "float", meaning: "Official World Golf Ranking at tournament time." },
  { field: "owgr_rank_4w_ago / _12w_ago / _52w_ago", type: "float", meaning: "World rank 4 / 12 / 52 weeks earlier." },
  { field: "owgr_points_current", type: "float", meaning: "Average OWGR points at tournament time." },
  { field: "owgr_rank_change_4w / _12w / _52w", type: "float", meaning: "Rank change over the window; negative means improvement." },
  { field: "owgr_data_staleness_days", type: "integer", meaning: "Days between the ranking snapshot and tournament date." },
];

export function DataDictionaryPage() {
  useDocumentTitle("Data Dictionary");

  return (
    <>
      <PageHeader
        eyebrow="Reference"
        icon="list"
        title="Data Dictionary"
        subtitle="Definitions for the calculator results, course-fit metrics, and Player Stats & Features columns."
      />

      <Section icon="scale" title="Betting Tools">
        <h3 className="subheading">Each-way calculator</h3>
        <DataTable {...columns(EACH_WAY)} />
        <Caption>Place fraction is 25% and five places are assumed.</Caption>

        <h3 className="subheading">DK Pick 6 probability</h3>
        <DataTable {...columns(PICK6)} />
        <Caption>
          Probabilities use a normal approximation with z = (line − mean) / max(std, 0.1).
        </Caption>

        <h3 className="subheading">Head-to-head matchup</h3>
        <DataTable {...columns(H2H)} />
        <Caption>
          p = 1 / (1 + exp(−2 × diff)), where diff = 0.6 × SG total difference + 0.4 × course-fit difference.
        </Caption>
      </Section>

      <Section icon="compass" title="Course Fit">
        <DataTable {...columns(COURSE_FIT)} />
        <Caption>
          Default weights: OTT 25%, APP 35%, ARG 20%, PUTT 20%. Course-specific overrides are defined in
          <code> utils/course_fit.py</code>.
        </Caption>
      </Section>

      <Section icon="trending" title="Player Stats & Features">
        <Caption>Dates are Eastern Time calendar dates without a time component.</Caption>
        <h3 className="subheading">Identity and result</h3>
        <DataTable {...columns(FEATURE_RESULT)} />
        <h3 className="subheading">Prior form</h3>
        <DataTable {...columns(FEATURE_FORM)} />
        <h3 className="subheading">OWGR</h3>
        <DataTable {...columns(FEATURE_OWGR)} />
      </Section>

      <Section icon="chart" title="Exports">
        <p className="prose">
          <strong>CSV</strong> includes every displayed column and every filtered row. <strong>PDF</strong> uses 12 key
          columns and every filtered row in an A3 landscape report. Blank CSV values mean the source field was
          unavailable for that player/tournament.
        </p>
      </Section>
    </>
  );
}
