export type Scalar = string | number | boolean | null;

export interface Meta {
  generated_at: string;
  modelAvailable: boolean;
  oddsAvailable: boolean;
  featureFile: string | null;
  data: { rows?: number; years?: number[]; players?: number };
  predictions: { historical: number; upcoming: number };
}

export interface HistoricalOption {
  key: string;
  display: string;
  tournament: string;
  year: number;
  fieldSize: number;
}

export interface UpcomingOption {
  key: string;
  display: string;
  name: string;
  id: string | null;
  date: string | null;
  dateLabel: string;
  hasOdds: boolean;
  fieldSize: number;
  activeFallback: boolean;
}

export interface PredictionsIndex {
  generated_at: string;
  historical: HistoricalOption[];
  upcoming: UpcomingOption[];
  defaultHistorical: string | null;
  defaultUpcoming: string | null;
  eventOptions: string[];
}

export interface PredictionRow {
  rank: number;
  name: string;
  win_probability: number | null;
  top10_probability: number | null;
  owgr_rank_current: number | null;
  tournament_rank: number | null;
  dk_odds: number | null;
  best_odds: number | null;
  best_book: string | null;
  avg_novig_prob: number | null;
  edge_pp: number | null;
  value_bet: string | null;
  withdrawn: boolean;
  sg_ott: number | null;
  sg_app: number | null;
  sg_arg: number | null;
  sg_putt: number | null;
  sg_total: number | null;
}

export interface PredictionDoc {
  type: "historical" | "upcoming";
  display: string;
  tournament: string;
  year: number | null;
  tournament_id: string | null;
  tournament_date: string | null;
  cached: boolean;
  generated_at: string;
  field_size: number;
  field_probability: number;
  has_odds: boolean;
  has_dk: boolean;
  rows: PredictionRow[];
  active_fallback?: boolean;
}

export interface OverallMetrics {
  "AUC-ROC": number;
  "Log Loss": number;
  "Average Precision": number;
  "Brier Score": number;
  "Total Samples": number;
  "Positive Samples": number;
  "Negative Samples": number;
  "Class Imbalance Ratio": number;
}

export interface ModelQuality {
  available: boolean;
  generated_at: string;
  error?: string;
  overall: {
    rows: Array<Record<string, Scalar>>;
    validation: OverallMetrics;
    test: OverallMetrics;
  } | null;
  top_n: Array<{ "Top N": number; Tournaments: number; "Correct Predictions": number; "Top-N Accuracy": number }>;
  calibration: { rows: Array<Record<string, Scalar>>; ece: number } | null;
  feature_importance: Array<Record<string, Scalar>>;
  feature_importance_short: Array<{ feature: string; importance: number }>;
  backtesting: { rows: Array<{ year: number; topN: string; accuracy: number }>; years: number[] };
}

export interface TableDoc {
  columns: string[];
  rows: Scalar[][];
}

export interface FeatureIndex {
  generated_at: string;
  summary: {
    rows: number;
    years: number[];
    players: number;
    hasOwgr: boolean;
    owgrCoverage: number;
  } | null;
  years: number[];
  tournamentsByYear: Record<string, string[]>;
  players: string[];
  leaderboard: Array<{ player: string; priorAvgScore: number; previousTournaments: number }>;
}

export interface FeatureShard {
  year: number;
  table: TableDoc;
}

export interface CourseSummary {
  key: string;
  name: string;
  rows: number;
  hasSG: boolean;
  hasDriving: boolean;
}

export interface PlayerCourseIndex {
  generated_at: string;
  tournaments: CourseSummary[];
  majorsByPlayer: Record<string, Array<{ year: number | null; tournament: string | null; tournament_rank: number | null }>>;
}

export interface PlayerCourseShard {
  tournament: string;
  table: TableDoc;
}

export interface LiveEvent {
  id: string;
  name: string;
}

export interface LiveData {
  generated_at: string;
  events: Array<{ id: string; name: string; status: string; active: boolean }>;
  active: LiveEvent[];
  leaderboards: Record<string, Array<Record<string, Scalar>>>;
  trajectories: Record<string, Array<Record<string, Scalar>>>;
  error: string | null;
}

export interface PerformanceData {
  generated_at: string;
  summary: { bets: number; roi: number | null; clv: number | null; max_drawdown: number | null };
  history: Array<Record<string, Scalar>>;
  owgr: { dates: string[]; players: Array<{ name: string; ranks: Array<number | null> }> } | null;
  owgrError?: string;
  futures: Array<Record<string, Scalar>>;
}

export interface ValueBetRow {
  event_label: string;
  name: string;
  model_prob: number | null;
  avg_novig_prob: number | null;
  edge_pp: number | null;
  dk_odds: number | null;
  best_odds: number | null;
  best_book: string | null;
  half_kelly_pct: number | null;
}

export interface ValueBetsData {
  generated_at: string;
  oddsAvailable: boolean;
  oddsUpdatedAt: string | null;
  options: Record<string, string>;
  events: Record<string, { rows: ValueBetRow[]; error?: string }>;
  error?: string;
}

export interface IntelligenceData {
  generated_at: string;
  tournaments: string[];
  overviews: Record<
    string,
    {
      course: string | null;
      purse: string | null;
      fieldSize: number;
      recentWinners: Array<{ year: number | null; name: string | null; tournament_rank: number | null }>;
    }
  >;
  weather: Record<string, Array<{ date: string; wave: string; wind_mph: number; scoring_adjustment: number }>>;
  courseWeights: Record<string, Record<string, number>>;
}
