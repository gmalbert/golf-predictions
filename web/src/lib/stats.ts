export type NumericRow = Record<string, unknown>;

export const DEFAULT_COURSE_WEIGHTS: Record<string, number> = {
  sg_ott: 0.25,
  sg_app: 0.35,
  sg_arg: 0.2,
  sg_putt: 0.2,
};

export const COURSE_WEIGHTS: Record<string, Record<string, number>> = {
  "Augusta National": { sg_ott: 0.3, sg_app: 0.4, sg_arg: 0.15, sg_putt: 0.15 },
  "Pebble Beach": { sg_ott: 0.2, sg_app: 0.35, sg_arg: 0.2, sg_putt: 0.25 },
  Muirfield: { sg_ott: 0.25, sg_app: 0.4, sg_arg: 0.2, sg_putt: 0.15 },
  Carnoustie: { sg_ott: 0.3, sg_app: 0.35, sg_arg: 0.2, sg_putt: 0.15 },
  "Torrey Pines (South)": { sg_ott: 0.25, sg_app: 0.35, sg_arg: 0.2, sg_putt: 0.2 },
};

export function courseWeights(course: string, overrides?: Record<string, Record<string, number>>): Record<string, number> {
  return overrides?.[course] ?? COURSE_WEIGHTS[course] ?? DEFAULT_COURSE_WEIGHTS;
}

export function computeCourseFitScore(row: NumericRow, course: string, overrides?: Record<string, Record<string, number>>): number {
  return Object.entries(courseWeights(course, overrides)).reduce((total, [key, weight]) => {
    const value = Number(row[key] ?? 0);
    return total + (Number.isFinite(value) ? value : 0) * weight;
  }, 0);
}

export function rankFieldByCourseFit<T extends NumericRow>(rows: T[], course: string, overrides?: Record<string, Record<string, number>>): Array<T & { course_fit: number }> {
  return rows
    .map((row) => ({ ...row, course_fit: Math.round(computeCourseFitScore(row, course, overrides) * 1000) / 1000 }))
    .sort((a, b) => b.course_fit - a.course_fit);
}

export interface EachWayResult {
  places: number;
  win_ev: number;
  place_ev: number;
  each_way_ev: number;
  recommendation: "BET" | "PASS";
}

export function eachWayExpectedValue(winProb: number, top5Prob: number, winOdds: number): EachWayResult {
  if (!(winProb >= 0 && winProb <= top5Prob && top5Prob <= 1)) {
    throw new Error("Expected 0 <= win_prob <= top5_prob <= 1.");
  }
  const placeOdds = winOdds * 0.25;
  const winEv = winProb * (winOdds - 1) - (1 - winProb);
  const placeEv = top5Prob * (placeOdds - 1) - (1 - top5Prob);
  const value = (winEv + placeEv) / 2;
  const round = (valueToRound: number) => Math.round(valueToRound * 10000) / 10000;
  return {
    places: 5,
    win_ev: round(winEv),
    place_ev: round(placeEv),
    each_way_ev: round(value),
    recommendation: value > 0.05 ? "BET" : "PASS",
  };
}

function erf(value: number): number {
  const sign = value < 0 ? -1 : 1;
  const x = Math.abs(value);
  const p = 0.3275911;
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const t = 1 / (1 + p * x);
  const poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
  return sign * (1 - poly * Math.exp(-x * x));
}

function erfc(value: number): number {
  return 1 - erf(value);
}

export interface Pick6Result {
  line: number;
  over_probability: number;
  under_probability: number;
  recommendation: "OVER" | "UNDER" | "PASS";
}

export function pick6Recommendation(line: number, mean: number, std: number): Pick6Result {
  const z = (line - mean) / Math.max(std, 0.1);
  const over = 0.5 * erfc(z / Math.sqrt(2));
  const recommendation = over >= 0.6 ? "OVER" : over <= 0.4 ? "UNDER" : "PASS";
  const round = (value: number) => Math.round(value * 10000) / 10000;
  return {
    line,
    over_probability: round(over),
    under_probability: round(1 - over),
    recommendation,
  };
}

export function h2hWinProbability(playerA: string, playerB: string, rows: NumericRow[], course: string, overrides?: Record<string, Record<string, number>>) {
  const find = (player: string) => rows.find((row) => String(row.name ?? row.player ?? "") === player) ?? {};
  const a = find(playerA);
  const b = find(playerB);
  const fitA = computeCourseFitScore(a, course, overrides);
  const fitB = computeCourseFitScore(b, course, overrides);
  const diff = 0.6 * (Number(a.sg_total ?? 0) - Number(b.sg_total ?? 0)) + 0.4 * (fitA - fitB);
  const probability = 1 / (1 + Math.exp(-2 * diff));
  const rounded = Math.round(probability * 10000) / 10000;
  return {
    player_a: playerA,
    player_b: playerB,
    p_a_wins: rounded,
    p_b_wins: Math.round((1 - probability) * 10000) / 10000,
    a_course_fit: Math.round(fitA * 1000) / 1000,
    b_course_fit: Math.round(fitB * 1000) / 1000,
    recommendation: probability > 0.52 ? playerA : probability < 0.48 ? playerB : "PASS",
  };
}

export const REQUIRED_FORECAST_COLUMNS = ["player", "win_probability"] as const;
export const RECOMMENDED_FORECAST_COLUMNS = ["sg_ott", "sg_app", "sg_arg", "sg_putt", "course_fit", "withdrawn"] as const;

export function coverageReport(rows: NumericRow[]) {
  if (!rows.length) {
    return {
      coverage: 0,
      missing_required: [...REQUIRED_FORECAST_COLUMNS],
      missing_recommended: [...RECOMMENDED_FORECAST_COLUMNS],
      status: "NO_BET: empty field",
    };
  }
  const keys = new Set(Object.keys(rows[0]));
  const normalized = keys.has("name") ? keys.add("player") : keys;
  const missingRequired = REQUIRED_FORECAST_COLUMNS.filter((column) => !normalized.has(column));
  const missingRecommended = RECOMMENDED_FORECAST_COLUMNS.filter((column) => !normalized.has(column));
  const available = RECOMMENDED_FORECAST_COLUMNS.length - missingRecommended.length;
  const coverage = available / RECOMMENDED_FORECAST_COLUMNS.length;
  const status = missingRequired.length
    ? "NO_BET: missing required forecast data"
    : coverage < 0.5
      ? "NO_BET: insufficient feature coverage"
      : missingRecommended.length
        ? "CAUTION: partial feature coverage"
        : "COVERAGE OK";
  return {
    coverage,
    missing_required: missingRequired,
    missing_recommended: missingRecommended,
    status,
  };
}

export function americanImpliedProbability(odds: number): number {
  return odds > 0 ? 100 / (odds + 100) : -odds / (-odds + 100);
}

export function findLongshotValue<T extends NumericRow>(rows: T[], minOdds = 6000): Array<T & { market_implied: number; model_implied: number; edge: number; ev: number }> {
  return rows
    .map((row) => {
      const odds = Number(row.dk_odds);
      if (!Number.isFinite(odds) || odds < minOdds) return null;
      const probability = Number(row.win_probability ?? row.win_prob ?? 0);
      const market = americanImpliedProbability(odds);
      const edge = probability - market;
      return { ...row, market_implied: market, model_implied: probability, edge, ev: (edge * odds) / 100 };
    })
    .filter((row): row is T & { market_implied: number; model_implied: number; edge: number; ev: number } => row !== null)
    .sort((a, b) => b.ev - a.ev);
}

export function normalizeWithinField(probabilities: ArrayLike<number>): number[] {
  const values = Array.from(probabilities, (value) => (Number.isFinite(value) && value > 0 ? value : 0));
  const total = values.reduce((sum, value) => sum + value, 0);
  if (total > 0) return values.map((value) => value / total);
  return values.map(() => 1 / Math.max(values.length, 1));
}
