export function cx(...values: Array<string | false | null | undefined>): string {
  return values.filter(Boolean).join(" ");
}

export function num(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function fixed(value: unknown, digits = 2, fallback = "—"): string {
  const parsed = num(value);
  return parsed === null ? fallback : parsed.toFixed(digits);
}

export function pct(value: unknown, digits = 1, fallback = "N/A"): string {
  const parsed = num(value);
  return parsed === null ? fallback : `${(parsed * 100).toFixed(digits)}%`;
}

export function winPct(value: unknown, digits = 2, fallback = "N/A"): string {
  return pct(value, digits, fallback);
}

export function american(value: unknown): string {
  const parsed = num(value);
  if (parsed === null) return "N/A";
  const rounded = Math.trunc(parsed);
  return rounded >= 0 ? `+${rounded}` : `${rounded}`;
}

export function signed(value: unknown, digits = 2, suffix = ""): string {
  const parsed = num(value);
  if (parsed === null) return "—";
  const sign = parsed > 0 ? "+" : "";
  return `${sign}${parsed.toFixed(digits)}${suffix}`;
}

export function int(value: unknown, fallback = "N/A"): string {
  const parsed = num(value);
  return parsed === null ? fallback : `${Math.round(parsed)}`;
}

export function dateLabel(value: unknown): string {
  if (typeof value !== "string" || !value) return "—";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleDateString("en-US", { month: "short", day: "2-digit", year: "numeric", timeZone: "UTC" });
}

export function timestampLabel(value: unknown): string {
  if (typeof value !== "string" || !value) return "—";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString("en-US", {
    month: "short",
    day: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
    timeZoneName: "short",
  });
}

export function valueBetTone(value: unknown): "positive" | "negative" | "neutral" {
  if (typeof value !== "string") return "neutral";
  if (value.startsWith("YES")) return "positive";
  if (value.startsWith("no")) return "negative";
  return "neutral";
}

export function toTitle(value: string): string {
  return value
    .split(" ")
    .map((part) => (part ? part[0].toUpperCase() + part.slice(1) : part))
    .join(" ");
}

export function safeText(value: unknown, fallback = "—"): string {
  if (value === null || value === undefined || value === "") return fallback;
  return String(value);
}

export function formatFieldLabel(key: string): string {
  const labels: Record<string, string> = {
    name: "Player",
    country: "Country",
    date: "Date",
    dateDisplay: "Date",
    tournament: "Tournament",
    year: "Year",
    numeric_total_score: "Total Score (to Par)",
    tournament_rank: "Tournament Rank",
    prior_count: "Previous Tournaments",
    prior_avg_score: "Prior Avg Score",
    prior_std_score: "Prior Score StdDev",
    prior_avg_score_5: "Avg Score (Last 5)",
    prior_avg_score_10: "Avg Score (Last 10)",
    prior_std_score_5: "StdDev (Last 5)",
    prior_std_score_10: "StdDev (Last 10)",
    prior_top10_rate_5: "Top-10 % (Last 5)",
    prior_top10_rate_10: "Top-10 % (Last 10)",
    last_event_score: "Last Event Score",
    last_event_rank: "Last Event Rank",
    days_since_last_event: "Days Since Last Event",
    tournaments_last_365d: "Tournaments (Last 365d)",
    season_to_date_avg_score: "Season-to-date Avg Score",
    course_history_avg_score: "Course Avg (Prior)",
    career_best_rank: "Career Best Rank",
    played_last_30d: "Played (Last 30d)",
    owgr_rank_current: "World Rank",
    owgr_rank_4w_ago: "World Rank (4w ago)",
    owgr_rank_12w_ago: "World Rank (12w ago)",
    owgr_rank_52w_ago: "World Rank (52w ago)",
    owgr_points_current: "OWGR Points",
    owgr_rank_change_4w: "Rank Δ (4w)",
    owgr_rank_change_12w: "Rank Δ (12w)",
    owgr_rank_change_52w: "Rank Δ (52w)",
    owgr_data_staleness_days: "OWGR Data Age (days)",
  };
  return labels[key] ?? key.replaceAll("_", " ");
}
