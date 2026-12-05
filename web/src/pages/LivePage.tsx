import { useEffect, useMemo, useState } from "react";
import { useDocumentTitle } from "../components/Layout";
import { Caption, DataTable, InfoBox, Loading, Metric, Metrics, PageHeader, Section, Select, type TableColumn } from "../components/ui";
import { LiveTrajectoryChart } from "../components/charts";
import { useJson } from "../lib/data";
import type { LiveData } from "../lib/types";
import { fixed, safeText, timestampLabel } from "../lib/format";

function numericScore(value: unknown): number | null {
  if (typeof value === "number") return value;
  if (typeof value !== "string") return null;
  const cleaned = value.replaceAll("E", "0").replaceAll("+", "").trim();
  const parsed = Number(cleaned);
  return Number.isFinite(parsed) ? parsed : null;
}

function quantile(values: number[], q: number): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower];
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

export function LivePage() {
  const state = useJson<LiveData>("live.json");
  const [eventId, setEventId] = useState("");
  useDocumentTitle("Live Leaderboard");

  useEffect(() => {
    if (!eventId && state.data?.active.length) setEventId(state.data.active[0].id);
  }, [eventId, state.data]);

  const active = state.data?.active ?? [];
  const scores = state.data?.leaderboards?.[eventId] ?? [];
  const trajectory = state.data?.trajectories?.[eventId] ?? [];
  const cutLine = useMemo(() => {
    const values = scores.map((row) => numericScore(row.total_score)).filter((value): value is number => value !== null);
    return quantile(values, 0.52);
  }, [scores]);

  const columns: Array<TableColumn<Record<string, unknown>>> = [
    { key: "name", header: "Player", render: (row) => <span className="player-name">{safeText(row.name, "—")}</span>, sortValue: (row) => safeText(row.name) },
    {
      key: "position",
      header: "Pos",
      align: "right",
      render: (row) => safeText(row.position, "—"),
      sortValue: (row) => {
        const parsed = Number(String(row.position ?? "").replace(/[^0-9.-]/g, ""));
        return Number.isFinite(parsed) ? parsed : Number.MAX_SAFE_INTEGER;
      },
    },
    { key: "total_score", header: "Score", align: "right", render: (row) => safeText(row.total_score, "E"), sortValue: (row) => numericScore(row.total_score) },
    { key: "thru", header: "Thru", align: "right", render: (row) => safeText(row.thru, "—"), sortValue: (row) => safeText(row.thru) },
    { key: "round", header: "Round", align: "right", render: (row) => safeText(row.round, "—"), sortValue: (row) => Number(row.round) },
  ];

  return (
    <>
      <PageHeader eyebrow="Live tournament tracker" icon="live" title="Live Leaderboard" subtitle="ESPN leaderboard snapshots, indicative cut line, and model win-probability trajectories." />

      {state.loading ? <Loading label="Loading leaderboard…" /> : null}
      {state.error ? <InfoBox tone="error">{state.error}</InfoBox> : null}
      {state.data?.error ? <InfoBox tone="warning">ESPN feed unavailable: {state.data.error}</InfoBox> : null}

      {state.data ? (
        <Section icon="activity"
          title={active.length ? "Active event" : "Leaderboard"}
          description={state.data.generated_at ? `Snapshot generated ${timestampLabel(state.data.generated_at)}` : undefined}
        >
          {!active.length ? (
            <InfoBox tone="info">
              No active PGA Tour event is currently reported by ESPN.
            </InfoBox>
          ) : (
            <>
              <div className="inline-control">
                <label htmlFor="event-select">Event</label>
                <Select
                  id="event-select"
                  value={eventId}
                  onChange={setEventId}
                  options={active.map((event) => ({ value: event.id, label: `${event.name} (${event.id})` }))}
                />
              </div>
              {scores.length ? (
                <>
                  <DataTable rows={scores} columns={columns} maxHeight={600} initialSort={{ key: "position", direction: "asc" }} />
                  <Metrics>
                    <Metric label="Players listed" value={scores.length} />
                    <Metric label="Indicative cut-line score" value={cutLine === null ? "—" : fixed(cutLine, 0)} />
                    <Metric label="Leader" value={safeText(scores[0]?.name, "—")} />
                  </Metrics>
                </>
              ) : (
                <InfoBox tone="warning">
                  The event has no published leaderboard yet.
                </InfoBox>
              )}
              {trajectory.length ? (
                <div className="chart-stack">
                  <LiveTrajectoryChart rows={trajectory} />
                </div>
              ) : null}
            </>
          )}
          <Caption>
            Live data can be delayed. Withdrawals, suspensions, and incomplete rounds are shown as data-quality risks
            rather than scored as poor play.
          </Caption>
          <Caption>The static site refreshes this snapshot through the nightly GitHub Actions workflow.</Caption>
        </Section>
      ) : null}
    </>
  );
}
