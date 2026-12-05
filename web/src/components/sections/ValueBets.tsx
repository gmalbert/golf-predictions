import { useEffect, useMemo, useState } from "react";
import type { ValueBetRow, ValueBetsData } from "../../lib/types";
import { american, dateLabel, fixed, pct } from "../../lib/format";
import { Caption, DataTable, Expander, InfoBox, Metric, Metrics, Section, Select, type TableColumn } from "../ui";

const EVENT_LABELS: Record<string, string> = {
  masters: "Masters",
  pga_champ: "PGA Championship",
  us_open: "US Open",
  open: "The Open",
};

export function ValueBetsSection({ data, loading, error }: { data: ValueBetsData | null; loading: boolean; error: string | null }) {
  const [selected, setSelected] = useState("All Majors");
  useEffect(() => {
    if (data?.options && !data.options[selected]) {
      setSelected(Object.keys(data.options).at(-1) ?? "All Majors");
    }
  }, [data, selected]);

  const eventKey = data?.options?.[selected] ?? "all";
  const rows = data?.events?.[eventKey]?.rows ?? [];
  const hasOdds = useMemo(() => rows.filter((row) => row.avg_novig_prob !== null), [rows]);
  const positive = useMemo(() => hasOdds.filter((row) => (row.edge_pp ?? 0) > 0), [hasOdds]);
  const negative = useMemo(() => hasOdds.filter((row) => (row.edge_pp ?? 0) < 0), [hasOdds]);
  const bestEdge = positive.reduce((best, row) => (row.edge_pp !== null && row.edge_pp > best ? row.edge_pp : best), -Infinity);

  const columns: Array<TableColumn<ValueBetRow>> = [
    { key: "event", header: "Event", render: (row) => EVENT_LABELS[row.event_label] ?? row.event_label, sortValue: (row) => row.event_label },
    { key: "name", header: "Player", render: (row) => row.name, sortValue: (row) => row.name },
    { key: "model", header: "Model %", align: "right", render: (row) => pct(row.model_prob, 2), sortValue: (row) => row.model_prob },
    { key: "market", header: "Mkt NoVig %", align: "right", render: (row) => pct(row.avg_novig_prob, 2), sortValue: (row) => row.avg_novig_prob },
    { key: "edge", header: "Edge (pp)", align: "right", render: (row) => fixed(row.edge_pp, 2), sortValue: (row) => row.edge_pp },
    { key: "dk", header: "DK Odds", align: "right", render: (row) => american(row.dk_odds), sortValue: (row) => row.dk_odds },
    { key: "best", header: "Best Odds", align: "right", render: (row) => american(row.best_odds), sortValue: (row) => row.best_odds },
    { key: "book", header: "Best Book", render: (row) => row.best_book ?? "N/A", sortValue: (row) => row.best_book },
    { key: "kelly", header: "Half-Kelly %", align: "right", render: (row) => (row.half_kelly_pct === null ? "—" : `${fixed(row.half_kelly_pct, 2)}%`), sortValue: (row) => row.half_kelly_pct },
  ];

  return (
    <Section icon="dollar" title="Value Bets – Model vs Market Odds">
      {loading ? <Caption>Building value-bet comparison…</Caption> : null}
      {error ? <InfoBox tone="error">{error}</InfoBox> : null}
      {!loading && !error && data && !data.oddsAvailable ? (
        <InfoBox tone="info">
          No odds data yet. The odds scraper runs in the weekly and nightly GitHub Actions pipelines.
        </InfoBox>
      ) : null}

      {data?.oddsAvailable ? (
        <>
          <div className="inline-control">
            <label htmlFor="major-select">Select Major</label>
            <Select
              id="major-select"
              value={selected}
              onChange={setSelected}
              options={Object.keys(data.options).map((label) => ({ value: label, label }))}
            />
          </div>

          {data.events[eventKey]?.error ? (
            <InfoBox tone="warning">Could not build odds comparison: {data.events[eventKey].error}</InfoBox>
          ) : null}

          <Metrics>
            <Metric label="Value Bets Found" value={positive.length} tone={positive.length ? "positive" : "default"} />
            <Metric label="Players w/ Market Lines" value={hasOdds.length} />
            <Metric label="Best Edge" value={positive.length && Number.isFinite(bestEdge) ? `${bestEdge.toFixed(1)}pp` : "—"} />
          </Metrics>

          {positive.length ? (
            <>
              <DataTable rows={positive} columns={columns} initialSort={{ key: "edge", direction: "desc" }} maxHeight={500} />
              <Caption>
                <strong>Edge (pp)</strong> = model win% minus market no-vig implied probability. <strong>Half-Kelly %</strong>{" "}
                = suggested stake as % of bankroll (half-Kelly criterion). Positive edge = model sees more value than the
                market price implies.
              </Caption>
            </>
          ) : (
            <InfoBox tone="info">No positive edges found for the selected events.</InfoBox>
          )}

          <Expander title="Model underweights these players (market favours them)">
            {negative.length ? (
              <DataTable
                rows={negative.slice(0, 20)}
                columns={[
                  { key: "event", header: "Event", render: (row) => EVENT_LABELS[row.event_label] ?? row.event_label },
                  { key: "name", header: "Player", render: (row) => row.name },
                  { key: "model", header: "Model %", align: "right", render: (row) => pct(row.model_prob, 2) },
                  { key: "market", header: "Mkt NoVig %", align: "right", render: (row) => pct(row.avg_novig_prob, 2) },
                  { key: "edge", header: "Edge (pp)", align: "right", render: (row) => fixed(row.edge_pp, 2) },
                  { key: "dk", header: "DK Odds", align: "right", render: (row) => american(row.dk_odds) },
                ]}
              />
            ) : (
              <p>None.</p>
            )}
          </Expander>

          {data.oddsUpdatedAt ? <Caption>Odds data last updated: {dateLabel(data.oddsUpdatedAt)}</Caption> : null}
        </>
      ) : null}
    </Section>
  );
}
