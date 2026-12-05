import { useMemo, useState } from "react";
import { useDocumentTitle } from "../components/Layout";
import { Caption, DataTable, InfoBox, Loading, Metric, Metrics, PageHeader, Section, Select } from "../components/ui";
import { CumulativePnlChart, FuturesCharts, OwgrChart } from "../components/charts";
import { useJson } from "../lib/data";
import type { PerformanceData } from "../lib/types";
import { dateLabel, fixed, int, pct, safeText } from "../lib/format";

export function PerformancePage() {
  const state = useJson<PerformanceData>("performance.json");
  const [owgrPlayer, setOwgrPlayer] = useState("All players");
  useDocumentTitle("Performance & Futures");

  const data = state.data;
  const history = data?.history ?? [];
  const owgrPlayers = data?.owgr?.players ?? [];
  const selectedOwgr =
    owgrPlayer !== "All players" && owgrPlayers.some((player) => player.name === owgrPlayer) ? owgrPlayer : "All players";
  const visibleOwgr = useMemo(
    () => (selectedOwgr === "All players" ? owgrPlayers : owgrPlayers.filter((player) => player.name === selectedOwgr)),
    [owgrPlayers, selectedOwgr],
  );

  return (
    <>
      <PageHeader
        eyebrow="Betting ledger, rankings & futures"
        icon="performance"
        title="Performance, OWGR & Futures"
        subtitle="Settled-pick reporting, world-ranking movement, and timestamped futures prices."
      />

      {state.loading ? <Loading label="Loading performance data…" /> : null}
      {state.error ? <InfoBox tone="error">{state.error}</InfoBox> : null}

      {data ? (
        <>
          <Section icon="wallet" title="Performance ledger">
            <Metrics>
              <Metric label="Picks" value={data.summary.bets} />
              <Metric label="ROI" value={data.summary.roi === null ? "—" : pct(data.summary.roi, 1)} tone={(data.summary.roi ?? 0) > 0 ? "positive" : "default"} />
              <Metric label="Mean CLV" value={data.summary.clv === null ? "—" : pct(data.summary.clv, 2)} />
              <Metric label="Max drawdown" value={data.summary.max_drawdown === null ? "—" : `${fixed(data.summary.max_drawdown, 2)}u`} />
            </Metrics>
            {history.length ? (
              <>
                <CumulativePnlChart rows={history} />
                <DataTable
                  rows={history}
                  columns={[
                    { key: "date", header: "Date", render: (row) => safeText(row.date), sortValue: (row) => safeText(row.date) },
                    { key: "player", header: "Player", render: (row) => safeText(row.player ?? row.name), sortValue: (row) => safeText(row.player ?? row.name) },
                    { key: "stake", header: "Stake", align: "right", render: (row) => fixed(row.stake, 2), sortValue: (row) => Number(row.stake) },
                    { key: "pnl", header: "P&L", align: "right", render: (row) => fixed(row.pnl, 2), sortValue: (row) => Number(row.pnl) },
                    {
                      key: "cumulative",
                      header: "Cumulative P&L",
                      align: "right",
                      render: (row) => fixed(row.cumulative_pnl, 2),
                      sortValue: (row) => Number(row.cumulative_pnl),
                    },
                  ]}
                  maxHeight={320}
                  dense
                />
              </>
            ) : (
              <InfoBox tone="info">
                No settled or paper-pick ledger yet.
              </InfoBox>
            )}
          </Section>

          <Section icon="trending" title="World ranking tracker">
            {data.owgr ? (
              <>
                <Caption>
                  Players are ordered by their latest OWGR rank (best first); “All players” shows the full top-50 field.
                  The tracker covers {data.owgr.dates.length} weekly snapshots through {dateLabel(data.owgr.dates.at(-1))}.
                </Caption>
                <div className="inline-control">
                  <label htmlFor="owgr-player-filter">Player</label>
                  <Select
                    id="owgr-player-filter"
                    value={selectedOwgr}
                    onChange={setOwgrPlayer}
                    options={[
                      { value: "All players", label: `All players (${owgrPlayers.length})` },
                      ...owgrPlayers.map((player) => ({ value: player.name, label: player.name })),
                    ]}
                  />
                </div>
                <OwgrChart
                  dates={data.owgr.dates}
                  players={visibleOwgr}
                  label={selectedOwgr === "All players" ? "Top-50 OWGR movement" : `${selectedOwgr} – OWGR rank movement`}
                />
                <Caption>
                  {selectedOwgr === "All players"
                    ? `Top-50 OWGR movement across ${data.owgr.dates.length} weekly snapshots · ${owgrPlayers.length} players.`
                    : `${selectedOwgr} rank movement across ${data.owgr.dates.length} weekly snapshots.`}
                </Caption>
              </>
            ) : (
              <Caption>OWGR schema lacks a dated rank series.</Caption>
            )}
          </Section>

          <Section icon="chart" title="Futures tracker">
            {data.futures.length ? (
              <>
                <FuturesCharts rows={data.futures} />
                <DataTable
                  rows={data.futures.slice(-200)}
                  columns={[
                    { key: "captured_at", header: "Captured", render: (row) => safeText(row.captured_at), sortValue: (row) => safeText(row.captured_at) },
                    { key: "tournament", header: "Tournament", render: (row) => safeText(row.tournament), sortValue: (row) => safeText(row.tournament) },
                    { key: "player", header: "Player", render: (row) => safeText(row.player), sortValue: (row) => safeText(row.player) },
                    { key: "odds", header: "Odds", align: "right", render: (row) => int(row.odds), sortValue: (row) => Number(row.odds) },
                  ]}
                  maxHeight={400}
                  dense
                />
              </>
            ) : (
              <InfoBox tone="info">
                No futures price snapshots recorded yet.
              </InfoBox>
            )}
          </Section>
        </>
      ) : null}
    </>
  );
}
