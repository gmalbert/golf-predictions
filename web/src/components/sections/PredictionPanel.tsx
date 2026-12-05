import { useMemo } from "react";
import type { PredictionDoc, PredictionRow } from "../../lib/types";
import { american, cx, fixed, int, pct, valueBetTone, winPct } from "../../lib/format";
import { Caption, DataTable, InfoBox, Metric, Metrics, Section, type TableColumn } from "../ui";
import { WinProbabilityChart } from "../charts";

function visibleHistoricalRows(doc: PredictionDoc, topN: number): PredictionRow[] {
  return doc.has_odds ? doc.rows : doc.rows.slice(0, topN);
}

function visibleUpcomingRows(doc: PredictionDoc, topN: number): PredictionRow[] {
  return doc.rows.slice(0, topN);
}

export function PredictionPanel({ doc, topN }: { doc: PredictionDoc; topN: number }) {
  const rows = doc.type === "upcoming" ? visibleUpcomingRows(doc, topN) : visibleHistoricalRows(doc, topN);
  const all = doc.rows;
  const hasTop10 = all.some((row) => row.top10_probability !== null);
  const hasOwgr = all.some((row) => row.owgr_rank_current !== null);
  const isHistorical = doc.type === "historical";

  const columns = useMemo<Array<TableColumn<PredictionRow>>>(() => {
    const base: Array<TableColumn<PredictionRow>> = [
      {
        key: "rank",
        header: "Rank",
        align: "right",
        render: (_row, index) => <span className="rank-pill">{index + 1}</span>,
        sortValue: (_row) => 0,
      },
      {
        key: "name",
        header: "Player",
        render: (row) => <span className="player-name">{row.name}</span>,
        sortValue: (row) => row.name,
      },
      {
        key: "win_probability",
        header: "Win Prob",
        align: "right",
        render: (row) => winPct(row.win_probability, 2),
        sortValue: (row) => row.win_probability,
      },
    ];
    if (hasTop10) {
      base.push({
        key: "top10_probability",
        header: "Top-10 %",
        align: "right",
        render: (row) => pct(row.top10_probability, 1),
        sortValue: (row) => row.top10_probability,
      });
    }
    base.push({
      key: "owgr_rank_current",
      header: "OWGR",
      align: "right",
      render: (row) => int(row.owgr_rank_current),
      sortValue: (row) => row.owgr_rank_current,
    });
    if (isHistorical) {
      base.push({
        key: "tournament_rank",
        header: "Actual Finish",
        align: "right",
        render: (row) => int(row.tournament_rank),
        sortValue: (row) => row.tournament_rank,
      });
    }
    if (doc.has_odds) {
      if (doc.has_dk) {
        base.push({
          key: "dk_odds",
          header: "DK Odds",
          align: "right",
          render: (row) => american(row.dk_odds),
          sortValue: (row) => row.dk_odds,
        });
      }
      base.push(
        {
          key: "best_odds",
          header: "Best Odds",
          align: "right",
          render: (row) => american(row.best_odds),
          sortValue: (row) => row.best_odds,
        },
        {
          key: "best_book",
          header: "Best Book",
          render: (row) => row.best_book ?? "N/A",
          sortValue: (row) => row.best_book,
        },
        {
          key: "avg_novig_prob",
          header: "Mkt NoVig%",
          align: "right",
          render: (row) => pct(row.avg_novig_prob, 2),
          sortValue: (row) => row.avg_novig_prob,
        },
        {
          key: "value_bet",
          header: "Value Bet",
          align: "center",
          render: (row) => <span className={cx("value-pill", valueBetTone(row.value_bet))}>{row.value_bet ?? "–"}</span>,
          sortValue: (row) => row.edge_pp,
        },
      );
    }
    return base;
  }, [doc.has_dk, doc.has_odds, hasTop10, isHistorical]);

  const totalField = all.length;
  const oddsCount = all.filter((row) => row.avg_novig_prob !== null).length;
  const shownTopN = Math.min(topN, totalField);
  const topNProbability = all.slice(0, shownTopN).reduce((sum, row) => sum + (row.win_probability ?? 0), 0);
  const books = doc.has_dk ? "DraftKings" : "BetMGM/BetRivers";
  const maxHeight = Math.min(rows.length * 35 + 40, 2200);

  return (
    <Section icon="target" title={`Predictions – ${doc.display}`}>
      {doc.type === "upcoming" ? (
        <Caption>Predictions loaded from pre-generated cache</Caption>
      ) : (
        <Caption>Historical predictions loaded from cache</Caption>
      )}

      {!doc.has_odds && doc.type === "upcoming" ? (
        <InfoBox tone="info">
          Market odds are not loaded for this event yet. Odds are refreshed by the nightly GitHub Actions
          workflow; no button is needed on this static site.
        </InfoBox>
      ) : null}

      {rows.length ? (
        <>
          <DataTable
            rows={rows}
            columns={columns}
            maxHeight={maxHeight}
            initialSort={{ key: "rank", direction: "asc" }}
            rowKey={(row) => `${row.rank}-${row.name}`}
          />
          <WinProbabilityChart rows={all} topN={shownTopN} scale={doc.type === "upcoming" ? "greens" : "blues"} />

          {doc.has_odds ? (
            <>
              {isHistorical ? (
                <Caption>
                  Showing all {rows.length} players with odds | Odds: {books} via RotoWire
                </Caption>
              ) : (
                <Caption>
                  Top {shownTopN} of {totalField} players ({(topNProbability * 100).toFixed(1)}% of win prob) | Odds: {books} via
                  RotoWire
                </Caption>
              )}
              <Caption>
                Market coverage: {oddsCount} of {totalField} players have RotoWire lines.
              </Caption>
              <Caption>
                <strong>Value Bet</strong> — <code>YES +Xpp</code> means the model&apos;s win probability exceeds the market
                no-vig implied probability by X percentage points (positive edge). <code>no (-Xpp)</code> means the market
                is priced stronger than the model. Use this as a quick value indicator.
              </Caption>
            </>
          ) : (
            <Caption>
              Top {shownTopN} of {totalField} players ({(topNProbability * 100).toFixed(1)}% of win prob)
            </Caption>
          )}

          {isHistorical ? (
            <>
              <Caption>
                Based on {doc.tournament} {doc.year} field
              </Caption>
              {!hasOwgr ? (
                <Caption>OWGR features not present — rebuild the feature set to add world-ranking data.</Caption>
              ) : null}
            </>
          ) : null}
        </>
      ) : (
        <InfoBox tone="warning">
          No field data available for {doc.tournament}.
        </InfoBox>
      )}

      <Metrics>
        <Metric label="Field size" value={totalField} />
        <Metric label="Top-N win probability" value={pct(topNProbability, 1)} />
        <Metric label="Model favourite" value={all[0]?.name ?? "—"} />
        <Metric
          label="Best model edge"
          value={fixed(
            all.reduce<number | null>((best, row) => {
              if (row.edge_pp === null) return best;
              return best === null || row.edge_pp > best ? row.edge_pp : best;
            }, null),
            2,
            "—",
          )}
          hint={doc.has_odds ? "percentage points vs market" : "market odds unavailable"}
        />
      </Metrics>
    </Section>
  );
}
