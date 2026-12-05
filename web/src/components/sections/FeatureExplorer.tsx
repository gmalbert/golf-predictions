import { useEffect, useMemo, useState } from "react";
import type { FeatureIndex, FeatureShard } from "../../lib/types";
import { hydrate, useJsonMany } from "../../lib/data";
import { fixed, formatFieldLabel, int, pct } from "../../lib/format";
import { CourseAverageChart, PlayerTrendChart } from "../charts";
import { Button, Caption, DataTable, Field, InfoBox, Loading, Section, Select, type TableColumn } from "../ui";
import { FileTypeCsvIcon, FileTypePdfIcon } from "../fileTypeIcons";

type FeatureRow = Record<string, unknown>;

const ORDERED_COLUMNS = [
  "name",
  "dateDisplay",
  "tournament",
  "year",
  "numeric_total_score",
  "tournament_rank",
  "prior_count",
  "prior_avg_score",
  "prior_std_score",
  "prior_avg_score_5",
  "prior_avg_score_10",
  "prior_std_score_5",
  "prior_std_score_10",
  "prior_top10_rate_5",
  "prior_top10_rate_10",
  "last_event_score",
  "last_event_rank",
  "days_since_last_event",
  "tournaments_last_365d",
  "season_to_date_avg_score",
  "course_history_avg_score",
  "career_best_rank",
  "played_last_30d",
  "owgr_rank_current",
  "owgr_rank_4w_ago",
  "owgr_rank_12w_ago",
  "owgr_rank_52w_ago",
  "owgr_points_current",
  "owgr_rank_change_4w",
  "owgr_rank_change_12w",
  "owgr_rank_change_52w",
  "owgr_data_staleness_days",
];

const TEXT_FIELDS = new Set(["name", "dateDisplay", "tournament"]);
const RATE_FIELDS = new Set(["prior_top10_rate_5", "prior_top10_rate_10"]);
const DECIMAL_FIELDS = new Set([
  "numeric_total_score",
  "prior_avg_score",
  "prior_std_score",
  "prior_avg_score_5",
  "prior_avg_score_10",
  "prior_std_score_5",
  "prior_std_score_10",
  "last_event_score",
  "season_to_date_avg_score",
  "course_history_avg_score",
  "owgr_points_current",
]);

function displayHeight(count: number, max = 2200): number {
  return Math.min(count * 35 + 40, max);
}

function formatFeatureValue(key: string, value: unknown): string {
  if (value === null || value === undefined) return "";
  if (TEXT_FIELDS.has(key)) return String(value);
  if (RATE_FIELDS.has(key)) return pct(value, 1);
  if (DECIMAL_FIELDS.has(key)) return fixed(value, 2);
  return int(value);
}

function csvCell(value: string): string {
  return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function fileSlug(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "all";
}

export function FeatureExplorerSection({
  index,
  loading,
  error,
  title = "Player Stats & Features",
}: {
  index: FeatureIndex | null;
  loading: boolean;
  error: string | null;
  title?: string;
}) {
  const years = index?.years ?? [];
  const [selectedYear, setSelectedYear] = useState<string>("");
  const [selectedTournament, setSelectedTournament] = useState<string>("All");
  const [selectedPlayer, setSelectedPlayer] = useState<string>("All");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    if (years.length && !selectedYear) setSelectedYear(String(years[years.length - 1]));
  }, [selectedYear, years]);

  const shardPaths = useMemo(() => {
    if (!selectedYear) return [];
    const wanted = selectedYear === "All" ? years : [Number(selectedYear)];
    return wanted.map((year) => `features/${year}.json`);
  }, [selectedYear, years]);

  const shards = useJsonMany<FeatureShard>(shardPaths);

  const rows = useMemo<FeatureRow[]>(() => {
    if (!shards.data) return [];
    return shards.data.flatMap((shard) => hydrate(shard.table) as FeatureRow[]);
  }, [shards.data]);

  const tournamentOptions = useMemo(() => {
    if (!index) return ["All"];
    if (selectedYear === "All") {
      return ["All", ...Array.from(new Set(Object.values(index.tournamentsByYear).flat())).sort()];
    }
    return ["All", ...(index.tournamentsByYear[selectedYear] ?? [])];
  }, [index, selectedYear]);

  useEffect(() => {
    if (selectedTournament !== "All" && !tournamentOptions.includes(selectedTournament)) {
      setSelectedTournament("All");
    }
  }, [selectedTournament, tournamentOptions]);

  const filtered = useMemo(() => {
    return rows.filter((row) => {
      if (selectedYear !== "All" && Number(row.year) !== Number(selectedYear)) return false;
      if (selectedTournament !== "All" && row.tournament !== selectedTournament) return false;
      if (selectedPlayer !== "All" && row.name !== selectedPlayer) return false;
      return true;
    });
  }, [rows, selectedPlayer, selectedTournament, selectedYear]);

  const shown = filtered.slice(0, 200);

  const columns = useMemo<Array<TableColumn<FeatureRow>>>(() => {
    if (!shown.length) return [];
    const keys = ORDERED_COLUMNS.filter((key) => key in shown[0]);
    return keys.map((key) => ({
      key,
      header: formatFieldLabel(key),
      align: TEXT_FIELDS.has(key) ? "left" : "right",
      render: (row) => formatFeatureValue(key, row[key]) || "—",
      sortValue: (row) => {
        const value = row[key];
        return typeof value === "number" ? value : String(value ?? "");
      },
    }));
  }, [shown]);

  const exportBaseName = `fairway-oracle-features-${fileSlug(selectedYear)}-${fileSlug(selectedTournament)}-${fileSlug(selectedPlayer)}-${new Date().toISOString().slice(0, 10)}`;

  const exportCsv = () => {
    if (!filtered.length) return;
    const headers = columns.map((column) => formatFieldLabel(column.key));
    const body = filtered.map((row) => columns.map((column) => formatFeatureValue(column.key, row[column.key])));
    const csv = [headers, ...body].map((cells) => cells.map(csvCell).join(",")).join("\r\n");
    downloadBlob(new Blob([`\uFEFF${csv}`], { type: "text/csv;charset=utf-8;" }), `${exportBaseName}.csv`);
  };

  const exportPdf = async () => {
    if (!filtered.length) return;
    setExporting(true);
    setExportError(null);
    try {
      const [{ jsPDF }, { default: autoTable }] = await Promise.all([import("jspdf"), import("jspdf-autotable")]);
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      const preferred = [
        "name",
        "dateDisplay",
        "tournament",
        "year",
        "numeric_total_score",
        "tournament_rank",
        "prior_avg_score",
        "prior_avg_score_5",
        "prior_top10_rate_10",
        "last_event_rank",
        "owgr_rank_current",
        "owgr_points_current",
      ];
      const keys = preferred.filter((key) => columns.some((column) => column.key === key));
      const head = [keys.map((key) => formatFieldLabel(key))];
      const body = filtered.map((row) => keys.map((key) => formatFeatureValue(key, row[key])));
      const filterSummary = `Year: ${selectedYear}   Tournament: ${selectedTournament}   Player: ${selectedPlayer}   Rows: ${filtered.length}   PDF columns: ${keys.length} of ${columns.length}`;

      const doc = new jsPDF({ orientation: "landscape", unit: "pt", format: "a3" });
      autoTable(doc, {
        head,
        body,
        startY: 62,
        styles: { fontSize: 7, cellPadding: 3, overflow: "linebreak", minCellHeight: 10 },
        headStyles: { fillColor: [27, 79, 126], textColor: 255, fontStyle: "bold", fontSize: 7 },
        alternateRowStyles: { fillColor: [247, 250, 252] },
        margin: { top: 46, left: 20, right: 20, bottom: 28 },
        didDrawPage: () => {
          doc.setFont("helvetica", "bold");
          doc.setFontSize(13);
          doc.text("Fairway Oracle - Player Stats & Features", 20, 20);
          doc.setFont("helvetica", "normal");
          doc.setFontSize(7);
          doc.text(filterSummary, 20, 32);
        },
      });

      const pages = doc.getNumberOfPages();
      for (let page = 1; page <= pages; page++) {
        doc.setPage(page);
        doc.setFontSize(6.5);
        doc.text(`Page ${page} of ${pages}`, doc.internal.pageSize.getWidth() - 20, doc.internal.pageSize.getHeight() - 10, {
          align: "right",
        });
      }
      doc.save(`${exportBaseName}.pdf`);
    } catch (error) {
      setExportError(error instanceof Error ? error.message : String(error));
    } finally {
      setExporting(false);
    }
  };

  const playerTrend = useMemo(() => {
    if (selectedPlayer === "All") return [];
    return filtered.map((row) => ({
      date: typeof row.date === "string" ? row.date : null,
      tournament_rank: typeof row.tournament_rank === "number" ? row.tournament_rank : Number(row.tournament_rank),
      tournament: typeof row.tournament === "string" ? row.tournament : "",
    }));
  }, [filtered, selectedPlayer]);

  const courseAverages = useMemo(() => {
    if (selectedPlayer === "All") return [];
    const groups = new Map<string, number[]>();
    filtered.forEach((row) => {
      const tournament = typeof row.tournament === "string" ? row.tournament : "";
      const rank = Number(row.tournament_rank);
      if (!tournament || !Number.isFinite(rank)) return;
      groups.set(tournament, [...(groups.get(tournament) ?? []), rank]);
    });
    return Array.from(groups.entries())
      .map(([tournament, values]) => ({ tournament, average: values.reduce((sum, value) => sum + value, 0) / values.length }))
      .sort((a, b) => a.average - b.average);
  }, [filtered, selectedPlayer]);

  const summary = index?.summary;
  const hasOwgr = summary?.hasOwgr ?? false;

  return (
    <Section icon="trending" title={title}>
      {loading ? <Loading label="Loading feature index…" /> : null}
      {error ? <InfoBox tone="error">{error}</InfoBox> : null}
      {!loading && !error && !index ? (
        <InfoBox tone="info">
          Features dataset not found. Build the feature parquet to enable this explorer.
        </InfoBox>
      ) : null}

      {index && summary ? (
        <>
          <div className="summary-strip">
            <span>
              <strong>Features:</strong> {summary.rows.toLocaleString()} rows
            </span>
            <span>
              <strong>Years:</strong> {summary.years.join(", ")}
            </span>
            <span>
              <strong>Players:</strong> {summary.players.toLocaleString()}
            </span>
            {hasOwgr ? <span className="badge badge-green">WITH OWGR DATA</span> : null}
          </div>
          {hasOwgr ? <Caption>OWGR Coverage: {pct(summary.owgrCoverage, 1)} of records have world ranking data</Caption> : null}

          <div className="filter-row">
            <div className="filter-col">
              <Field label="Year">
                <Select
                  ariaLabel="Year"
                  value={selectedYear}
                  onChange={(value) => {
                    setSelectedYear(value);
                    setSelectedTournament("All");
                  }}
                  options={["All", ...years.map(String)].map((value) => ({ value, label: value }))}
                />
              </Field>
              <Field label="Tournament">
                <Select
                  ariaLabel="Tournament"
                  value={selectedTournament}
                  onChange={setSelectedTournament}
                  options={tournamentOptions.map((value) => ({ value, label: value }))}
                />
              </Field>
              <Field label="Player (optional)">
                <Select
                  ariaLabel="Player (optional)"
                  value={selectedPlayer}
                  onChange={setSelectedPlayer}
                  options={["All", ...(index.players ?? [])].map((value) => ({ value, label: value }))}
                />
              </Field>
            </div>
            <div className="filter-table">
              {shards.loading ? (
                <Loading label="Loading feature rows…" />
              ) : shards.error ? (
                <InfoBox tone="error">{shards.error}</InfoBox>
              ) : (
                <>
                  {filtered.length ? (
                    <div className="table-toolbar">
                      <span className="table-toolbar-label">Filtered data · {filtered.length} rows</span>
                      <div className="export-actions">
                        <Button
                          variant="secondary"
                          onClick={exportCsv}
                          disabled={exporting}
                          title="All displayed columns and all filtered rows"
                        >
                          <FileTypeCsvIcon size={16} /> Export CSV
                        </Button>
                        <Button
                          variant="secondary"
                          onClick={() => void exportPdf()}
                          disabled={exporting}
                          title="Readable report with 12 key columns and all filtered rows"
                        >
                          <FileTypePdfIcon size={16} /> {exporting ? "Preparing PDF…" : "Export PDF"}
                        </Button>
                      </div>
                    </div>
                  ) : null}
                  {exportError ? <InfoBox tone="error">{exportError}</InfoBox> : null}
                  <DataTable
                    rows={shown}
                    columns={columns}
                    maxHeight={displayHeight(shown.length)}
                    dense
                    empty="No feature rows match these filters."
                  />
                  <Caption>
                    Showing {shown.length} of {filtered.length} filtered rows. Exports include all {filtered.length} filtered rows.
                  </Caption>
                </>
              )}
            </div>
          </div>

          {selectedPlayer !== "All" && playerTrend.length ? (
            <div className="chart-stack">
              <PlayerTrendChart rows={playerTrend} player={selectedPlayer} />
              {courseAverages.length > 1 ? <CourseAverageChart rows={courseAverages} player={selectedPlayer} /> : null}
            </div>
          ) : null}

          <h3 className="subheading">Quick leaderboards (all years)</h3>
          <DataTable
            rows={index.leaderboard}
            columns={[
              { key: "player", header: "Player", render: (row) => row.player, sortValue: (row) => row.player },
              {
                key: "priorAvgScore",
                header: "Prior Avg Score",
                align: "right",
                render: (row) => fixed(row.priorAvgScore, 2),
                sortValue: (row) => row.priorAvgScore,
              },
              {
                key: "previousTournaments",
                header: "Previous Tournaments",
                align: "right",
                render: (row) => int(row.previousTournaments),
                sortValue: (row) => row.previousTournaments,
              },
            ]}
            maxHeight={displayHeight(index.leaderboard.length, 500)}
            initialSort={{ key: "priorAvgScore", direction: "asc" }}
          />
        </>
      ) : null}
    </Section>
  );
}
