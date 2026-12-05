import { useMemo } from "react";
import type { ModelQuality } from "../../lib/types";
import { dateLabel, fixed, int, num, pct } from "../../lib/format";
import { BacktestChart } from "../charts";
import { Caption, DataTable, Expander, InfoBox, Metric, Metrics, Section, Tabs, type TableColumn } from "../ui";

function numericColumn<T extends Record<string, unknown>>(key: string, header: string, digits = 4): TableColumn<T> {
  return {
    key,
    header,
    align: "right",
    render: (row) => fixed(row[key], digits),
    sortValue: (row) => num(row[key]),
  };
}

function textColumn<T extends Record<string, unknown>>(key: string, header: string): TableColumn<T> {
  return {
    key,
    header,
    render: (row) => String(row[key] ?? "—"),
    sortValue: (row) => String(row[key] ?? ""),
  };
}

export function ModelConfidenceSection({ quality, loading, error }: { quality: ModelQuality | null; loading: boolean; error: string | null }) {
  const importance = quality?.feature_importance_short ?? [];
  return (
    <Section icon="gauge" title="Model Confidence">
      {loading ? <Caption>Computing model confidence…</Caption> : null}
      {error ? <InfoBox tone="warning">{error}</InfoBox> : null}
      {!loading && !error && !importance.length ? (
        <InfoBox tone="info">
          Confidence metrics will appear here once a model is trained.
        </InfoBox>
      ) : null}
      {importance.length ? (
        <>
          <DataTable
            rows={importance}
            columns={[
              {
                key: "feature",
                header: "Feature",
                render: (row) => row.feature,
                sortValue: (row) => row.feature,
              },
              {
                key: "importance",
                header: "Importance",
                align: "right",
                render: (row) => fixed(row.importance, 4),
                sortValue: (row) => row.importance,
              },
            ]}
            maxHeight={20 * 35 + 40}
            initialSort={{ key: "importance", direction: "desc" }}
          />
          <Caption>Top 20 Most Important Features</Caption>
        </>
      ) : null}
    </Section>
  );
}

export function ModelQualitySection({ quality, loading, error }: { quality: ModelQuality | null; loading: boolean; error: string | null }) {
  const overallRows = quality?.overall?.rows ?? [];
  const overallKeys = ["AUC-ROC", "Log Loss", "Average Precision", "Brier Score"];

  const overallColumns = useMemo<Array<TableColumn<Record<string, unknown>>>>(
    () => [textColumn("split", "Split"), ...overallKeys.map((key) => numericColumn(key, key, 4))],
    [overallKeys],
  );

  const topNColumns: Array<TableColumn<(typeof quality extends null ? never : NonNullable<ModelQuality["top_n"]>[number])>> = [
    { key: "topN", header: "Top N", align: "right", render: (row) => row["Top N"], sortValue: (row) => row["Top N"] },
    { key: "tournaments", header: "Tournaments", align: "right", render: (row) => int(row.Tournaments), sortValue: (row) => row.Tournaments },
    {
      key: "correct",
      header: "Correct Predictions",
      align: "right",
      render: (row) => int(row["Correct Predictions"]),
      sortValue: (row) => row["Correct Predictions"],
    },
    {
      key: "accuracy",
      header: "Top-N Accuracy",
      align: "right",
      render: (row) => pct(row["Top-N Accuracy"], 1),
      sortValue: (row) => row["Top-N Accuracy"],
    },
  ];

  const calibrationRows = quality?.calibration?.rows ?? [];
  const calibrationColumns = useMemo<Array<TableColumn<Record<string, unknown>>>>(
    () => [
      { key: "bin", header: "Bin", align: "right", render: (row) => int(row.Bin), sortValue: (row) => num(row.Bin) },
      { key: "count", header: "Count", align: "right", render: (row) => int(row.Count), sortValue: (row) => num(row.Count) },
      {
        key: "pred",
        header: "Mean Predicted Prob",
        align: "right",
        render: (row) => pct(row["Mean Predicted Prob"], 2),
        sortValue: (row) => num(row["Mean Predicted Prob"]),
      },
      {
        key: "actual",
        header: "Actual Win Rate",
        align: "right",
        render: (row) => pct(row["Actual Win Rate"], 2),
        sortValue: (row) => num(row["Actual Win Rate"]),
      },
      {
        key: "error",
        header: "Calibration Error",
        align: "right",
        render: (row) => pct(row["Calibration Error"], 2),
        sortValue: (row) => num(row["Calibration Error"]),
      },
    ],
    [],
  );

  const importance = quality?.feature_importance ?? [];
  const importanceColumns: Array<TableColumn<Record<string, unknown>>> = [
    { key: "feature", header: "Feature", render: (row) => String(row.Feature ?? "—"), sortValue: (row) => String(row.Feature ?? "") },
    {
      key: "importance",
      header: "Importance (%)",
      align: "right",
      render: (row) => fixed(row["Importance (%)"], 2),
      sortValue: (row) => num(row["Importance (%)"]),
    },
    {
      key: "cumulative",
      header: "Cumulative (%)",
      align: "right",
      render: (row) => fixed(row["Cumulative (%)"], 2),
      sortValue: (row) => num(row["Cumulative (%)"]),
    },
  ];

  const test = quality?.overall?.test;
  const top5 = quality?.top_n.find((row) => row["Top N"] === 5)?.["Top-N Accuracy"];
  const top10 = quality?.top_n.find((row) => row["Top N"] === 10)?.["Top-N Accuracy"];

  return (
    <Section icon="brain" title="Model Quality Statistics">
      {loading ? <Caption>Computing model quality metrics…</Caption> : null}
      {error ? <InfoBox tone="warning">{error}</InfoBox> : null}
      {!loading && !error && quality && !quality.available ? (
        <InfoBox tone="warning">
          Could not compute model quality statistics{quality.error ? `: ${quality.error}` : "."} Run the evaluation script
          to inspect the full report.
        </InfoBox>
      ) : null}

      {quality?.available ? (
        <Expander title="View Detailed Model Performance Metrics" defaultOpen={false}>
          <Tabs
            tabs={[
              {
                label: "Overall Metrics",
                content: (
                  <div className="stack">
                    <h3>Overall Performance Metrics</h3>
                    <DataTable
                      rows={overallRows}
                      columns={overallColumns}
                      initialSort={{ key: "split", direction: "desc" }}
                      rowKey={(row) => String(row.split)}
                    />
                    <div className="prose">
                      <p>
                        <strong>Metric Definitions:</strong>
                      </p>
                      <ul>
                        <li>
                          <strong>AUC-ROC</strong>: Area under ROC curve (0.5–1.0, higher is better). Measures
                          discrimination ability.
                        </li>
                        <li>
                          <strong>Log Loss</strong>: Logarithmic loss (lower is better). Measures prediction accuracy.
                        </li>
                        <li>
                          <strong>Average Precision</strong>: Summary of precision-recall curve (higher is better).
                        </li>
                        <li>
                          <strong>Brier Score</strong>: Mean squared error of predictions (lower is better). Measures
                          calibration.
                        </li>
                      </ul>
                    </div>
                    {test ? (
                      <Metrics>
                        <Metric label="Test AUC-ROC" value={fixed(test["AUC-ROC"], 4)} />
                        <Metric label="Total Test Samples" value={int(test["Total Samples"])} />
                        <Metric label="Test Winners" value={int(test["Positive Samples"])} />
                      </Metrics>
                    ) : null}
                  </div>
                ),
              },
              {
                label: "Top-N Accuracy",
                content: (
                  <div className="stack">
                    <h3>Top-N Accuracy</h3>
                    <p className="prose">Does the actual winner appear in the model&apos;s top N predictions per tournament?</p>
                    <DataTable rows={quality.top_n} columns={topNColumns} initialSort={{ key: "topN", direction: "asc" }} />
                    <Metrics>
                      <Metric label="Top-5 Accuracy" value={pct(top5, 1)} hint="Winner appears in top 5 predictions" />
                      <Metric label="Top-10 Accuracy" value={pct(top10, 1)} hint="Winner appears in top 10 predictions" />
                    </Metrics>
                  </div>
                ),
              },
              {
                label: "Calibration",
                content: (
                  <div className="stack">
                    <h3>Calibration Analysis</h3>
                    <p className="prose">How well do predicted probabilities match actual win rates?</p>
                    <DataTable rows={calibrationRows} columns={calibrationColumns} initialSort={{ key: "bin", direction: "asc" }} />
                    <Metric
                      label="Expected Calibration Error (ECE)"
                      value={fixed(quality.calibration?.ece, 4)}
                      hint="Lower is better; <0.1 indicates good calibration"
                    />
                    <p className="prose">
                      <strong>Interpretation:</strong> A well-calibrated model should have predicted probabilities that
                      closely match actual win rates. For example, if the model predicts a 20% win probability for a group
                      of players, approximately 20% of them should actually win.
                    </p>
                  </div>
                ),
              },
              {
                label: "Feature Importance",
                content: (
                  <div className="stack">
                    <h3>Feature Importance</h3>
                    <p className="prose">Top features driving model predictions (by gain)</p>
                    <DataTable
                      rows={importance}
                      columns={importanceColumns}
                      initialSort={{ key: "importance", direction: "desc" }}
                      maxHeight={20 * 35 + 40}
                    />
                    <Caption>Higher percentage = more important for predictions</Caption>
                  </div>
                ),
              },
            ]}
          />
        </Expander>
      ) : null}
    </Section>
  );
}

export function BacktestingSection({ quality, loading }: { quality: ModelQuality | null; loading: boolean }) {
  const rows = quality?.backtesting.rows ?? [];
  const years = Array.from(new Set(rows.map((row) => row.year))).sort((a, b) => a - b);
  const topNs = ["Top 1", "Top 3", "Top 5", "Top 10", "Top 20"];
  const pivot = years.map((year) => {
    const record: Record<string, number | string> = { Year: year };
    topNs.forEach((topN) => {
      const match = rows.find((row) => row.year === year && row.topN === topN);
      if (match) record[topN] = match.accuracy;
    });
    return record;
  });

  const columns: Array<TableColumn<Record<string, number | string>>> = [
    { key: "Year", header: "Year", align: "right", render: (row) => String(row.Year), sortValue: (row) => Number(row.Year) },
    ...topNs.map((topN) => ({
      key: topN,
      header: topN,
      align: "right" as const,
      render: (row: Record<string, number | string>) => (row[topN] === undefined ? "—" : pct(row[topN], 0)),
      sortValue: (row: Record<string, number | string>) => num(row[topN]),
    })),
  ];

  return (
    <Section icon="history" title="Backtesting Dashboard" description="Historical accuracy: how often the actual winner appears in the model's top-N, by year.">
      <Expander title="View backtesting results" defaultOpen={false}>
        {loading ? <Caption>Running backtesting…</Caption> : null}
        {!loading && !rows.length ? <InfoBox tone="info">No historical data to backtest on.</InfoBox> : null}
        {rows.length ? (
          <>
            <BacktestChart rows={rows} />
            <DataTable rows={pivot} columns={columns} initialSort={{ key: "Year", direction: "asc" }} />
          </>
        ) : null}
      </Expander>
    </Section>
  );
}

export function formatGenerated(value: string | undefined): string {
  return value ? dateLabel(value) : "unknown";
}
