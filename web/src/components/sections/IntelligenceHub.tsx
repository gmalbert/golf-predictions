import { useEffect, useMemo, useState } from "react";
import type { IntelligenceData, PerformanceData, PredictionRow } from "../../lib/types";
import { useJson } from "../../lib/data";
import { fixed, int, pct, safeText } from "../../lib/format";
import {
  coverageReport,
  eachWayExpectedValue,
  findLongshotValue,
  h2hWinProbability,
  pick6Recommendation,
  rankFieldByCourseFit,
} from "../../lib/stats";
import {
  Badge,
  Caption,
  Checkbox,
  DataTable,
  InfoBox,
  KeyValueList,
  Metric,
  Metrics,
  NumberInput,
  Section,
  Select,
  Tabs,
  TextInput,
  type TableColumn,
} from "../ui";

function ResultBadge({ value }: { value: string }) {
  const tone = value === "BET" || value === "OVER" ? "green" : value === "UNDER" ? "orange" : "neutral";
  return <Badge tone={tone}>{value}</Badge>;
}

function EachWayResult({ result }: { result: ReturnType<typeof eachWayExpectedValue> }) {
  return (
    <div className="result-display">
      <div className="result-head">
        <span className="result-label">Recommendation</span>
        <ResultBadge value={result.recommendation} />
        <span className="result-primary">Each-way EV {fixed(result.each_way_ev, 3)}</span>
      </div>
      <KeyValueList
        items={[
          { label: "Each-way EV", value: fixed(result.each_way_ev, 3) },
          { label: "Win leg EV", value: fixed(result.win_ev, 3) },
          { label: "Place leg EV", value: fixed(result.place_ev, 3) },
          { label: "Places paid", value: int(result.places) },
        ]}
      />
    </div>
  );
}

function Pick6Result({ result }: { result: ReturnType<typeof pick6Recommendation> }) {
  return (
    <div className="result-display">
      <div className="result-head">
        <span className="result-label">Recommendation</span>
        <ResultBadge value={result.recommendation} />
        <span className="result-primary">Over {pct(result.over_probability, 1)}</span>
      </div>
      <KeyValueList
        items={[
          { label: "DK line", value: fixed(result.line, 1) },
          { label: "Over probability", value: pct(result.over_probability, 2) },
          { label: "Under probability", value: pct(result.under_probability, 2) },
          { label: "Lean", value: result.recommendation },
        ]}
      />
    </div>
  );
}

function H2HResult({ result }: { result: ReturnType<typeof h2hWinProbability> }) {
  return (
    <div className="result-display">
      <div className="result-head">
        <span className="result-label">Recommended play</span>
        <ResultBadge value={result.recommendation === "PASS" ? "PASS" : "BET"} />
        <span className="result-primary">{result.recommendation === "PASS" ? "No clear edge" : result.recommendation}</span>
      </div>
      <div className="result-split">
        <div className="result-side">
          <span className="result-label">{result.player_a}</span>
          <strong className="result-value">{pct(result.p_a_wins, 1)}</strong>
          <span className="result-note">Win probability</span>
        </div>
        <span className="result-vs">vs</span>
        <div className="result-side">
          <span className="result-label">{result.player_b}</span>
          <strong className="result-value">{pct(result.p_b_wins, 1)}</strong>
          <span className="result-note">Win probability</span>
        </div>
      </div>
      <KeyValueList
        items={[
          { label: `${result.player_a} course fit`, value: fixed(result.a_course_fit, 3) },
          { label: `${result.player_b} course fit`, value: fixed(result.b_course_fit, 3) },
        ]}
      />
    </div>
  );
}

export function IntelligenceHub({
  tournament,
  rows,
  intelligence,
}: {
  tournament: string | null;
  rows: PredictionRow[];
  intelligence: IntelligenceData | null;
}) {
  const performanceState = useJson<PerformanceData>("performance.json");
  const [course, setCourse] = useState("Augusta National");
  const [showWeather, setShowWeather] = useState(false);
  const [winProb, setWinProb] = useState(0.05);
  const [top5Prob, setTop5Prob] = useState(0.2);
  const [decimalOdds, setDecimalOdds] = useState(21);
  const [pickMean, setPickMean] = useState(4);
  const [pickStd, setPickStd] = useState(1.2);
  const [pickLine, setPickLine] = useState(3.5);
  const [playerA, setPlayerA] = useState("");
  const [playerB, setPlayerB] = useState("");

  const active = useMemo(() => rows.filter((row) => !row.withdrawn), [rows]);
  const overview = tournament && intelligence?.overviews ? intelligence.overviews[tournament] : undefined;

  const weatherKey = useMemo(() => {
    if (!intelligence) return "__fallback__";
    const candidates = Object.keys(intelligence.weather).filter((key) => key !== "__fallback__");
    const haystack = `${tournament ?? ""} ${overview?.course ?? ""}`.toLowerCase();
    return candidates.find((key) => haystack.includes(key.toLowerCase())) ?? "__fallback__";
  }, [intelligence, overview?.course, tournament]);

  const coverage = useMemo(() => coverageReport(active as unknown as Array<Record<string, unknown>>), [active]);
  const fitRows = useMemo(
    () => rankFieldByCourseFit(active as unknown as Array<Record<string, unknown>>, course, intelligence?.courseWeights),
    [active, course, intelligence?.courseWeights],
  );
  const names = active.map((row) => row.name);
  useEffect(() => {
    if (!names.length) return;
    if (!playerA || !names.includes(playerA)) setPlayerA(names[0]);
    if (!playerB || !names.includes(playerB)) setPlayerB(names[1] ?? names[0]);
  }, [names, playerA, playerB]);

  const eachWay = useMemo(() => {
    try {
      return { value: eachWayExpectedValue(winProb, Math.max(top5Prob, winProb), decimalOdds), error: null };
    } catch (error) {
      return { value: null, error: error instanceof Error ? error.message : String(error) };
    }
  }, [decimalOdds, top5Prob, winProb]);

  const pick6 = useMemo(() => pick6Recommendation(pickLine, pickMean, pickStd), [pickLine, pickMean, pickStd]);
  const longshots = useMemo(() => findLongshotValue(active as unknown as Array<Record<string, unknown>>).slice(0, 20), [active]);
  const h2h = useMemo(
    () =>
      playerA && playerB
        ? h2hWinProbability(playerA, playerB, active as unknown as Array<Record<string, unknown>>, course, intelligence?.courseWeights)
        : null,
    [active, course, intelligence?.courseWeights, playerA, playerB],
  );

  const activeColumns: Array<TableColumn<PredictionRow>> = [
    { key: "rank", header: "#", align: "right", render: (_row, index) => index + 1 },
    { key: "name", header: "Player", render: (row) => row.name, sortValue: (row) => row.name },
    { key: "win", header: "Win Prob", align: "right", render: (row) => pct(row.win_probability, 2), sortValue: (row) => row.win_probability },
    { key: "top10", header: "Top-10 %", align: "right", render: (row) => pct(row.top10_probability, 1), sortValue: (row) => row.top10_probability },
    { key: "owgr", header: "OWGR", align: "right", render: (row) => int(row.owgr_rank_current), sortValue: (row) => row.owgr_rank_current },
    { key: "odds", header: "Best Odds", align: "right", render: (row) => (row.best_odds === null ? "N/A" : String(row.best_odds)), sortValue: (row) => row.best_odds },
    { key: "value", header: "Value Bet", render: (row) => row.value_bet ?? "–", sortValue: (row) => row.edge_pp },
  ];

  const performance = performanceState.data;

  return (
    <Section icon="compass" title="Tournament Intelligence" description="Forecasts and active-field recommendations are intentionally separated from historical results.">
      <Tabs
        tabs={[
          {
            label: "This Week",
            content: (
              <div className="stack">
                {!active.length ? (
                  <InfoBox tone="info">Choose a tournament with generated predictions to populate the tournament hub.</InfoBox>
                ) : (
                  <>
                    <Metrics>
                      <Metric label="Active field" value={active.length} />
                      <Metric label="Top pick" value={active[0]?.name ?? "—"} />
                      <Metric label="Field probability" value={pct(active.reduce((sum, row) => sum + (row.win_probability ?? 0), 0), 1)} />
                    </Metrics>
                    <DataTable rows={active.slice(0, 50)} columns={activeColumns} maxHeight={360} dense />
                    <Caption>
                      Data coverage: {pct(coverage.coverage, 0)} — {coverage.status}
                    </Caption>

                    {overview ? (
                      <div className="two-col">
                        <div className="info-panel">
                          <div className="info-panel-label">Course</div>
                          <div>{overview.course ?? "not cataloged"}</div>
                          <div className="info-panel-label">Purse</div>
                          <div>{overview.purse ?? "not cataloged"}</div>
                        </div>
                        <div className="info-panel">
                          <div className="info-panel-label">Recent winners</div>
                          {overview.recentWinners.length ? (
                            <DataTable
                              rows={overview.recentWinners}
                              columns={[
                                { key: "year", header: "Year", align: "right", render: (row) => int(row.year) },
                                { key: "name", header: "Winner", render: (row) => row.name ?? "—" },
                                { key: "rank", header: "Finish", align: "right", render: (row) => int(row.tournament_rank) },
                              ]}
                              dense
                              maxHeight={180}
                            />
                          ) : (
                            <span className="muted">No winners recorded.</span>
                          )}
                        </div>
                      </div>
                    ) : null}

                    <Checkbox label="Load weather-wave scenarios" checked={showWeather} onChange={setShowWeather} />
                    {showWeather && intelligence?.weather[weatherKey] ? (
                      <DataTable
                        rows={intelligence.weather[weatherKey]}
                        columns={[
                          { key: "date", header: "Date", render: (row) => row.date },
                          { key: "wave", header: "Wave", render: (row) => row.wave },
                          { key: "wind", header: "Wind (mph)", align: "right", render: (row) => fixed(row.wind_mph, 1) },
                          { key: "adj", header: "Scoring adj.", align: "right", render: (row) => fixed(row.scoring_adjustment, 3) },
                        ]}
                        dense
                      />
                    ) : null}
                    <Caption>
                      Weather data uses forecast scenarios rather than one daily average; unavailable forecasts are marked as
                      fallbacks.
                    </Caption>
                  </>
                )}
              </div>
            ),
          },
          {
            label: "Player & Course",
            content: (
              <div className="stack">
                <TextInput label="Course name for fit analysis" value={course} onChange={setCourse} />
                {active.length ? (
                  <DataTable
                    rows={fitRows.slice(0, 30)}
                    columns={[
                      { key: "player", header: "Player", render: (row) => safeText(row.name), sortValue: (row) => safeText(row.name) },
                      { key: "fit", header: "Course Fit", align: "right", render: (row) => fixed(row.course_fit, 3), sortValue: (row) => row.course_fit },
                      { key: "ott", header: "SG: OTT", align: "right", render: (row) => fixed(row.sg_ott, 3), sortValue: (row) => Number(row.sg_ott) },
                      { key: "app", header: "SG: APP", align: "right", render: (row) => fixed(row.sg_app, 3), sortValue: (row) => Number(row.sg_app) },
                      { key: "arg", header: "SG: ARG", align: "right", render: (row) => fixed(row.sg_arg, 3), sortValue: (row) => Number(row.sg_arg) },
                      { key: "putt", header: "SG: PUTT", align: "right", render: (row) => fixed(row.sg_putt, 3), sortValue: (row) => Number(row.sg_putt) },
                    ]}
                    maxHeight={900}
                    dense
                  />
                ) : (
                  <InfoBox tone="info">
                    SG component data is not available for this field yet. Run the DataGolf ingestion to enable the fit
                    decomposition.
                  </InfoBox>
                )}
                <Caption>
                  Player cards, career history, OWGR, and major data flow from the selected feature dataset when present.
                </Caption>
              </div>
            ),
          },
          {
            label: "Betting Tools",
            content: (
              <div className="stack">
                <div className="two-col">
                  <div className="info-panel">
                    <h3>Each-way calculator</h3>
                    <NumberInput label="Win probability" value={winProb} min={0} max={1} step={0.005} onChange={(value) => setWinProb(value)} />
                    <NumberInput
                      label="Top-5 probability"
                      value={top5Prob}
                      min={winProb}
                      max={1}
                      step={0.005}
                      onChange={(value) => setTop5Prob(value)}
                    />
                    <NumberInput label="Decimal win odds" value={decimalOdds} min={1.01} max={1001} step={0.1} onChange={setDecimalOdds} />
                    {eachWay.error ? <InfoBox tone="warning">{eachWay.error}</InfoBox> : eachWay.value ? <EachWayResult result={eachWay.value} /> : null}
                  </div>
                  <div className="info-panel">
                    <h3>DK Pick 6 probability</h3>
                    <NumberInput label="Projected stat mean" value={pickMean} step={0.1} onChange={setPickMean} />
                    <NumberInput label="Projected standard deviation" value={pickStd} min={0.1} step={0.1} onChange={setPickStd} />
                    <NumberInput label="DK line" value={pickLine} step={0.5} onChange={setPickLine} />
                    <Pick6Result result={pick6} />
                  </div>
                </div>

                {longshots.length ? (
                  <>
                    <h3>60/1+ value candidates</h3>
                    <DataTable
                      rows={longshots}
                      columns={[
                        { key: "name", header: "Player", render: (row) => safeText(row.name) },
                        { key: "odds", header: "DK Odds", align: "right", render: (row) => int(row.dk_odds) },
                        { key: "market", header: "Market Implied", align: "right", render: (row) => pct(row.market_implied, 2) },
                        { key: "model", header: "Model Implied", align: "right", render: (row) => pct(row.model_implied, 2) },
                        { key: "edge", header: "Edge", align: "right", render: (row) => fixed(row.edge, 4) },
                        { key: "ev", header: "EV", align: "right", render: (row) => fixed(row.ev, 2) },
                      ]}
                      maxHeight={500}
                      dense
                    />
                  </>
                ) : (
                  <InfoBox tone="info">Long-shot odds are unavailable for this field.</InfoBox>
                )}

                {names.length >= 2 ? (
                  <>
                    <h3>Head-to-head matchup</h3>
                    <div className="two-col">
                      <Select ariaLabel="Matchup player A" value={playerA} onChange={setPlayerA} options={names.map((name) => ({ value: name, label: name }))} />
                      <Select ariaLabel="Matchup player B" value={playerB} onChange={setPlayerB} options={names.map((name) => ({ value: name, label: name }))} />
                    </div>
                    {h2h ? <H2HResult result={h2h} /> : null}
                  </>
                ) : null}
              </div>
            ),
          },
          {
            label: "Performance",
            content: (
              <div className="stack">
                {performanceState.loading ? <Caption>Loading pick ledger…</Caption> : null}
                {performanceState.error ? <InfoBox tone="warning">{performanceState.error}</InfoBox> : null}
                {performance ? (
                  <>
                    <Metrics>
                      <Metric label="Settled/paper picks" value={performance.summary.bets} />
                      <Metric label="ROI" value={performance.summary.roi === null ? "—" : pct(performance.summary.roi, 1)} />
                      <Metric label="Mean CLV" value={performance.summary.clv === null ? "—" : pct(performance.summary.clv, 2)} />
                      <Metric
                        label="Max drawdown"
                        value={performance.summary.max_drawdown === null ? "—" : `${fixed(performance.summary.max_drawdown, 2)}u`}
                      />
                    </Metrics>
                    {performance.history.length ? (
                      <DataTable
                        rows={performance.history.slice(-100)}
                        columns={[
                          { key: "date", header: "Date", render: (row) => safeText(row.date) },
                          { key: "player", header: "Player", render: (row) => safeText(row.player ?? row.name) },
                          { key: "pnl", header: "P&L", align: "right", render: (row) => fixed(row.pnl, 2) },
                          { key: "stake", header: "Stake", align: "right", render: (row) => fixed(row.stake, 2) },
                        ]}
                        dense
                        maxHeight={320}
                      />
                    ) : (
                      <InfoBox tone="info">
                        No timestamped pick ledger yet. The release gate remains paper-only until closing prices and
                        settlement are recorded.
                      </InfoBox>
                    )}
                    <Caption>
                      Release gate: two forward seasons, 500+ priced selections, positive CLV and net ROI, stable
                      calibration, and explicit dead-heat/withdrawal settlement.
                    </Caption>
                  </>
                ) : null}
              </div>
            ),
          },
        ]}
      />
    </Section>
  );
}
