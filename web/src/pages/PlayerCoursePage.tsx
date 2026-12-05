import { useEffect, useMemo, useState } from "react";
import { useDocumentTitle } from "../components/Layout";
import { Caption, DataTable, InfoBox, KeyValueList, Loading, PageHeader, Section, Select, type TableColumn } from "../components/ui";
import { DistanceAccuracyChart } from "../components/charts";
import { hydrate, useJson } from "../lib/data";
import type { PlayerCourseIndex, PlayerCourseShard } from "../lib/types";
import { fixed, int, safeText } from "../lib/format";
import { rankFieldByCourseFit } from "../lib/stats";

type CourseRow = Record<string, unknown>;

export function PlayerCoursePage() {
  const indexState = useJson<PlayerCourseIndex>("player_course/index.json");
  const [selected, setSelected] = useState("");
  const [selectedPlayer, setSelectedPlayer] = useState("");
  useDocumentTitle("Player & Course Analytics");

  useEffect(() => {
    if (!selected && indexState.data?.tournaments.length) {
      setSelected(indexState.data.tournaments[0].key);
    }
  }, [indexState.data, selected]);

  const shardState = useJson<PlayerCourseShard>(selected ? `player_course/${selected}.json` : null);
  const summary = indexState.data?.tournaments.find((tournament) => tournament.key === selected);

  const rows = useMemo<CourseRow[]>(() => {
    const data = hydrate(shardState.data?.table);
    return data.map((row) => ({
      ...row,
      player: row.name,
      sg_ott: row.sg_off_tee_season,
      sg_app: row.sg_approach_season,
      sg_arg: row.sg_around_green_season,
      sg_putt: row.sg_putting_season,
    }));
  }, [shardState.data]);

  const field = useMemo(() => {
    return [...rows].sort((a, b) => {
      const left = Date.parse(String(a.date ?? ""));
      const right = Date.parse(String(b.date ?? ""));
      return (Number.isNaN(right) ? 0 : right) - (Number.isNaN(left) ? 0 : left);
    });
  }, [rows]);

  const names = useMemo(() => Array.from(new Set(field.map((row) => safeText(row.name)).filter((name) => name !== "—"))).sort(), [field]);

  useEffect(() => {
    if (names.length && !names.includes(selectedPlayer)) setSelectedPlayer(names[0]);
  }, [names, selectedPlayer]);

  const dna = useMemo(() => {
    if (!rows.length) return null;
    const scores = rows.map((row) => Number(row.numeric_total_score)).filter((value) => Number.isFinite(value));
    const average = scores.length ? scores.reduce((sum, value) => sum + value, 0) / scores.length : null;
    const champions = rows.filter((row) => Number(row.tournament_rank) === 1);
    return {
      "Field scoring average": average === null ? null : Math.round(average * 100) / 100,
      "Field size": rows.length,
      "Champion profile": champions.length
        ? champions
            .map((row) => safeText(row.name, ""))
            .filter(Boolean)
            .slice(0, 3)
            .join(", ")
        : null,
    };
  }, [rows]);

  const hasSG = rows.length > 0 && ["sg_ott", "sg_app", "sg_arg", "sg_putt"].every((key) => key in rows[0]);
  const fitted = useMemo(() => (hasSG ? rankFieldByCourseFit(rows, shardState.data?.tournament ?? "") : []), [hasSG, rows, shardState.data?.tournament]);
  const hasDriving = rows.length > 0 && "driving_distance_season" in rows[0] && ("gir_pct_season" in rows[0] || "driving_accuracy_season" in rows[0]);

  const card = useMemo(() => {
    const matches = field.filter((row) => row.name === selectedPlayer).sort((a, b) => String(b.date ?? "").localeCompare(String(a.date ?? "")));
    return matches[0] ?? null;
  }, [field, selectedPlayer]);

  const majors = selectedPlayer ? indexState.data?.majorsByPlayer?.[selectedPlayer] ?? [] : [];

  const fitColumns: Array<TableColumn<(typeof fitted)[number]>> = [
    { key: "player", header: "Player", render: (row) => safeText(row.name), sortValue: (row) => safeText(row.name) },
    { key: "fit", header: "Course Fit", align: "right", render: (row) => fixed(row.course_fit, 3), sortValue: (row) => row.course_fit },
    { key: "ott", header: "SG: OTT", align: "right", render: (row) => fixed(row.sg_ott, 3), sortValue: (row) => Number(row.sg_ott) },
    { key: "app", header: "SG: APP", align: "right", render: (row) => fixed(row.sg_app, 3), sortValue: (row) => Number(row.sg_app) },
    { key: "arg", header: "SG: ARG", align: "right", render: (row) => fixed(row.sg_arg, 3), sortValue: (row) => Number(row.sg_arg) },
    { key: "putt", header: "SG: PUTT", align: "right", render: (row) => fixed(row.sg_putt, 3), sortValue: (row) => Number(row.sg_putt) },
  ];

  return (
    <>
      <PageHeader eyebrow="Course DNA & player cards" icon="player" title="Player & Course Analytics" subtitle="Strokes-gained course fit, distance and accuracy profiles, player form and major championship history." />

      {indexState.loading ? <Loading label="Loading course catalogue…" /> : null}
      {indexState.error ? <InfoBox tone="error">{indexState.error}</InfoBox> : null}

      {indexState.data && indexState.data.tournaments.length ? (
        <Section
          icon="flag"
          title={shardState.data?.tournament ?? "Course"}
          description="Course fit is an explanatory pre-tournament feature, not a guarantee; only prior tournament data is eligible for training."
        >
          <div className="inline-control">
            <label htmlFor="course-select">Tournament/course</label>
            <Select
              id="course-select"
              value={selected}
              onChange={setSelected}
              options={indexState.data.tournaments.map((tournament) => ({ value: tournament.key, label: tournament.name }))}
            />
          </div>

          {shardState.loading ? <Loading label="Loading course field…" /> : null}
          {shardState.error ? <InfoBox tone="error">{shardState.error}</InfoBox> : null}

          {rows.length ? (
            <>
              <h3 className="subheading">Course DNA</h3>
              {dna ? (
                <KeyValueList
                  items={Object.entries(dna).map(([label, value]) => ({
                    label,
                    value:
                      value === null
                        ? "—"
                        : typeof value === "number"
                          ? Number.isInteger(value)
                            ? value.toLocaleString()
                            : fixed(value, 2)
                          : value,
                  }))}
                />
              ) : null}

              {hasSG ? (
                <>
                  <h3 className="subheading">Course fit</h3>
                  <DataTable rows={fitted.slice(0, 50)} columns={fitColumns} maxHeight={1400} dense initialSort={{ key: "fit", direction: "desc" }} />
                </>
              ) : (
                <InfoBox tone="info">
                  SG component data is not available for this course yet.
                </InfoBox>
              )}

              {hasDriving ? (
                <DistanceAccuracyChart
                  rows={rows}
                  xKey="driving_distance_season"
                  xLabel="Driving distance"
                />
              ) : null}

              <h3 className="subheading">Player card</h3>
              <div className="inline-control">
                <label htmlFor="player-card-select">Player</label>
                <Select
                  id="player-card-select"
                  value={selectedPlayer}
                  onChange={setSelectedPlayer}
                  options={names.map((name) => ({ value: name, label: name }))}
                />
              </div>
              {card ? (
                <div className="player-card">
                  <div className="player-card-head">
                    <div>
                      <div className="eyebrow">Player card</div>
                      <h3>{safeText(card.name)}</h3>
                    </div>
                    <div className="player-card-meta">
                      <span>OWGR {int(card.owgr_rank_current)}</span>
                      <span>SG total {fixed(card.sg_total_season, 2)}</span>
                      <span>Course avg {fixed(card.course_history_avg_score, 1)}</span>
                    </div>
                  </div>
                  {majors.length ? (
                    <DataTable
                      rows={majors}
                      columns={[
                        { key: "year", header: "Year", align: "right", render: (row) => int(row.year), sortValue: (row) => row.year },
                        { key: "tournament", header: "Major", render: (row) => safeText(row.tournament), sortValue: (row) => safeText(row.tournament) },
                        { key: "rank", header: "Finish", align: "right", render: (row) => int(row.tournament_rank), sortValue: (row) => row.tournament_rank },
                      ]}
                      dense
                      maxHeight={320}
                    />
                  ) : (
                    <Caption>No major championship rows recorded for this player.</Caption>
                  )}
                </div>
              ) : null}

              {summary ? (
                <Caption>
                  {summary.name} · {summary.rows} historical player-tournament rows · {summary.hasSG ? "SG decomposition available" : "SG data unavailable"}
                </Caption>
              ) : null}
            </>
          ) : !shardState.loading ? (
            <InfoBox tone="info">
              Run the extended-feature build to unlock player cards, course DNA, and SG analysis.
            </InfoBox>
          ) : null}
        </Section>
      ) : !indexState.loading ? (
        <InfoBox tone="info">
          Run the extended-feature build to unlock player cards, course DNA, and SG analysis.
        </InfoBox>
      ) : null}
    </>
  );
}
