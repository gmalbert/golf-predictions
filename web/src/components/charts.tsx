import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { dateLabel, pct, safeText } from "../lib/format";

const BRAND = {
  navy: "#1b4f7e",
  green: "#3fa34d",
  orange: "#f26522",
  amber: "#f5a623",
};

function hexToRgb(hex: string): [number, number, number] {
  const value = hex.replace("#", "");
  return [parseInt(value.slice(0, 2), 16), parseInt(value.slice(2, 4), 16), parseInt(value.slice(4, 6), 16)];
}

function mix(from: string, to: string, t: number): string {
  const a = hexToRgb(from);
  const b = hexToRgb(to);
  const clamped = Math.max(0, Math.min(1, t));
  const channels = a.map((channel, index) => Math.round(channel + (b[index] - channel) * clamped));
  return `rgb(${channels.join(",")})`;
}

export function sequentialColor(value: number, min: number, max: number, scale: "greens" | "blues" = "greens"): string {
  const span = max - min || 1;
  const t = Math.max(0, Math.min(1, (value - min) / span));
  if (scale === "blues") {
    if (t < 0.5) return mix("#e8f1f8", "#6aa6d6", t * 2);
    return mix("#6aa6d6", "#0f3d66", (t - 0.5) * 2);
  }
  if (t < 0.5) return mix("#e7f5e9", "#7cc487", t * 2);
  return mix("#7cc487", "#175c28", (t - 0.5) * 2);
}

export function courseColor(value: number, min: number, max: number): string {
  const span = max - min || 1;
  const t = Math.max(0, Math.min(1, (value - min) / span));
  // Lower average finish is better (green); higher is worse (orange/red).
  if (t < 0.5) return mix("#3fa34d", "#f5d76e", t * 2);
  return mix("#f5d76e", "#d64545", (t - 0.5) * 2);
}

const PLAYER_PALETTE = [
  "#1b4f7e",
  "#3fa34d",
  "#f26522",
  "#f5a623",
  "#2a9d8f",
  "#8e6bbf",
  "#d64545",
  "#4a7c59",
  "#c78b3b",
  "#457b9d",
  "#6a994e",
  "#bc4749",
];

export function playerColor(index: number): string {
  return PLAYER_PALETTE[index % PLAYER_PALETTE.length];
}

const tooltipStyle = {
  borderRadius: 10,
  border: "1px solid #dbe3ea",
  boxShadow: "0 8px 24px rgba(16, 40, 64, 0.12)",
  fontSize: 12,
};

export function ChartFrame({
  children,
  height = 320,
  label,
  minWidth,
}: {
  children: React.ReactElement;
  height?: number;
  label?: string;
  minWidth?: number;
}) {
  return (
    <div className="chart-frame" style={{ height }}>
      {label ? <div className="chart-label">{label}</div> : null}
      <div className="chart-scroll" style={minWidth ? { overflowX: "auto" } : undefined}>
        <div className="chart-body" style={minWidth ? { minWidth, width: "100%" } : undefined}>
          <ResponsiveContainer width="100%" height="100%">
            {children}
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

export function WinProbabilityChart({
  rows,
  topN,
  scale = "greens",
  height,
}: {
  rows: Array<{ name: string; win_probability: number | null }>;
  topN: number;
  scale?: "greens" | "blues";
  height?: number;
}) {
  const data = rows
    .slice(0, topN)
    .map((row) => ({ name: row.name, value: row.win_probability ?? 0 }))
    .sort((a, b) => a.value - b.value);
  const values = data.map((row) => row.value);
  const min = Math.min(...values, 0);
  const max = Math.max(...values, 0.0001);
  return (
    <ChartFrame height={height ?? Math.max(320, Math.min(topN * 26, 900))} label={`Win Probability – Top ${topN}`}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: 36, bottom: 24, left: 12 }}>
        <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e6ebf0" />
        <XAxis
          type="number"
          tickFormatter={(value) => `${(Number(value) * 100).toFixed(1)}%`}
          tick={{ fontSize: 11, fill: "#4c6373" }}
          label={{ value: "Predicted Win %", position: "insideBottom", offset: -14, fontSize: 11, fill: "#4c6373" }}
        />
        <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11, fill: "#334653" }} interval={0} />
        <Tooltip formatter={(value) => [pct(value, 2), "Win probability"]} contentStyle={tooltipStyle} />
        <Bar dataKey="value" isAnimationActive={false} radius={[0, 4, 4, 0]}>
          {data.map((row) => (
            <Cell key={row.name} fill={sequentialColor(row.value, min, max, scale)} />
          ))}
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}

export function BacktestChart({
  rows,
  height = 400,
}: {
  rows: Array<{ year: number; topN: string; accuracy: number }>;
  height?: number;
}) {
  const years = Array.from(new Set(rows.map((row) => row.year))).sort((a, b) => a - b);
  const topNs = Array.from(new Set(rows.map((row) => row.topN)));
  const data = years.map((year) => {
    const record: Record<string, number> = { year };
    topNs.forEach((topN) => {
      const match = rows.find((row) => row.year === year && row.topN === topN);
      if (match) record[topN] = match.accuracy;
    });
    return record;
  });
  return (
    <ChartFrame height={height}>
      <LineChart data={data} margin={{ top: 12, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis dataKey="year" tick={{ fontSize: 11 }} />
        <YAxis tickFormatter={(value) => `${Math.round(Number(value) * 100)}%`} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(value) => pct(value, 1)} labelFormatter={(label) => `Year ${label}`} contentStyle={tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {topNs.map((topN, index) => (
          <Line
            key={topN}
            type="monotone"
            dataKey={topN}
            stroke={playerColor(index)}
            strokeWidth={2}
            dot={{ r: 3 }}
            connectNulls
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ChartFrame>
  );
}

export function PlayerTrendChart({
  rows,
  player,
  height = 360,
}: {
  rows: Array<{ date: string | null; tournament_rank: number | null; tournament?: string }>;
  player: string;
  height?: number;
}) {
  const data = rows
    .filter((row) => row.date && row.tournament_rank !== null)
    .map((row) => ({ date: row.date as string, rank: Number(row.tournament_rank), tournament: row.tournament }))
    .sort((a, b) => Date.parse(a.date) - Date.parse(b.date));
  return (
    <ChartFrame height={height} label={`${player} – Tournament Finish History`}>
      <ComposedChart data={data} margin={{ top: 12, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis dataKey="date" tickFormatter={(value) => dateLabel(value)} tick={{ fontSize: 10 }} minTickGap={24} />
        <YAxis reversed tick={{ fontSize: 11 }} label={{ value: "Finish position", angle: -90, position: "insideLeft", fontSize: 11 }} />
        <Tooltip
          contentStyle={tooltipStyle}
          formatter={(value) => [`#${value}`, "Finish"]}
          labelFormatter={(value) => dateLabel(value)}
        />
        <Line type="linear" dataKey="rank" stroke="#6aa6d6" strokeDasharray="3 4" dot={false} isAnimationActive={false} />
        <Scatter dataKey="rank" fill={BRAND.navy} isAnimationActive={false} />
      </ComposedChart>
    </ChartFrame>
  );
}

export function CourseAverageChart({
  rows,
  player,
  height = 330,
}: {
  rows: Array<{ tournament: string; average: number }>;
  player: string;
  height?: number;
}) {
  const min = Math.min(...rows.map((row) => row.average));
  const max = Math.max(...rows.map((row) => row.average));
  return (
    <ChartFrame height={height} label={`${player} – Average Finish by Course`} minWidth={Math.max(720, rows.length * 58)}>
      <BarChart data={rows} margin={{ top: 8, right: 16, bottom: 90, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e6ebf0" />
        <XAxis dataKey="tournament" tick={{ fontSize: 10 }} angle={-35} textAnchor="end" interval={0} height={100} />
        <YAxis reversed tick={{ fontSize: 11 }} />
        <Tooltip formatter={(value) => [`#${Number(value).toFixed(1)}`, "Avg finish"]} contentStyle={tooltipStyle} />
        <Bar dataKey="average" isAnimationActive={false} radius={[4, 4, 0, 0]}>
          {rows.map((row) => (
            <Cell key={row.tournament} fill={courseColor(row.average, min, max)} />
          ))}
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}

export function DistanceAccuracyChart({
  rows,
  xKey,
  xLabel,
  height = 340,
}: {
  rows: Array<Record<string, unknown>>;
  xKey: string;
  xLabel: string;
  height?: number;
}) {
  const data = rows
    .map((row) => ({
      name: safeText(row.name),
      x: Number(row[xKey]),
      y: Number(row.gir_pct_season ?? row.driving_accuracy_season),
    }))
    .filter((row) => Number.isFinite(row.x) && Number.isFinite(row.y));
  return (
    <ChartFrame height={height} label={`${xLabel} vs accuracy`}>
      <ScatterChart margin={{ top: 12, right: 24, bottom: 20, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis type="number" dataKey="x" name={xLabel} tick={{ fontSize: 11 }} />
        <YAxis type="number" dataKey="y" name="GIR %" tick={{ fontSize: 11 }} />
        <ZAxis range={[40, 40]} />
        <Tooltip
          contentStyle={tooltipStyle}
          formatter={(value, name) => [typeof value === "number" ? value.toFixed(2) : String(value), String(name)]}
          labelFormatter={() => ""}
          content={({ active, payload }) => {
            if (!active || !payload?.length) return null;
            const row = payload[0].payload as { name: string; x: number; y: number };
            return (
              <div className="chart-tooltip">
                <strong>{row.name}</strong>
                <div>
                  {xLabel}: {row.x.toFixed(1)}
                </div>
                <div>GIR %: {row.y.toFixed(1)}</div>
              </div>
            );
          }}
        />
        <Scatter data={data} fill={BRAND.green} fillOpacity={0.65} isAnimationActive={false} />
      </ScatterChart>
    </ChartFrame>
  );
}

export function CumulativePnlChart({ rows, height = 300 }: { rows: Array<Record<string, unknown>>; height?: number }) {
  const data = rows
    .map((row) => ({ date: String(row.date ?? ""), pnl: Number(row.cumulative_pnl ?? 0) }))
    .filter((row) => row.date);
  return (
    <ChartFrame height={height} label="Cumulative P&L">
      <LineChart data={data} margin={{ top: 12, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis dataKey="date" tickFormatter={(value) => dateLabel(value)} tick={{ fontSize: 10 }} minTickGap={30} />
        <YAxis tick={{ fontSize: 11 }} />
        <Tooltip formatter={(value) => [`${Number(value).toFixed(2)}u`, "Cumulative P&L"]} labelFormatter={(value) => dateLabel(value)} contentStyle={tooltipStyle} />
        <Line type="monotone" dataKey="pnl" stroke={BRAND.green} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ChartFrame>
  );
}

export function OwgrChart({
  dates,
  players,
  height = 420,
  label = "Top-50 OWGR movement",
}: {
  dates: string[];
  players: Array<{ name: string; ranks: Array<number | null> }>;
  height?: number;
  label?: string;
}) {
  const data = dates.map((date, index) => {
    const record: Record<string, string | number | null> = { date };
    players.forEach((player) => {
      record[player.name] = player.ranks[index];
    });
    return record;
  });
  return (
    <ChartFrame height={height} label={label}>
      <LineChart data={data} margin={{ top: 12, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis dataKey="date" tickFormatter={(value) => dateLabel(value)} tick={{ fontSize: 10 }} minTickGap={40} />
        <YAxis reversed domain={[1, 50]} tick={{ fontSize: 10 }} />
        <Tooltip
          contentStyle={{ ...tooltipStyle, maxHeight: 240, overflow: "auto" }}
          labelFormatter={(value) => dateLabel(value)}
          formatter={(value, name) => [value === null ? "—" : `#${value}`, String(name)]}
        />
        {players.map((player, index) => (
          <Line
            key={player.name}
            type="monotone"
            dataKey={player.name}
            stroke={players.length === 1 ? BRAND.green : playerColor(index)}
            strokeWidth={players.length === 1 ? 2.5 : 1.2}
            dot={false}
            connectNulls={false}
            isAnimationActive={false}
            strokeOpacity={players.length === 1 ? 1 : 0.75}
          />
        ))}
      </LineChart>
    </ChartFrame>
  );
}

export function FuturesCharts({ rows }: { rows: Array<Record<string, unknown>> }) {
  const tournaments = Array.from(new Set(rows.map((row) => safeText(row.tournament))));
  return (
    <div className="facet-grid">
      {tournaments.map((tournament) => {
        const data = rows
          .filter((row) => safeText(row.tournament) === tournament)
          .map((row) => ({
            captured_at: String(row.captured_at ?? ""),
            odds: Number(row.odds),
            player: safeText(row.player),
          }))
          .sort((a, b) => a.captured_at.localeCompare(b.captured_at));
        const players = Array.from(new Set(data.map((row) => row.player)));
        const records = Array.from(new Set(data.map((row) => row.captured_at))).map((captured_at) => {
          const record: Record<string, string | number> = { captured_at };
          players.forEach((player) => {
            const match = data.find((row) => row.captured_at === captured_at && row.player === player);
            if (match) record[player] = match.odds;
          });
          return record;
        });
        return (
          <div key={tournament} className="facet">
            <div className="facet-title">{tournament}</div>
            <ChartFrame height={260}>
              <LineChart data={records} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
                <XAxis dataKey="captured_at" tickFormatter={(value) => dateLabel(value)} tick={{ fontSize: 9 }} minTickGap={30} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip formatter={(value, name) => [value, String(name)]} labelFormatter={(value) => dateLabel(value)} contentStyle={tooltipStyle} />
                {players.slice(0, 12).map((player, index) => (
                  <Line key={player} type="monotone" dataKey={player} stroke={playerColor(index)} strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
                ))}
              </LineChart>
            </ChartFrame>
          </div>
        );
      })}
    </div>
  );
}

export function LiveTrajectoryChart({ rows }: { rows: Array<Record<string, unknown>> }) {
  const players = Array.from(new Set(rows.map((row) => safeText(row.name))));
  const captured = Array.from(new Set(rows.map((row) => String(row.captured_at ?? "")))).sort();
  const data = captured.map((captured_at) => {
    const record: Record<string, string | number> = { captured_at };
    players.forEach((player) => {
      const match = rows.find((row) => String(row.captured_at ?? "") === captured_at && safeText(row.name) === player);
      if (match) record[player] = Number(match.live_win_probability ?? 0);
    });
    return record;
  });
  return (
    <ChartFrame height={360} label="Win-probability trajectory">
      <LineChart data={data} margin={{ top: 12, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e6ebf0" />
        <XAxis dataKey="captured_at" tickFormatter={(value) => dateLabel(value)} tick={{ fontSize: 10 }} minTickGap={30} />
        <YAxis tickFormatter={(value) => `${(Number(value) * 100).toFixed(0)}%`} tick={{ fontSize: 10 }} />
        <Tooltip formatter={(value, name) => [pct(value, 1), String(name)]} labelFormatter={(value) => dateLabel(value)} contentStyle={tooltipStyle} />
        {players.slice(0, 12).map((player, index) => (
          <Line key={player} type="monotone" dataKey={player} stroke={playerColor(index)} strokeWidth={1.6} dot={false} connectNulls isAnimationActive={false} />
        ))}
      </LineChart>
    </ChartFrame>
  );
}
