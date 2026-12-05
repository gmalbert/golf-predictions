import { useEffect, useMemo, useState } from "react";
import { useDocumentTitle, SidebarPortal } from "../components/Layout";
import { PageHeader, RadioGroup, Select, Slider, InfoBox, Loading, ErrorNote, Caption } from "../components/ui";
import { Icon } from "../components/icons";
import { PredictionPanel } from "../components/sections/PredictionPanel";
import { ModelConfidenceSection, ModelQualitySection, BacktestingSection } from "../components/sections/ModelQuality";
import { UpcomingEventsSection } from "../components/sections/UpcomingEvents";
import { ValueBetsSection } from "../components/sections/ValueBets";
import { IntelligenceHub } from "../components/sections/IntelligenceHub";
import { useJson } from "../lib/data";
import type { IntelligenceData, Meta, ModelQuality, PredictionDoc, PredictionsIndex, ValueBetsData } from "../lib/types";

type Mode = "upcoming" | "historical";

export function PredictionsPage() {
  const [mode, setMode] = useState<Mode>("upcoming");
  const [selectedUpcoming, setSelectedUpcoming] = useState<string | null>(null);
  const [selectedHistorical, setSelectedHistorical] = useState<string | null>(null);
  const [topN, setTopN] = useState(20);

  const indexState = useJson<PredictionsIndex>("predictions/index.json");
  const metaState = useJson<Meta>("meta.json");
  const qualityState = useJson<ModelQuality>("model_quality.json");
  const valueState = useJson<ValueBetsData>("value_bets.json");
  const intelligenceState = useJson<IntelligenceData>("intelligence.json");

  useEffect(() => {
    if (!indexState.data) return;
    if (!selectedUpcoming) setSelectedUpcoming(indexState.data.defaultUpcoming ?? indexState.data.upcoming[0]?.key ?? null);
    if (!selectedHistorical) setSelectedHistorical(indexState.data.defaultHistorical ?? indexState.data.historical[0]?.key ?? null);
  }, [indexState.data, selectedHistorical, selectedUpcoming]);

  const upcoming = indexState.data?.upcoming ?? [];
  const historical = indexState.data?.historical ?? [];

  const predictionKey = mode === "upcoming" ? selectedUpcoming : selectedHistorical;
  const predictionPath = predictionKey ? `predictions/${mode}/${predictionKey}.json` : null;
  const predictionState = useJson<PredictionDoc>(predictionPath);

  const currentDisplay = predictionState.data?.display ?? (mode === "upcoming" ? upcoming.find((item) => item.key === selectedUpcoming)?.display : historical.find((item) => item.key === selectedHistorical)?.display);

  useDocumentTitle(currentDisplay ? `Predictions – ${currentDisplay}` : "Tournament Predictions");

  const quality = qualityState.data;
  const intelligence = intelligenceState.data;
  const rows = predictionState.data?.rows ?? [];

  const modeMissing = mode === "upcoming" && !upcoming.length;

  const settings = useMemo(
    () => (
      <div className="sidebar-settings">
        <h3>Settings</h3>
        <RadioGroup
          label="Prediction Mode"
          value={mode}
          onChange={(value) => setMode(value as Mode)}
          options={[
            { value: "historical", label: "Historical Tournaments" },
            { value: "upcoming", label: "Upcoming Tournaments" },
          ]}
        />
        {mode === "upcoming" ? (
          upcoming.length ? (
            <>
              <Select
                ariaLabel="Select Upcoming Tournament"
                value={selectedUpcoming ?? ""}
                onChange={setSelectedUpcoming}
                options={upcoming.map((item) => ({ value: item.key, label: item.display }))}
              />
              {upcoming.find((item) => item.key === selectedUpcoming)?.hasOdds ? (
                <Caption>
                  <span className="inline-legend">
                    <Icon name="dollar" size={12} /> DraftKings odds available
                  </span>
                </Caption>
              ) : null}
              {upcoming.find((item) => item.key === selectedUpcoming)?.activeFallback ? (
                <Caption>Current event included while the next season&apos;s schedule is unpublished.</Caption>
              ) : null}
            </>
          ) : (
            <InfoBox tone="warning">
              No upcoming tournaments found in the next 90 days.
            </InfoBox>
          )
        ) : (
          <Select
            ariaLabel="Select Tournament"
            value={selectedHistorical ?? ""}
            onChange={setSelectedHistorical}
            options={historical.map((item) => ({ value: item.key, label: item.display }))}
          />
        )}
        <Slider label="Top-N Predictions" value={topN} min={5} max={50} step={5} onChange={setTopN} />
        <div className="sidebar-meta">
          <div>Data generated</div>
          <strong>{metaState.data?.generated_at ? new Date(metaState.data.generated_at).toLocaleString() : "—"}</strong>
          <span>
            {indexState.data?.historical.length ?? 0} historical · {indexState.data?.upcoming.length ?? 0} upcoming
          </span>
        </div>
      </div>
    ),
    [historical, indexState.data, metaState.data, mode, selectedHistorical, selectedUpcoming, topN, upcoming],
  );

  return (
    <>
      <SidebarPortal>{settings}</SidebarPortal>
      <PageHeader
        logo
        eyebrow="Fairway Oracle"
        icon="predictions"
        title="PGA Tournament Predictions"
        subtitle={
          currentDisplay
            ? `Winner probabilities, market edges, model diagnostics and player analytics. Current board: ${currentDisplay}.`
            : "Winner probabilities, market edges, model diagnostics and player analytics — generated nightly and served as a static site."
        }
      />

      {indexState.loading ? <Loading label="Loading tournament index…" /> : null}
      {indexState.error ? <ErrorNote error={indexState.error} /> : null}

      {modeMissing ? (
        <InfoBox tone="warning">
          No upcoming tournaments found in the next 90 days. Switch to <strong>Historical Tournaments</strong> to browse
          completed events.
        </InfoBox>
      ) : null}

      {predictionState.loading ? <Loading label="Loading predictions…" /> : null}
      {predictionState.error ? <ErrorNote error={predictionState.error} /> : null}
      {predictionState.data ? <PredictionPanel doc={predictionState.data} topN={topN} /> : null}

      <ModelConfidenceSection quality={quality} loading={qualityState.loading} error={qualityState.error} />
      <ModelQualitySection quality={quality} loading={qualityState.loading} error={qualityState.error} />
      <BacktestingSection quality={quality} loading={qualityState.loading} />
      <UpcomingEventsSection index={indexState.data} />
      <ValueBetsSection data={valueState.data} loading={valueState.loading} error={valueState.error} />
      <IntelligenceHub tournament={predictionState.data?.tournament ?? null} rows={rows} intelligence={intelligence} />
    </>
  );
}
