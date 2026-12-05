import { useDocumentTitle } from "../components/Layout";
import { PageHeader } from "../components/ui";
import { FeatureExplorerSection } from "../components/sections/FeatureExplorer";
import { useJson } from "../lib/data";
import type { FeatureIndex } from "../lib/types";

export function FeaturesPage() {
  const state = useJson<FeatureIndex>("features/index.json");
  useDocumentTitle("Player Stats & Features");

  return (
    <>
      <PageHeader
        eyebrow="Player & field explorer"
        icon="search"
        title="Player Stats & Features"
        subtitle="Filter player-tournament records by year, event, and player; review form trends and course history."
      />
      <FeatureExplorerSection
        index={state.data}
        loading={state.loading}
        error={state.error}
        title="Feature explorer"
      />
    </>
  );
}
