import type { PredictionsIndex } from "../../lib/types";
import { dateLabel } from "../../lib/format";
import { Caption, DataTable, InfoBox, Section, type TableColumn } from "../ui";

export function UpcomingEventsSection({ index }: { index: PredictionsIndex | null }) {
  const events = index?.upcoming ?? [];
  const columns: Array<TableColumn<(typeof events)[number]>> = [
    {
      key: "date",
      header: "Date",
      render: (row) => (row.date ? dateLabel(row.date) : "—"),
      sortValue: (row) => row.date ?? "",
    },
    {
      key: "name",
      header: "Tournament",
      render: (row) => (
        <span>
          {row.name}
          {row.activeFallback ? <span className="soft-tag">current event</span> : null}
        </span>
      ),
      sortValue: (row) => row.name,
    },
  ];

  return (
    <Section icon="calendar" title="Upcoming PGA Tour Events">
      {events.length ? (
        <>
          <DataTable rows={events} columns={columns} initialSort={{ key: "date", direction: "asc" }} />
          <Caption>
            Showing {events.length} upcoming tournament{events.length === 1 ? "" : "s"} in the next 90 days
            {events.some((event) => event.activeFallback)
              ? " (the active event is included while next season's schedule is unpublished)"
              : ""}
          </Caption>
        </>
      ) : (
        <InfoBox tone="info">
          No upcoming tournaments found in the next 90 days.
        </InfoBox>
      )}
    </Section>
  );
}
