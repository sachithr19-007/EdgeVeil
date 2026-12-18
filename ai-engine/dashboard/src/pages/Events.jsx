import { useMemo, useState } from "react";
import { EmptyState, RiskBadge, StatusChip } from "../components/Badges";
import { EVENT_TYPES, RISK_CATEGORIES, formatFullTime, formatRelative } from "../lib/format";

const SORTS = [
  { key: "newest", label: "Newest first" },
  { key: "oldest", label: "Oldest first" },
  { key: "risk-high", label: "Highest risk" },
  { key: "risk-low", label: "Lowest risk" },
];

function riskScore(risk) {
  const value = Number(risk?.risk_score);
  return Number.isFinite(value) ? value : -1;
}

export default function Events({ events, risksByEvent, nowMs }) {
  const [eventType, setEventType] = useState("");
  const [riskCategory, setRiskCategory] = useState("");
  const [sort, setSort] = useState("newest");

  const rows = useMemo(() => {
    const filtered = events.filter((event) => {
      if (eventType && event.event_type !== eventType) return false;
      if (riskCategory) {
        const risk = risksByEvent[event.event_id];
        if (!risk || risk.risk_category !== riskCategory) return false;
      }
      return true;
    });
    return filtered.sort((a, b) => {
      const timeA = Date.parse(a.start_timestamp) || 0;
      const timeB = Date.parse(b.start_timestamp) || 0;
      if (sort === "oldest") return timeA - timeB;
      if (sort === "risk-high") return riskScore(risksByEvent[b.event_id]) - riskScore(risksByEvent[a.event_id]);
      if (sort === "risk-low") return riskScore(risksByEvent[a.event_id]) - riskScore(risksByEvent[b.event_id]);
      return timeB - timeA;
    });
  }, [events, risksByEvent, eventType, riskCategory, sort]);

  return (
    <div className="page-stack">
      <article className="card">
        <div className="panel-head">
          <div>
            <h2>Event History</h2>
            <p className="panel-sub">
              {rows.length} of {events.length} stored events
            </p>
          </div>
          <span className="badge muted">Metadata only</span>
        </div>

        <div className="filters">
          <select
            aria-label="Filter events by type"
            value={eventType}
            onChange={(event) => setEventType(event.target.value)}
          >
            <option value="">All event types</option>
            {EVENT_TYPES.map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter events by risk category"
            value={riskCategory}
            onChange={(event) => setRiskCategory(event.target.value)}
          >
            <option value="">All risk categories</option>
            {RISK_CATEGORIES.map((category) => (
              <option key={category} value={category}>
                {category}
              </option>
            ))}
          </select>
          <select
            aria-label="Sort events"
            value={sort}
            onChange={(event) => setSort(event.target.value)}
          >
            {SORTS.map((option) => (
              <option key={option.key} value={option.key}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        {events.length === 0 ? (
          <EmptyState title="No events stored yet" text="Classified events from the AI engine appear here." />
        ) : rows.length === 0 ? (
          <EmptyState title="No matching events" text="Clear or change the filters to see more results." />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Event</th>
                  <th>Date &amp; time</th>
                  <th>Zone</th>
                  <th>Risk</th>
                  <th>Status</th>
                  <th>Evidence</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((event) => {
                  const risk = risksByEvent[event.event_id];
                  const hasMaskedPreview = Boolean(event.metadata?.masked_preview_path);
                  const evidence = Array.isArray(event.evidence) ? event.evidence : [];
                  return (
                    <tr key={event.event_id}>
                      <td className="cell-strong">{event.event_type}</td>
                      <td className="cell-muted">
                        {formatFullTime(event.start_timestamp)}
                        <span className="cell-sub">{formatRelative(event.start_timestamp, nowMs)}</span>
                      </td>
                      <td>{event.zone_id || "—"}</td>
                      <td>
                        <RiskBadge risk={risk} />
                      </td>
                      <td>
                        <StatusChip status={event.status} />
                      </td>
                      <td>
                        <span className={`badge soft ${hasMaskedPreview ? "mint" : "muted"}`}>
                          {hasMaskedPreview ? "Masked snapshot" : "Metadata only"}
                        </span>
                        {evidence.length > 0 && (
                          <span className="cell-sub" title={evidence.join("\n")}>
                            {evidence[0]}
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </article>
    </div>
  );
}
