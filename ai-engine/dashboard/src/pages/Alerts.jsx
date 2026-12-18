import { useMemo, useState } from "react";
import { EmptyState, RiskBadge, StatusChip } from "../components/Badges";
import { formatFullTime, formatRelative, isAlertEvent, riskLabel, riskTone, scoreText } from "../lib/format";

export default function Alerts({ events, risksByEvent, nowMs }) {
  const [severity, setSeverity] = useState("");

  const alertEvents = useMemo(
    () =>
      events
        .filter((event) => isAlertEvent(event, risksByEvent[event.event_id]))
        .sort((a, b) => (Date.parse(b.start_timestamp) || 0) - (Date.parse(a.start_timestamp) || 0)),
    [events, risksByEvent]
  );

  const filtered = alertEvents.filter((event) => {
    if (!severity) return true;
    const risk = risksByEvent[event.event_id];
    return risk && risk.risk_category === severity;
  });

  const counts = {
    total: alertEvents.length,
    critical: alertEvents.filter((event) => risksByEvent[event.event_id]?.risk_category === "CRITICAL").length,
    high: alertEvents.filter((event) => risksByEvent[event.event_id]?.risk_category === "HIGH").length,
    night: alertEvents.filter((event) => event.event_type === "NIGHT_TIME_PRESENCE").length,
    loitering: alertEvents.filter((event) => event.event_type === "DOORSTEP_LOITERING").length,
  };

  return (
    <div className="page-stack">
      <section className="stat-grid four" aria-label="Alert summary">
        <article className="card stat-card small">
          <span className="stat-label">Active Alerts</span>
          <div className="stat-value">{counts.total}</div>
          <span className="stat-delta muted">Night, loitering, and high risk</span>
        </article>
        <article className="card stat-card small">
          <span className="stat-label">Critical</span>
          <div className={`stat-value ${counts.critical ? "coral-text" : ""}`}>{counts.critical}</div>
          <span className="stat-delta muted">Highest risk category</span>
        </article>
        <article className="card stat-card small">
          <span className="stat-label">High Risk</span>
          <div className={`stat-value ${counts.high ? "coral-text" : ""}`}>{counts.high}</div>
          <span className="stat-delta muted">Scored HIGH</span>
        </article>
        <article className="card stat-card small">
          <span className="stat-label">Night / Loitering</span>
          <div className="stat-value">
            {counts.night} <span className="value-divider">/</span> {counts.loitering}
          </div>
          <span className="stat-delta muted">Watch conditions</span>
        </article>
      </section>

      <article className="card">
        <div className="panel-head">
          <div>
            <h2>Security Alerts</h2>
            <p className="panel-sub">Events that need attention, newest first</p>
          </div>
          <select
            aria-label="Filter alerts by severity"
            value={severity}
            onChange={(event) => setSeverity(event.target.value)}
          >
            <option value="">All severities</option>
            <option value="CRITICAL">Critical risk</option>
            <option value="HIGH">High risk</option>
          </select>
        </div>

        {alertEvents.length === 0 ? (
          <EmptyState
            title="No security alerts detected"
            text="Night presence, doorstep loitering, and high-risk events will be listed here."
          />
        ) : filtered.length === 0 ? (
          <EmptyState title="No alerts at this severity" text="Choose another severity filter." />
        ) : (
          <ul className="alert-list">
            {filtered.map((event) => {
              const risk = risksByEvent[event.event_id];
              const tone = riskTone(risk?.risk_category);
              return (
                <li key={event.event_id} className={`alert-item ${tone}`}>
                  <div className="alert-main">
                    <div className="alert-title-row">
                      <strong>{event.event_type}</strong>
                      <RiskBadge risk={risk} />
                      <StatusChip status={event.status} />
                    </div>
                    <p className="alert-explanation">
                      {risk?.explanation || "No risk explanation is stored for this event."}
                    </p>
                    <div className="alert-meta">
                      <span>{formatFullTime(event.start_timestamp)}</span>
                      <span>{formatRelative(event.start_timestamp, nowMs)}</span>
                      <span>Zone: {event.zone_id || "—"}</span>
                      {risk && (
                        <span>
                          {riskLabel(risk.risk_category)} · {scoreText(risk.risk_score)}/100
                        </span>
                      )}
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </article>
    </div>
  );
}
