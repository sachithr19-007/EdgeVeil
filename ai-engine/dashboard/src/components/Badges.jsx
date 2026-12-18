import { eventStatusTone, riskLabel, riskTone, scoreText } from "../lib/format";

export function Dot({ tone = "muted" }) {
  return <span className={`dot ${tone}`} aria-hidden="true" />;
}

export function RiskBadge({ risk, showScore = true }) {
  if (!risk) {
    return <span className="badge muted">No score</span>;
  }
  return (
    <span className={`badge ${riskTone(risk.risk_category)}`}>
      {riskLabel(risk.risk_category)}
      {showScore ? ` · ${scoreText(risk.risk_score)}` : ""}
    </span>
  );
}

export function StatusChip({ status }) {
  const label = String(status || "unknown").replaceAll("_", " ");
  return <span className={`badge soft ${eventStatusTone(status)}`}>{label}</span>;
}

export function EmptyState({ title, text }) {
  return (
    <div className="empty-state">
      <strong>{title}</strong>
      {text && <p>{text}</p>}
    </div>
  );
}
