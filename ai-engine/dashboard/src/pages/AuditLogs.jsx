import { useEffect, useState } from "react";
import { EmptyState } from "../components/Badges";
import { AuditIcon, RefreshIcon, ShieldCheckIcon } from "../components/Icons";
import { formatFullTime } from "../lib/format";

const API_BASE = import.meta.env.VITE_API_BASE || "";

function detailText(metadata) {
  if (!metadata || typeof metadata !== "object") return "—";
  const entries = Object.entries(metadata).filter(([key]) => key !== "_hash" && key !== "_previous_hash");
  if (entries.length === 0) return "—";
  return entries
    .map(([key, value]) => `${key}=${typeof value === "object" ? JSON.stringify(value) : String(value)}`)
    .join(" · ");
}

export default function AuditLogs() {
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setState((current) => ({ ...current, loading: true, error: "" }));
    fetch(`${API_BASE}/api/audit?limit=200`)
      .then(async (response) => {
        if (!response.ok) throw new Error("Audit request failed.");
        return response.json();
      })
      .then((data) => {
        if (!cancelled) setState({ loading: false, error: "", data });
      })
      .catch((err) => {
        if (!cancelled) {
          setState({
            loading: false,
            error: err && err.message ? err.message : "Could not load audit records.",
            data: null,
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const { loading, error, data } = state;
  const records = Array.isArray(data?.records) ? data.records : [];
  const verification = data?.verification || null;
  const available = data ? data.available !== false : false;

  return (
    <div className="page-stack">
      <article className="card">
        <div className="panel-head">
          <div>
            <h2>Audit Logs</h2>
            <p className="panel-sub">Hash-chained record of API, MQTT, and configuration activity</p>
          </div>
          <div className="panel-actions">
            {available && verification && (
              <span className={`pill ${verification.ok ? "mint" : "coral"}`}>
                <ShieldCheckIcon size={15} />
                {verification.ok ? "Chain verified" : "Verification failed"}
              </span>
            )}
            <button className="ghost-button" onClick={() => setReloadKey((key) => key + 1)}>
              <RefreshIcon size={15} /> Refresh
            </button>
          </div>
        </div>

        {verification && available && (
          <p className="hint-text">
            {verification.records_checked} record{verification.records_checked === 1 ? "" : "s"} checked
            {verification.reason ? ` · ${verification.reason}` : ""}
          </p>
        )}

        {loading ? (
          <EmptyState title="Loading audit records..." />
        ) : error ? (
          <EmptyState title="Could not load audit records" text={`${error} Check that the backend is running.`} />
        ) : !available ? (
          <EmptyState
            title="Audit service not configured"
            text="This backend instance has no audit service attached."
          />
        ) : records.length === 0 ? (
          <EmptyState
            title="No audit records yet"
            text="API access, MQTT messages, and configuration changes are recorded here."
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Time</th>
                  <th>Action</th>
                  <th>Entity</th>
                  <th>Status</th>
                  <th>Details</th>
                  <th>Hash</th>
                </tr>
              </thead>
              <tbody>
                {records.map((record) => (
                  <tr key={record.audit_id}>
                    <td className="cell-muted">{record.audit_id}</td>
                    <td className="cell-muted">
                      {formatFullTime(record.timestamp)}
                    </td>
                    <td className="cell-strong">{record.action}</td>
                    <td>
                      <span className="cell-strong">{record.entity_type}</span>
                      <span className="cell-sub">{record.entity_id}</span>
                    </td>
                    <td>
                      <span className={`badge soft ${record.status === "success" ? "mint" : "coral"}`}>
                        {record.status}
                      </span>
                    </td>
                    <td className="cell-muted cell-wrap" title={detailText(record.metadata)}>
                      {detailText(record.metadata)}
                    </td>
                    <td className="cell-mono" title={record.record_hash || ""}>
                      {record.record_hash ? `${record.record_hash.slice(0, 12)}…` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </article>

      <article className="card audit-note">
        <span className="stat-icon">
          <AuditIcon size={18} />
        </span>
        <p className="hint-text">
          Audit rows are append-only and linked by SHA-256 hashes. The chain check runs on the backend
          each time this page refreshes. This view shows at most the newest 200 records.
        </p>
      </article>
    </div>
  );
}
