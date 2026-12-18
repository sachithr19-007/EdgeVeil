import { EmptyState } from "../components/Badges";
import { ClockIcon, SettingsIcon } from "../components/Icons";
import { formatTime } from "../lib/format";

export default function Settings({
  settingsList,
  systemMode,
  monitoringEnabled,
  onUpdateSetting,
}) {
  const mode = String(systemMode || "home").toLowerCase();
  const entries = (settingsList || []).filter((item) => !String(item.key).startsWith("offline_event:"));
  const offlineCount = (settingsList || []).length - entries.length;

  return (
    <div className="page-stack">
      <section className="two-col">
        <article className="card">
          <div className="panel-head">
            <div>
              <h2>System Mode</h2>
              <p className="panel-sub">Controls risk weighting for new events</p>
            </div>
            <span className="stat-icon">
              <SettingsIcon size={18} />
            </span>
          </div>
          <div className="option-grid">
            <div className={`option-card ${mode === "home" ? "active" : ""}`}>
              <strong>Home</strong>
              <p>Standard entryway monitoring for normal household activity.</p>
              <button
                className={`button ${mode === "home" ? "primary" : ""}`}
                onClick={() => onUpdateSetting("system_mode", "home")}
              >
                Switch to Home
              </button>
            </div>
            <div className={`option-card ${mode === "away" ? "active" : ""}`}>
              <strong>Away</strong>
              <p>Applies extra risk weight while nobody is expected at home.</p>
              <button
                className={`button ${mode === "away" ? "primary" : ""}`}
                onClick={() => onUpdateSetting("system_mode", "away")}
              >
                Switch to Away
              </button>
            </div>
          </div>
          <p className="hint-text">Current mode: {mode}</p>
        </article>

        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Monitoring</h2>
              <p className="panel-sub">Pause or resume event processing</p>
            </div>
            <span className={`pill ${monitoringEnabled ? "mint" : "coral"}`}>
              <span className={`dot ${monitoringEnabled ? "mint" : "coral"}`} aria-hidden="true" />
              {monitoringEnabled ? "Enabled" : "Disabled"}
            </span>
          </div>
          <div className="control-row">
            <button
              className={`button ${monitoringEnabled ? "primary" : ""}`}
              onClick={() => onUpdateSetting("monitoring_enabled", "true")}
            >
              Enable monitoring
            </button>
            <button
              className={`button ${!monitoringEnabled ? "danger" : ""}`}
              onClick={() => onUpdateSetting("monitoring_enabled", "false")}
            >
              Disable monitoring
            </button>
          </div>
          <p className="hint-text">
            Changes are saved through the existing settings API. Sensor mode is reported by the device as
            PIR-only and cannot be changed from the dashboard.
          </p>
        </article>
      </section>

      <article className="card">
        <div className="panel-head">
          <div>
            <h2>Stored Settings</h2>
            <p className="panel-sub">
              {entries.length} setting{entries.length === 1 ? "" : "s"} from the SQLite store
            </p>
          </div>
          <span className="stat-icon">
            <ClockIcon size={18} />
          </span>
        </div>

        {entries.length === 0 ? (
          <EmptyState title="No settings stored yet" text="System mode and monitoring settings appear once saved." />
        ) : (
          <div className="table-scroll">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Key</th>
                  <th>Value</th>
                  <th>Updated</th>
                </tr>
              </thead>
              <tbody>
                {entries.map((item) => (
                  <tr key={item.key}>
                    <td className="cell-strong">{item.key}</td>
                    <td className="cell-mono">{item.value}</td>
                    <td className="cell-muted">{formatTime(item.updated_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {offlineCount > 0 && (
          <p className="hint-text">
            {offlineCount} offline-queue entr{offlineCount === 1 ? "y is" : "ies are"} stored in settings and
            hidden from this list.
          </p>
        )}
      </article>
    </div>
  );
}
