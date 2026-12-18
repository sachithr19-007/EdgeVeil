import { BellIcon } from "./Icons";
import { Dot } from "./Badges";
import { formatClock, formatDate } from "../lib/format";

const PAGE_META = {
  overview: { title: "Security Overview", subtitle: "Live entryway status and recent activity" },
  monitoring: { title: "Live Monitoring", subtitle: "Camera, detection, and sensor state" },
  events: { title: "Events", subtitle: "Complete event history with risk and evidence" },
  alerts: { title: "Security Alerts", subtitle: "High-risk detections and watch conditions" },
  devices: { title: "Device Status", subtitle: "Sensors, heartbeats, relays, and connections" },
  audit: { title: "Audit Logs", subtitle: "Tamper-evident record of system activity" },
  settings: { title: "Settings", subtitle: "System mode, monitoring, and stored settings" },
};

export default function Header({
  page,
  nowMs,
  monitoringEnabled,
  systemMode,
  alertCount,
  onNavigate,
  onUpdateSetting,
}) {
  const meta = PAGE_META[page] || PAGE_META.overview;
  const now = new Date(nowMs);
  const mode = String(systemMode || "home").toLowerCase();

  return (
    <header className="topbar">
      <div className="topbar-title">
        <h1>{meta.title}</h1>
        <p>{meta.subtitle}</p>
      </div>

      <div className="topbar-right">
        <div className="clock-block">
          <span className="clock-date">{formatDate(now)}</span>
          <span className="clock-time">{formatClock(now)}</span>
        </div>

        <div className="topbar-pills">
          <span className={`pill ${monitoringEnabled ? "mint" : "coral"}`}>
            <Dot tone={monitoringEnabled ? "mint" : "coral"} />
            {monitoringEnabled ? "Monitoring active" : "Monitoring paused"}
          </span>

          <div className="mode-switch" role="group" aria-label="System mode">
            <button
              className={mode === "home" ? "active" : ""}
              onClick={() => onUpdateSetting("system_mode", "home")}
            >
              Home
            </button>
            <button
              className={mode === "away" ? "active" : ""}
              onClick={() => onUpdateSetting("system_mode", "away")}
            >
              Away
            </button>
          </div>
        </div>

        <button
          className="icon-button"
          aria-label="Notifications"
          onClick={() => onNavigate("alerts")}
        >
          <BellIcon size={19} />
          {alertCount > 0 && <span className="notif-count">{alertCount > 99 ? "99+" : alertCount}</span>}
        </button>
      </div>
    </header>
  );
}
