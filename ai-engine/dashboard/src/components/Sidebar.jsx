import {
  AlertsIcon,
  AuditIcon,
  DeviceIcon,
  EventsIcon,
  LogoIcon,
  MonitoringIcon,
  OverviewIcon,
  SettingsIcon,
} from "./Icons";
import { Dot } from "./Badges";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", Icon: OverviewIcon },
  { id: "monitoring", label: "Live Monitoring", Icon: MonitoringIcon },
  { id: "events", label: "Events", Icon: EventsIcon },
  { id: "alerts", label: "Security Alerts", Icon: AlertsIcon },
  { id: "devices", label: "Device Status", Icon: DeviceIcon },
  { id: "audit", label: "Audit Logs", Icon: AuditIcon },
  { id: "settings", label: "Settings", Icon: SettingsIcon },
];

export default function Sidebar({
  page,
  onNavigate,
  backendOk,
  sensorMode,
  piStatus,
}) {
  return (
    <aside className="sidebar">
      <button className="brand" onClick={() => onNavigate("overview")} aria-label="EdgeVeil overview">
        <span className="brand-mark">
          <LogoIcon size={20} />
        </span>
        <span className="brand-text">
          <strong>EdgeVeil</strong>
          <small>Security Monitor</small>
        </span>
      </button>

      <nav className="nav" aria-label="Main navigation">
        {NAV_ITEMS.map(({ id, label, Icon }) => (
          <button
            key={id}
            className={`nav-item ${page === id ? "active" : ""}`}
            onClick={() => onNavigate(id)}
            aria-current={page === id ? "page" : undefined}
          >
            <Icon size={18} />
            <span>{label}</span>
          </button>
        ))}
      </nav>

      <div className="side-status">
        <div className="side-status-head">
          <Dot tone={backendOk ? "mint" : "coral"} />
          <span>{backendOk ? "System operational" : "System unreachable"}</span>
        </div>
        <dl>
          <div>
            <dt>Mode</dt>
            <dd className={sensorMode === "PIR_ONLY" ? "mint-text" : ""}>
              {sensorMode || "Not reported"}
            </dd>
          </div>
          <div>
            <dt>Raspberry Pi</dt>
            <dd className={piStatus === "online" ? "mint-text" : piStatus === "offline" ? "coral-text" : ""}>
              {piStatus || "Not reported"}
            </dd>
          </div>
        </dl>
      </div>
    </aside>
  );
}
