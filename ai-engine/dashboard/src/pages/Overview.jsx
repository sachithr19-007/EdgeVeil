import ActivityChart from "../components/ActivityChart";
import { EmptyState, RiskBadge, StatusChip } from "../components/Badges";
import {
  AlertsIcon,
  CameraIcon,
  DeviceIcon,
  EventsIcon,
  PirIcon,
  RelayIcon,
  ServerIcon,
  WifiIcon,
} from "../components/Icons";
import {
  EVENT_TYPES,
  RISK_CATEGORIES,
  formatRelative,
  formatTime,
  riskLabel,
  riskTone,
  scoreText,
  sensorLabel,
  sensorTone,
} from "../lib/format";

const DAY_MS = 24 * 3600 * 1000;

function signalText(ok, okLabel = "connected", badLabel = "disconnected") {
  return ok ? okLabel : badLabel;
}

export default function Overview({
  health,
  events,
  risksByEvent,
  latestRisk,
  mqtt,
  risks,
  nowMs,
  filters,
  setFilters,
  onNavigate,
  relayStates,
}) {
  const backendOk = Boolean(health && health.status === "ok");
  const mqttConnected = Boolean(mqtt && mqtt.connected);
  const sensorStatus = mqtt && mqtt.sensors ? mqtt.sensors : { pir: null, mmwave: null, mode: null };
  const sensorMode = sensorStatus.mode || null;
  const devices = mqtt && Array.isArray(mqtt.devices) ? mqtt.devices : [];
  const primaryDevice = devices.length ? devices[0] : null;
  const pirEntry = sensorStatus.pir;
  const pirTone = sensorTone(pirEntry);
  const mmwaveLabel =
    sensorMode === "PIR_ONLY" && !sensorStatus.mmwave
      ? "not present (PIR_ONLY)"
      : sensorLabel(sensorStatus.mmwave);

  const totalEvents = health && Number.isFinite(Number(health.event_count))
    ? Number(health.event_count)
    : events.length;

  const last24h = events.filter((event) => {
    const time = Date.parse(event?.start_timestamp || "");
    return Number.isFinite(time) && time <= nowMs && time >= nowMs - DAY_MS;
  }).length;
  const prev24h = events.filter((event) => {
    const time = Date.parse(event?.start_timestamp || "");
    return Number.isFinite(time) && time < nowMs - DAY_MS && time >= nowMs - 2 * DAY_MS;
  }).length;
  const delta = last24h - prev24h;
  let deltaText = "No events recorded yet.";
  if (events.length > 0) {
    if (delta > 0) deltaText = `+${delta} vs previous 24h`;
    else if (delta < 0) deltaText = `${delta} vs previous 24h`;
    else deltaText = "No change vs previous 24h";
  }

  const recentEvents = [...events]
    .filter((event) => {
      if (filters.eventType && event.event_type !== filters.eventType) return false;
      if (filters.riskCategory) {
        const risk = risksByEvent[event.event_id];
        if (!risk || risk.risk_category !== filters.riskCategory) return false;
      }
      return true;
    })
    .sort((a, b) => (Date.parse(b.start_timestamp) || 0) - (Date.parse(a.start_timestamp) || 0))
    .slice(0, 8);

  const hasRisk = Boolean(latestRisk);
  const riskScore = hasRisk ? scoreText(latestRisk.risk_score) : null;
  const riskWidth = hasRisk ? Math.min(100, Math.max(0, Number(latestRisk.risk_score) || 0)) : 0;

  return (
    <div className="page-stack">
      <section className="stat-grid" aria-label="Summary">
        <article className="card stat-card">
          <div className="stat-head">
            <span className="stat-label">Total Events</span>
            <span className="stat-icon">
              <EventsIcon size={18} />
            </span>
          </div>
          <div className="stat-value">{totalEvents}</div>
          <div className="stat-foot">
            <span className="stat-delta">{deltaText}</span>
            <span className="muted">{last24h} in last 24h</span>
          </div>
        </article>

        <article className="card stat-card">
          <div className="stat-head">
            <span className="stat-label">Security Risk</span>
            <span className="stat-icon">
              <AlertsIcon size={18} />
            </span>
          </div>
          {hasRisk ? (
            <>
              <div className="risk-headline">
                <div className="stat-value">{riskScore}</div>
                <span className={`badge ${riskTone(latestRisk.risk_category)}`}>
                  {riskLabel(latestRisk.risk_category)}
                </span>
              </div>
              <div className="risk-meter" aria-hidden="true">
                <span
                  className={`risk-meter-fill ${riskTone(latestRisk.risk_category)}`}
                  style={{ width: `${riskWidth}%` }}
                />
              </div>
              <p className="risk-explanation">{latestRisk.explanation}</p>
              <span className="risk-score-line">Score: {riskScore}/100</span>
            </>
          ) : (
            <EmptyState title="No risk assessments yet" text="Scores appear after the AI engine classifies an event." />
          )}
        </article>

        <article className="card stat-card">
          <div className="stat-head">
            <span className="stat-label">System Status</span>
            <span className="stat-icon">
              <ServerIcon size={18} />
            </span>
          </div>
          <ul className="mini-status-list">
            <li>
              <span className="status-key">
                <ServerIcon size={15} /> Backend
              </span>
              <span className={`status-text ${backendOk ? "mint-text" : "coral-text"}`}>
                Backend: {backendOk ? "connected" : "offline"}
              </span>
            </li>
            <li>
              <span className="status-key">
                <WifiIcon size={15} /> MQTT
              </span>
              <span className={`status-text ${mqttConnected ? "mint-text" : "coral-text"}`}>
                {signalText(mqttConnected)}
              </span>
            </li>
            <li>
              <span className="status-key">
                <PirIcon size={15} /> PIR sensor
              </span>
              <span className={`status-text ${pirTone === "coral" ? "coral-text" : pirTone === "mint" ? "mint-text" : "muted"}`}>
                {sensorLabel(pirEntry)}
              </span>
            </li>
            <li>
              <span className="status-key">
                <CameraIcon size={15} /> Camera
              </span>
              <span className="status-text muted">Not connected</span>
            </li>
          </ul>
        </article>
      </section>

      <ActivityChart events={events} nowMs={nowMs} />

      <section className="bottom-grid">
        <article className="card activity-card">
          <div className="panel-head">
            <div>
              <h2>Live Security Activity</h2>
              <p className="panel-sub">Most recent classified events</p>
            </div>
            <button className="ghost-button" onClick={() => onNavigate("events")}>
              View all
            </button>
          </div>

          <div className="filters">
            <select
              aria-label="Filter by event type"
              value={filters.eventType}
              onChange={(event) => setFilters((current) => ({ ...current, eventType: event.target.value }))}
            >
              <option value="">All event types</option>
              {EVENT_TYPES.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter by risk category"
              value={filters.riskCategory}
              onChange={(event) => setFilters((current) => ({ ...current, riskCategory: event.target.value }))}
            >
              <option value="">All risk categories</option>
              {RISK_CATEGORIES.map((category) => (
                <option key={category} value={category}>
                  {category}
                </option>
              ))}
            </select>
          </div>

          {events.length === 0 ? (
            <EmptyState title="No events yet" text="New detections from the backend will appear here." />
          ) : recentEvents.length === 0 ? (
            <EmptyState title="No matching events" text="Change the filters to see more activity." />
          ) : (
            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Event</th>
                    <th>Time</th>
                    <th>Risk</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {recentEvents.map((event) => {
                    const risk = risksByEvent[event.event_id];
                    return (
                      <tr key={event.event_id}>
                        <td className="cell-strong">{event.event_type}</td>
                        <td className="cell-muted">
                          {formatTime(event.start_timestamp)}
                          <span className="cell-sub">{formatRelative(event.start_timestamp, nowMs)}</span>
                        </td>
                        <td>
                          <RiskBadge risk={risk} />
                        </td>
                        <td>
                          <StatusChip status={event.status} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </article>

        <article className="card device-card">
          <div className="panel-head">
            <div>
              <h2>Device &amp; Sensor Status</h2>
              <p className="panel-sub">Live hardware and connection state</p>
            </div>
            <button className="ghost-button" onClick={() => onNavigate("devices")}>
              Details
            </button>
          </div>

          <ul className="status-list">
            <li>
              <span className="status-key">
                <PirIcon size={16} /> PIR Motion
              </span>
              <span className={`status-value ${pirTone === "coral" ? "coral-text" : pirTone === "mint" ? "mint-text" : "muted"}`}>
                PIR: {sensorLabel(pirEntry)}
              </span>
            </li>
            <li>
              <span className="status-key">Sensor mode</span>
              <span className="status-value">Sensor mode: {sensorMode || "unknown"}</span>
            </li>
            <li>
              <span className="status-key">mmWave</span>
              <span className={`status-value ${sensorMode === "PIR_ONLY" ? "muted" : ""}`}>
                mmWave: {mmwaveLabel}
              </span>
            </li>
            <li>
              <span className="status-key">
                <DeviceIcon size={16} /> Heartbeat
              </span>
              <span
                className={`status-value ${
                  primaryDevice ? (primaryDevice.online ? "mint-text" : "coral-text") : "muted"
                }`}
              >
                {primaryDevice
                  ? `Device: ${primaryDevice.device_id} ${primaryDevice.online ? "online" : "offline"}`
                  : "Device: none reported"}
              </span>
            </li>
            <li>
              <span className="status-key">
                <RelayIcon size={16} /> Relay 1
              </span>
              <span className="status-value muted">
                {relayStates?.[1] ? `Last command: ON` : "No feedback"}
              </span>
            </li>
            <li>
              <span className="status-key">
                <RelayIcon size={16} /> Relay 2
              </span>
              <span className="status-value muted">
                {relayStates?.[2] ? `Last command: ON` : "No feedback"}
              </span>
            </li>
            <li>
              <span className="status-key">
                <CameraIcon size={16} /> Camera
              </span>
              <span className="status-value muted">Not connected</span>
            </li>
            <li>
              <span className="status-key">
                <WifiIcon size={16} /> MQTT
              </span>
              <span className={`status-value ${mqttConnected ? "mint-text" : "coral-text"}`}>
                {mqttConnected ? "Connected" : "Disconnected"}
              </span>
            </li>
            <li>
              <span className="status-key">
                <ServerIcon size={16} /> Backend
              </span>
              <span className={`status-value ${backendOk ? "mint-text" : "coral-text"}`}>
                {backendOk ? "Connected" : "Offline"}
              </span>
            </li>
          </ul>

          {primaryDevice && (
            <p className="device-foot">
              Last heartbeat:{" "}
              {formatRelative(primaryDevice.last_seen || primaryDevice.timestamp, nowMs)}
              <span className="muted"> · {risks.length} risk assessments stored</span>
            </p>
          )}
        </article>
      </section>
    </div>
  );
}
