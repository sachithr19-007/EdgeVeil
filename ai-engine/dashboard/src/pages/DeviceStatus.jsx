import { useState } from "react";
import { EmptyState } from "../components/Badges";
import {
  CameraIcon,
  DeviceIcon,
  PirIcon,
  RelayIcon,
  ServerIcon,
  WifiIcon,
} from "../components/Icons";
import { formatFullTime, formatRelative, sensorLabel } from "../lib/format";

export default function DeviceStatus({
  health,
  mqtt,
  nowMs,
  relayStates,
  onSendCommand,
  onRelayCommand,
  commandStatus,
}) {
  const [commandInput, setCommandInput] = useState("");
  const backendOk = Boolean(health && health.status === "ok");
  const mqttConnected = Boolean(mqtt && mqtt.connected);
  const sensorStatus = mqtt && mqtt.sensors ? mqtt.sensors : { pir: null, mmwave: null, mode: null };
  const pirEntry = sensorStatus.pir;
  const pirState = sensorLabel(pirEntry);
  const devices = mqtt && Array.isArray(mqtt.devices) ? mqtt.devices : [];
  const stats = mqtt && mqtt.stats ? mqtt.stats : null;
  const primaryDevice = devices[0] || null;

  async function submitCommand(event) {
    event.preventDefault();
    const text = commandInput.trim();
    if (!text) return;
    const ok = await onSendCommand(text, {});
    if (ok) setCommandInput("");
  }

  return (
    <div className="page-stack">
      <section className="conn-grid" aria-label="Connections">
        <article className="card conn-card">
          <span className="stat-icon">
            <ServerIcon size={18} />
          </span>
          <div>
            <span className="stat-label">Backend API</span>
            <strong className={backendOk ? "mint-text" : "coral-text"}>
              {backendOk ? "Connected" : "Offline"}
            </strong>
          </div>
        </article>
        <article className="card conn-card">
          <span className="stat-icon">
            <WifiIcon size={18} />
          </span>
          <div>
            <span className="stat-label">MQTT broker</span>
            <strong className={mqttConnected ? "mint-text" : "coral-text"}>
              {mqttConnected ? "Connected" : "Disconnected"}
            </strong>
          </div>
        </article>
        <article className="card conn-card">
          <span className="stat-icon">
            <DeviceIcon size={18} />
          </span>
          <div>
            <span className="stat-label">ESP32 device</span>
            <strong className={primaryDevice ? (primaryDevice.online ? "mint-text" : "coral-text") : "muted"}>
              {primaryDevice ? (primaryDevice.online ? "Online" : "Offline") : "No heartbeat"}
            </strong>
          </div>
        </article>
        <article className="card conn-card">
          <span className="stat-icon">
            <CameraIcon size={18} />
          </span>
          <div>
            <span className="stat-label">USB webcam</span>
            <strong className="muted">Not connected</strong>
          </div>
        </article>
      </section>

      {!mqttConnected && (
        <div className="notice coral">
          <WifiIcon size={16} />
          <span>
            MQTT is disconnected. Sensor readings and heartbeats will show as unavailable until the broker
            connection returns. Commands sent now may be queued by the backend.
          </span>
        </div>
      )}

      <section className="two-col">
        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Sensors</h2>
              <p className="panel-sub">PIR-only hardware configuration</p>
            </div>
          </div>
          <ul className="status-list">
            <li>
              <span className="status-key">
                <PirIcon size={16} /> PIR motion (HC-SR501)
              </span>
              <span
                className={`status-value ${
                  pirState === "active" ? "mint-text" : pirState === "stale" ? "coral-text" : "muted"
                }`}
              >
                {pirState}
              </span>
            </li>
            <li>
              <span className="status-key">Last PIR reading</span>
              <span className="status-value">
                {pirEntry?.timestamp ? formatRelative(pirEntry.timestamp, nowMs) : "—"}
              </span>
            </li>
            <li>
              <span className="status-key">Sensor mode</span>
              <span className="status-value">{sensorStatus.mode || "unknown"}</span>
            </li>
            <li>
              <span className="status-key">mmWave radar</span>
              <span className="status-value muted">Not connected (PIR only)</span>
            </li>
            <li>
              <span className="status-key">RTC module</span>
              <span className="status-value muted">Not connected</span>
            </li>
          </ul>
        </article>

        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Actuators — Relay Module</h2>
              <p className="panel-sub">Commands are published over MQTT; no relay feedback is reported</p>
            </div>
          </div>
          <div className="relay-grid">
            {[1, 2].map((channel) => (
              <div className="relay-box" key={channel}>
                <div className="relay-head">
                  <span className="status-key">
                    <RelayIcon size={16} /> Relay {channel}
                  </span>
                  <span className={`badge soft ${relayStates?.[channel] ? "mint" : "muted"}`}>
                    {relayStates?.[channel]
                      ? `Last sent: ${relayStates[channel].toUpperCase()}`
                      : "No feedback"}
                  </span>
                </div>
                <div className="control-row">
                  <button
                    className="button"
                    aria-label={`Relay ${channel} ON`}
                    onClick={() => onRelayCommand(channel, "on")}
                  >
                    ON
                  </button>
                  <button
                    className="button"
                    aria-label={`Relay ${channel} OFF`}
                    onClick={() => onRelayCommand(channel, "off")}
                  >
                    OFF
                  </button>
                </div>
              </div>
            ))}
          </div>
          <p className="hint-text">
            Relay state is shown as the last command sent from this session. The backend does not expose
            physical relay feedback, so it is not shown as confirmed.
          </p>

          <form className="command-form" onSubmit={submitCommand}>
            <label className="field-label" htmlFor="actuator-command">
              Actuator command
            </label>
            <div className="command-row">
              <input
                id="actuator-command"
                value={commandInput}
                onChange={(event) => setCommandInput(event.target.value)}
                placeholder="e.g. set_relay"
              />
              <button className="button primary" type="submit">
                Send
              </button>
            </div>
          </form>
          {commandStatus && <p className="status-line">{commandStatus}</p>}
        </article>
      </section>

      <section className="two-col">
        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Device Heartbeats</h2>
              <p className="panel-sub">Latest health reported over MQTT</p>
            </div>
          </div>
          {devices.length === 0 ? (
            <EmptyState title="No device heartbeats yet" text="Heartbeat messages on edgeveil/device/heartbeat appear here." />
          ) : (
            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Device</th>
                    <th>Status</th>
                    <th>Last seen</th>
                  </tr>
                </thead>
                <tbody>
                  {devices.map((device) => (
                    <tr key={device.device_id}>
                      <td className="cell-strong">{device.device_id}</td>
                      <td>
                        <span className={`badge soft ${device.online ? "mint" : "coral"}`}>
                          {device.online ? "online" : "offline"}
                        </span>
                      </td>
                      <td className="cell-muted">
                        {formatFullTime(device.last_seen || device.timestamp)}
                        <span className="cell-sub">
                          {formatRelative(device.last_seen || device.timestamp, nowMs)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </article>

        <article className="card">
          <div className="panel-head">
            <div>
              <h2>MQTT Activity</h2>
              <p className="panel-sub">Counters since the backend started</p>
            </div>
          </div>
          {stats ? (
            <dl className="stats-grid">
              <div>
                <dt>Messages</dt>
                <dd>{stats.messages ?? 0}</dd>
              </div>
              <div>
                <dt>Sensor readings</dt>
                <dd>{stats.sensors ?? 0}</dd>
              </div>
              <div>
                <dt>Heartbeats</dt>
                <dd>{stats.device_health ?? 0}</dd>
              </div>
              <div>
                <dt>Commands</dt>
                <dd>{stats.commands ?? 0}</dd>
              </div>
              <div>
                <dt>Duplicates</dt>
                <dd>{stats.duplicates ?? 0}</dd>
              </div>
              <div>
                <dt>Malformed</dt>
                <dd className={stats.malformed ? "coral-text" : ""}>{stats.malformed ?? 0}</dd>
              </div>
              <div>
                <dt>Publishes</dt>
                <dd>{stats.publishes ?? 0}</dd>
              </div>
              <div>
                <dt>Reconnects</dt>
                <dd>{stats.reconnects ?? 0}</dd>
              </div>
            </dl>
          ) : (
            <EmptyState title="MQTT telemetry unavailable" text="Start the backend with MQTT enabled to see counters." />
          )}
        </article>
      </section>
    </div>
  );
}
