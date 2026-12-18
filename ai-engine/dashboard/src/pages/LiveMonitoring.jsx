import { useState } from "react";
import { EmptyState } from "../components/Badges";
import {
  ActivityIcon,
  CameraIcon,
  ClockIcon,
  LockIcon,
  PirIcon,
  ShieldCheckIcon,
  SparkIcon,
} from "../components/Icons";
import {
  formatRelative,
  formatTime,
  riskLabel,
  riskTone,
  scoreText,
  sensorLabel,
} from "../lib/format";

export default function LiveMonitoring({
  health,
  events,
  latestRisk,
  mqtt,
  detectionData,
  monitoringEnabled,
  nowMs,
  onUpdateSetting,
}) {
  const [cameraConnected, setCameraConnected] = useState(false);
  const backendOk = Boolean(health && health.status === "ok");
  const sensorStatus = mqtt && mqtt.sensors ? mqtt.sensors : { pir: null, mmwave: null, mode: null };
  const pirEntry = sensorStatus.pir;
  const pirState = sensorLabel(pirEntry);
  const latestEvent = [...events].sort(
    (a, b) => (Date.parse(b.start_timestamp) || 0) - (Date.parse(a.start_timestamp) || 0)
  )[0];
  const hasRisk = Boolean(latestRisk);
  const riskScore = hasRisk ? scoreText(latestRisk.risk_score) : null;
  const riskWidth = hasRisk ? Math.min(100, Math.max(0, Number(latestRisk.risk_score) || 0)) : 0;

  return (
    <div className="page-stack">
      <section className="monitor-grid">
        <article className="card camera-card">
          <div className="panel-head">
            <div>
              <h2>Live Camera</h2>
              <p className="panel-sub">USB webcam preview · doorstep zone</p>
            </div>
            <span className={`pill ${cameraConnected ? "mint" : "coral"}`}>
              <span className={`dot ${cameraConnected ? "mint" : "coral"}`} aria-hidden="true" />
              {cameraConnected ? "Camera connected" : "Camera disconnected"}
            </span>
          </div>

          <div className="camera-stage">
            <img
              className="camera-live-feed"
              src="/api/camera/stream"
              alt="Live privacy-masked USB webcam feed"
              onLoad={() => setCameraConnected(true)}
              onError={() => setCameraConnected(false)}
            />
            {!cameraConnected && (
              <div className="camera-off">
                <span className="camera-off-icon">
                  <CameraIcon size={34} />
                </span>
                <strong>Connecting to camera...</strong>
                <p>Waiting for a verified, privacy-masked camera frame.</p>
              </div>
            )}
          </div>

          <div className="camera-meta">
            <span>
              <LockIcon size={15} /> Privacy masking: metadata-only display
            </span>
            <span>
              <ClockIcon size={15} /> Updated {formatRelative(new Date(nowMs).toISOString(), nowMs)}
            </span>
          </div>
        </article>

        <div className="monitor-side">
          <article className="card">
            <div className="panel-head">
              <div>
                <h2>Detection Status</h2>
                <p className="panel-sub">AI pipeline and sensor inputs</p>
              </div>
              <span className="stat-icon">
                <SparkIcon size={18} />
              </span>
            </div>
            <ul className="status-list">
              <li>
                <span className="status-key">
                  <ActivityIcon size={16} /> AI engine
                </span>
                <span className={`status-value ${backendOk ? "mint-text" : "coral-text"}`}>
                  {backendOk ? "Ready" : "Unavailable"}
                </span>
              </li>
              <li>
                <span className="status-key">
                  <ShieldCheckIcon size={16} /> Detection
                </span>
                <span className="status-value">
                  {latestEvent ? latestEvent.event_type : "No detections yet"}
                </span>
              </li>
              <li>
                <span className="status-key">
                  <ClockIcon size={16} /> Latest event
                </span>
                <span className="status-value">
                  {latestEvent ? formatTime(latestEvent.start_timestamp) : "—"}
                </span>
              </li>
              <li>
                <span className="status-key">
                  <PirIcon size={16} /> PIR Motion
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
                <span className="status-key">Sensor mode</span>
                <span className="status-value">{sensorStatus.mode || "unknown"}</span>
              </li>
            </ul>
          </article>

          <article className="card">
            <div className="panel-head">
              <div>
                <h2>Current Risk</h2>
                <p className="panel-sub">Latest risk assessment</p>
              </div>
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
              </>
            ) : (
              <EmptyState title="No risk assessments yet" text="A score appears after the first classified event." />
            )}
          </article>
        </div>
      </section>


      <section className="card detection-card">
        <div className="panel-head">
          <div>
            <h2>Live AI Detections</h2>
            <p className="panel-sub">Person and package detection · refreshes every 5 seconds</p>
          </div>
          <span className="pill mint">
            <span className="dot mint" />
            {detectionData?.count ?? 0} Objects
          </span>
        </div>

        {detectionData?.error ? (
          <EmptyState title="Detection service unavailable" text={detectionData.error} />
        ) : detectionData?.detections?.length ? (
          <div className="detection-list">
            {detectionData.detections.map((item, index) => (
              <div className="detection-item" key={`${item.label}-${index}`}>
                <div className="detection-item-main">
                  <strong>{item.label}</strong>
                  <span className="detection-confidence">
                    {(Number(item.confidence) * 100).toFixed(1)}% confidence
                  </span>
                </div>
                <div className="detection-coordinates">
                  Bounding box: {item.bbox.x1}, {item.bbox.y1} → {item.bbox.x2}, {item.bbox.y2}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <EmptyState title="No objects detected" text="Waiting for the next camera detection." />
        )}
      </section>

      <section className="monitor-bottom">
        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Privacy &amp; Evidence</h2>
              <p className="panel-sub">How this page handles visual data</p>
            </div>
            <span className="stat-icon">
              <LockIcon size={18} />
            </span>
          </div>
          <ul className="status-list">
            <li>
              <span className="status-key">Privacy masking</span>
              <span className="status-value mint-text">Metadata only</span>
            </li>
            <li>
              <span className="status-key">Raw frames</span>
              <span className="status-value">Never sent to the dashboard</span>
            </li>
            <li>
              <span className="status-key">Masked evidence</span>
              <span className="status-value">
                {latestEvent?.metadata?.masked_preview_path ? "Available for latest event" : "None reported"}
              </span>
            </li>
          </ul>
        </article>

        <article className="card">
          <div className="panel-head">
            <div>
              <h2>Monitoring Control</h2>
              <p className="panel-sub">Current state: {monitoringEnabled ? "enabled" : "disabled"}</p>
            </div>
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
            Controls write to the existing settings API and apply on the next sensor decision.
          </p>
        </article>
      </section>
    </div>
  );
}
