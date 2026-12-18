import { useEffect, useMemo, useState } from "react";
import "./App.css";
import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import { LogoIcon, RefreshIcon } from "./components/Icons";
import Overview from "./pages/Overview";
import LiveMonitoring from "./pages/LiveMonitoring";
import Events from "./pages/Events";
import Alerts from "./pages/Alerts";
import DeviceStatus from "./pages/DeviceStatus";
import AuditLogs from "./pages/AuditLogs";
import Settings from "./pages/Settings";
import {
  findLatestRisk,
  isAlertEvent,
  settingsToMap,
} from "./lib/format";

const API_BASE = import.meta.env.VITE_API_BASE || "";
const POLL_MS = 5000;

export default function App() {
  const [page, setPage] = useState("overview");
  const [health, setHealth] = useState(null);
  const [events, setEvents] = useState([]);
  const [risks, setRisks] = useState([]);
  const [mqtt, setMqtt] = useState(null);
  const [detectionData, setDetectionData] = useState({ count: 0, detections: [], error: null });
  const [settingsList, setSettingsList] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [filters, setFilters] = useState({ eventType: "", riskCategory: "" });
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [relayStates, setRelayStates] = useState({ 1: null, 2: null });
  const [commandStatus, setCommandStatus] = useState("");

  async function refresh() {
    try {
      const responses = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/api/events`),
        fetch(`${API_BASE}/api/risks`),
        fetch(`${API_BASE}/api/settings`),
        fetch(`${API_BASE}/api/mqtt/status`),
      ]);
      if (!responses.every((response) => response.ok)) {
        throw new Error("Backend request failed.");
      }
      const [healthData, eventsData, risksData, settingsData, mqttData] = await Promise.all(
        responses.map((response) => response.json())
      );
      setHealth(healthData);
      setEvents(Array.isArray(eventsData.events) ? eventsData.events : []);
      setRisks(Array.isArray(risksData.risks) ? risksData.risks : []);
      setSettingsList(Array.isArray(settingsData.settings) ? settingsData.settings : []);
      setMqtt(mqttData);

      try {
        const detectionResponse = await fetch(`${API_BASE}/api/detections`);
        if (!detectionResponse.ok) throw new Error("Detection service unavailable");
        setDetectionData(await detectionResponse.json());
      } catch {
        setDetectionData({ count: 0, detections: [], error: "Detection service unavailable" });
      }

      setError("");
    } catch (err) {
      setError(err && err.message ? err.message : "Could not reach backend.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, POLL_MS);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const timer = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.scrollTop = 0;
      document.body.scrollTop = 0;
    }
  }, [page]);

  const settings = useMemo(() => settingsToMap(settingsList), [settingsList]);
  const systemMode = settings.system_mode || "home";
  const monitoringEnabled = settings.monitoring_enabled !== "false";
  const risksByEvent = useMemo(
    () => Object.fromEntries(risks.map((risk) => [risk.event_id, risk])),
    [risks]
  );
  const latestRisk = useMemo(() => findLatestRisk(risks), [risks]);
  const alertCount = useMemo(
    () => events.filter((event) => isAlertEvent(event, risksByEvent[event.event_id])).length,
    [events, risksByEvent]
  );

  const backendOk = Boolean(health && health.status === "ok");
  const sensorMode = mqtt?.sensors?.mode || null;
  const devices = mqtt && Array.isArray(mqtt.devices) ? mqtt.devices : [];
  const piDevice = devices.find((device) => /raspberry|rpi|pi4|ai-engine/i.test(device.device_id || ""));
  const piStatus = piDevice ? (piDevice.online ? "online" : "offline") : "Not reported";

  async function updateSetting(key, value) {
    try {
      const response = await fetch(`${API_BASE}/api/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, value }),
      });
      if (!response.ok) throw new Error("Setting update failed.");
      await refresh();
    } catch (err) {
      setError(err && err.message ? err.message : "Setting update failed.");
    }
  }

  async function sendCommand(commandName, parameters = {}) {
    const text = typeof commandName === "string" ? commandName.trim() : "";
    if (!text) return false;
    setCommandStatus("Sending...");
    try {
      const response = await fetch(`${API_BASE}/api/commands`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command: text, parameters: parameters || {} }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setCommandStatus(`Failed: ${data?.error?.message || "command failed"}`);
        return false;
      }
      const queued = Array.isArray(data?.result) && data.result[0] === "queued";
      setCommandStatus(queued ? "MQTT disconnected. Command queued." : "Command sent.");
      return true;
    } catch (err) {
      setCommandStatus(`Failed: ${err && err.message ? err.message : "command failed"}`);
      return false;
    }
  }

  async function sendRelayCommand(channel, state) {
    const ok = await sendCommand("set_relay", { channel, state });
    if (ok) {
      setRelayStates((current) => ({ ...current, [channel]: state }));
    }
  }

  if (loading) {
    return (
      <div className="loading-screen">
        <span className="loading-mark">
          <LogoIcon size={30} />
        </span>
        <p className="loading-text">Loading...</p>
        <span className="loading-sub">Connecting to EdgeVeil backend</span>
      </div>
    );
  }

  const pageProps = {
    health,
    events,
    risks,
    risksByEvent,
    latestRisk,
    mqtt,
    detectionData,
    nowMs,
    monitoringEnabled,
    systemMode,
    onNavigate: setPage,
    onUpdateSetting: updateSetting,
  };

  let content = null;
  if (page === "monitoring") {
    content = <LiveMonitoring {...pageProps} />;
  } else if (page === "events") {
    content = <Events {...pageProps} />;
  } else if (page === "alerts") {
    content = <Alerts {...pageProps} />;
  } else if (page === "devices") {
    content = (
      <DeviceStatus
        {...pageProps}
        relayStates={relayStates}
        onSendCommand={sendCommand}
        onRelayCommand={sendRelayCommand}
        commandStatus={commandStatus}
      />
    );
  } else if (page === "audit") {
    content = <AuditLogs />;
  } else if (page === "settings") {
    content = (
      <Settings
        {...pageProps}
        settingsList={settingsList}
      />
    );
  } else {
    content = (
      <Overview
        {...pageProps}
        filters={filters}
        setFilters={setFilters}
        relayStates={relayStates}
      />
    );
  }

  return (
    <div className="app-shell">
      <Sidebar
        page={page}
        onNavigate={setPage}
        backendOk={backendOk}
        sensorMode={sensorMode}
        piStatus={piStatus}
      />
      <div className="app-main">
        <Header
          page={page}
          nowMs={nowMs}
          monitoringEnabled={monitoringEnabled}
          systemMode={systemMode}
          alertCount={alertCount}
          onNavigate={setPage}
          onUpdateSetting={updateSetting}
        />
        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button className="ghost-button" onClick={() => refresh()}>
              <RefreshIcon size={15} /> Retry
            </button>
          </div>
        )}
        <main className="page">{content}</main>
      </div>
    </div>
  );
}
