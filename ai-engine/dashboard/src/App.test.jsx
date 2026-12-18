import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom";
import App from "./App";

function jsonResponse(value) {
  return {
    ok: true,
    json: async () => value,
  };
}

function errorResponse() {
  return { ok: false, json: async () => ({}) };
}

const baseData = {
  health: { status: "ok", event_count: 2, risk_count: 2 },
  events: {
    events: [
      {
        event_id: "evt_1",
        event_type: "NIGHT_TIME_PRESENCE",
        start_timestamp: "2026-01-01T23:00:00Z",
        zone_id: "doorstep",
        status: "confirmed",
      },
      {
        event_id: "evt_2",
        event_type: "PACKAGE_DELIVERED",
        start_timestamp: "2026-01-01T12:00:00Z",
        zone_id: "doorstep",
        status: "confirmed",
      },
    ],
  },
  risks: {
    risks: [
      {
        event_id: "evt_2",
        risk_category: "LOW",
        risk_score: 10,
        explanation: "normal package",
      },
      {
        event_id: "evt_1",
        risk_category: "HIGH",
        risk_score: 90,
        explanation: "night presence is high risk",
      },
    ],
  },
  settings: {
    settings: [
      { key: "system_mode", value: "home" },
      { key: "monitoring_enabled", value: "true" },
    ],
  },
  mqtt: {
    connected: true,
    sensors: {
      mode: "PIR_ONLY",
      pir: { active: true, stale: false, timestamp: "2026-01-01T23:00:00Z" },
      mmwave: null,
    },
    devices: [
      { device_id: "ESP32", online: true, status: "online", last_seen: "2026-01-01T23:00:00Z" },
    ],
  },
  audit: {
    available: true,
    count: 1,
    records: [
      {
        audit_id: 1,
        timestamp: "2026-01-01T23:00:00Z",
        action: "event_created",
        entity_type: "event",
        entity_id: "evt_1",
        status: "success",
        metadata: { event_type: "NIGHT_TIME_PRESENCE", risk_category: "HIGH" },
        record_hash: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
      },
    ],
    verification: { ok: true, records_checked: 1, reason: "Audit chain verified." },
  },
};

function installFetch(overrides = {}) {
  const data = { ...baseData, ...overrides };
  global.fetch = vi.fn((url) => {
    if (String(url).endsWith("/health")) return Promise.resolve(jsonResponse(data.health));
    if (String(url).endsWith("/api/events")) return Promise.resolve(jsonResponse(data.events));
    if (String(url).endsWith("/api/risks")) return Promise.resolve(jsonResponse(data.risks));
    if (String(url).endsWith("/api/settings")) {
      if (arguments[1] && arguments[1].method === "POST") {
        return Promise.resolve(jsonResponse({ key: "system_mode", value: "away", updated_at: "now" }));
      }
      return Promise.resolve(jsonResponse(data.settings));
    }
    if (String(url).endsWith("/api/mqtt/status")) return Promise.resolve(jsonResponse(data.mqtt));
    if (String(url).endsWith("/api/commands")) return Promise.resolve(jsonResponse({ success: true, result: "topic" }));
    if (String(url).includes("/api/audit")) return Promise.resolve(jsonResponse(data.audit));
    return Promise.resolve(errorResponse());
  });
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("EdgeVeil dashboard", () => {
  it("shows the loading state first", () => {
    global.fetch = vi.fn(() => new Promise(() => {}));
    render(<App />);
    expect(screen.getByText("Loading...")).toBeInTheDocument();
  });

  it("shows backend connection, events and risk data", async () => {
    installFetch();
    render(<App />);
    expect(await screen.findByText(/Backend: connected/i)).toBeInTheDocument();
    expect(screen.getAllByText("NIGHT_TIME_PRESENCE").length).toBeGreaterThan(0);
    expect(screen.getByText(/Score: 90\/100/)).toBeInTheDocument();
    expect(screen.getByText(/PIR: active/i)).toBeInTheDocument();
  });

  it("filters event history by event type and risk category", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    const typeSelect = screen.getByDisplayValue("All event types");
    const riskSelect = screen.getByDisplayValue("All risk categories");
    fireEvent.change(typeSelect, { target: { value: "NIGHT_TIME_PRESENCE" } });
    fireEvent.change(riskSelect, { target: { value: "HIGH" } });

    expect(screen.getByRole("cell", { name: "NIGHT_TIME_PRESENCE" })).toBeInTheDocument();
    expect(screen.queryByRole("cell", { name: "PACKAGE_DELIVERED" })).not.toBeInTheDocument();
  });

  it("sends system control updates", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    fireEvent.click(screen.getByRole("button", { name: /Away/i }));
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        "/api/settings",
        expect.objectContaining({ method: "POST" })
      );
    });
  });

  it("shows live PIR_ONLY sensor and heartbeat status", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);
    expect(screen.getByText("Sensor mode: PIR_ONLY")).toBeInTheDocument();
    expect(screen.getByText("PIR: active")).toBeInTheDocument();
    expect(screen.getByText("mmWave: not present (PIR_ONLY)")).toBeInTheDocument();
    expect(screen.getByText(/Device: ESP32 online/i)).toBeInTheDocument();
  });

  it("does not show a stale sensor reading as active", async () => {
    installFetch({
      mqtt: {
        connected: true,
        sensors: {
          mode: "PIR_ONLY",
          pir: { active: true, stale: true, timestamp: "2026-01-01T23:00:00Z" },
          mmwave: null,
        },
        devices: [{ device_id: "ESP32", online: false, status: "offline", last_seen: "2026-01-01T23:00:00Z" }],
      },
    });
    render(<App />);
    await screen.findByText(/Backend: connected/i);
    expect(screen.getByText("PIR: stale")).toBeInTheDocument();
    expect(screen.getByText(/Device: ESP32 offline/i)).toBeInTheDocument();
  });

  it("shows an error state when the backend is unavailable", async () => {
    global.fetch = vi.fn(() => Promise.resolve(errorResponse()));
    render(<App />);
    expect(await screen.findByText(/Backend request failed/i)).toBeInTheDocument();
  });
});
describe("EdgeVeil dashboard pages", () => {
  it("navigates to Live Monitoring and shows an honest disconnected camera state", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    fireEvent.click(screen.getByRole("button", { name: /Live Monitoring/i }));
    expect(screen.getByRole("heading", { name: "Live Monitoring" })).toBeInTheDocument();
    expect(screen.getByText("Camera preview unavailable")).toBeInTheDocument();
    expect(screen.getByText("Camera disconnected")).toBeInTheDocument();
    expect(screen.getByText("Metadata only")).toBeInTheDocument();
  });

  it("shows events, alerts, and audit log pages with real data", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    fireEvent.click(screen.getByRole("button", { name: /^Events$/i }));
    expect(screen.getByRole("heading", { name: "Events" })).toBeInTheDocument();
    expect(screen.getByLabelText("Sort events")).toBeInTheDocument();
    expect(screen.getAllByText("NIGHT_TIME_PRESENCE").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("button", { name: /Security Alerts/i }));
    expect(screen.getByRole("heading", { level: 1, name: "Security Alerts" })).toBeInTheDocument();
    expect(screen.getByText("night presence is high risk")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Audit Logs/i }));
    expect(await screen.findByText("event_created")).toBeInTheDocument();
    expect(screen.getByText("Chain verified")).toBeInTheDocument();
  });

  it("sends relay commands through the existing commands API", async () => {
    installFetch();
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    fireEvent.click(screen.getByRole("button", { name: /Device Status/i }));
    expect(screen.getByRole("heading", { name: "Device Status" })).toBeInTheDocument();
    expect(screen.getByText("Not connected (PIR only)")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Relay 1 ON" }));
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        "/api/commands",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({ command: "set_relay", parameters: { channel: 1, state: "on" } }),
        })
      );
    });
    expect(await screen.findByText("Command sent.")).toBeInTheDocument();
  });

  it("shows an empty state on the audit page when audit is unavailable", async () => {
    installFetch({ audit: { available: false, count: 0, records: [], verification: null } });
    render(<App />);
    await screen.findByText(/Backend: connected/i);

    fireEvent.click(screen.getByRole("button", { name: /Audit Logs/i }));
    expect(await screen.findByText("Audit service not configured")).toBeInTheDocument();
  });
});
