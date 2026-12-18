import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import request from "supertest";

import { loadConfig } from "../src/config.js";
import { PythonBridge } from "../src/pythonBridge.js";
import { loadMqttConfig } from "../src/mqtt/config.js";
import { MqttService } from "../src/mqtt/service.js";
import { normalizeHeartbeatPayload, normalizeSensorPayload } from "../src/mqtt/normalize.js";
import { createApp } from "../src/app.js";

class MockMqttClient {
  constructor() {
    this.connected = false;
    this.subscriptions = {};
    this.handlers = {};
    this._onMessage = null;
  }
  set_on_message(handler) {
    this._onMessage = handler;
  }
  on(event, cb) {
    this.handlers[event] = this.handlers[event] || [];
    this.handlers[event].push(cb);
  }
  emit(event, ...args) {
    (this.handlers[event] || []).forEach((cb) => cb(...args));
  }
  connect() {
    this.connected = true;
    this.emit("connect");
  }
  disconnect() {
    if (this.connected) this.emit("close");
    this.connected = false;
  }
  subscribe(topic, qos) {
    this.subscriptions[topic] = qos;
  }
  publish() {}
  inject_message(topic, payload) {
    if (!this.connected) return false;
    const data = typeof payload === "string" ? Buffer.from(payload, "utf8") : Buffer.from(JSON.stringify(payload));
    if (this._onMessage) this._onMessage(topic, data);
    return true;
  }
}

const ACTUAL_PIR = {
  device: "ESP32",
  sensor: "HC-SR501",
  motion: true,
  pir: true,
  mode: "PIR_ONLY",
  night: false,
  rtc_available: false,
};

let bridge;

test.before(async () => {
  bridge = new PythonBridge(loadConfig());
  await new Promise((resolve) => setTimeout(resolve, 1000));
});

test.after(() => {
  if (bridge) bridge.stop();
});

test("normalizes actual ESP32 HC-SR501 payload", () => {
  const normalized = normalizeSensorPayload(ACTUAL_PIR, { now: "2026-12-17T10:00:00Z" });
  assert.equal(normalized.sensor, "pir");
  assert.equal(normalized.active, true);
  assert.equal(normalized.mode, "PIR_ONLY");
  assert.equal(normalized.device_id, "ESP32");
  assert.deepEqual(normalized.original_payload, ACTUAL_PIR);
});

test("normalizes heartbeat payload into device health format", () => {
  const normalized = normalizeHeartbeatPayload(
    { device: "ESP32", heartbeat: true, uptime_ms: 12000 },
    { topic: "edgeveil/device/heartbeat", now: "2026-12-17T10:00:00Z" }
  );
  assert.equal(normalized.type, "device_health");
  assert.equal(normalized.device_id, "ESP32");
  assert.equal(normalized.status, "online");
  assert.equal(normalized.details.source_topic, "edgeveil/device/heartbeat");
  assert.deepEqual(normalized.details.original_payload, { device: "ESP32", heartbeat: true, uptime_ms: 12000 });
});

test("MQTT service does not create a real client until connect is requested", () => {
  const service = new MqttService(loadMqttConfig());
  assert.equal(service.client, null);
  assert.equal(service.connected, false);
  service.disconnect();
});

test("MQTT config uses a process-unique default client id", () => {
  const config = loadMqttConfig();
  assert.equal(config.client_id, `edgeveil-ai-engine-${process.pid}`);
});

test("actual ESP32 PIR active and inactive messages update sensor status", async () => {
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), { client, bridge });
  await service.connect();

  await service.handleMessage(service.topics.sensor_pir, Buffer.from(JSON.stringify(ACTUAL_PIR)));
  let status = service.sensorStatus();
  assert.equal(status.mode, "PIR_ONLY");
  assert.equal(status.pir.active, true);
  assert.equal(status.pir.mode, "PIR_ONLY");
  assert.equal(status.pir.device_id, "ESP32");
  assert.equal(status.mmwave, null);
  assert.equal(service.stats.sensors, 1);

  await service.handleMessage(
    service.topics.sensor_pir,
    Buffer.from(JSON.stringify({ ...ACTUAL_PIR, motion: false, pir: false }))
  );
  status = service.sensorStatus();
  assert.equal(status.pir.active, false);
  assert.equal(service.stats.sensors, 2);
});

test("ESP32 heartbeat updates device health and stale devices go offline", async () => {
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), {
    client,
    bridge,
    device_stale_seconds: 60,
  });
  await service.connect();

  const heartbeat = {
    device: "ESP32",
    heartbeat: true,
    status: "online",
    uptime_ms: 5000,
  };
  const health = await service.handleMessage(
    service.topics.device_heartbeat,
    Buffer.from(JSON.stringify(heartbeat))
  );
  assert.equal(health.device_id, "ESP32");
  assert.equal(health.status, "online");
  assert.equal(service.stats.device_health, 1);
  assert.equal(service.lastDeviceHealth.device_id, "ESP32");

  let devices = service.deviceStatus();
  assert.equal(devices.length, 1);
  assert.equal(devices[0].online, true);
  assert.equal(devices[0].status, "online");

  const staleClient = new MockMqttClient();
  const staleService = new MqttService(loadMqttConfig(), {
    client: staleClient,
    bridge,
    device_stale_seconds: 60,
  });
  await staleService.connect();
  await staleService.handleMessage(
    staleService.topics.device_heartbeat,
    Buffer.from(JSON.stringify({ ...heartbeat, timestamp: "2020-01-01T00:00:00Z" }))
  );
  devices = staleService.deviceStatus();
  assert.equal(devices[0].online, false);
  assert.equal(devices[0].stale, true);
  assert.equal(devices[0].status, "offline");
});

test("repeated untimestamped PIR messages are not suppressed as duplicates", async () => {
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), { client, bridge });
  await service.connect();
  const payload = Buffer.from(JSON.stringify(ACTUAL_PIR));

  await service.handleMessage(service.topics.sensor_pir, payload);
  await service.handleMessage(service.topics.sensor_pir, payload);
  assert.equal(service.stats.duplicates, 0);
  assert.equal(service.stats.sensors, 2);
});

test("timestamped duplicate sensor messages are still deduplicated", async () => {
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), { client, bridge });
  await service.connect();
  const payload = Buffer.from(
    JSON.stringify({
      schema: "edgeveil.sensor.v1",
      type: "sensor_reading",
      sensor: "pir",
      active: true,
      timestamp: "2026-12-17T10:00:00Z",
    })
  );

  await service.handleMessage(service.topics.sensor_pir, payload);
  await service.handleMessage(service.topics.sensor_pir, payload);
  assert.equal(service.stats.duplicates, 1);
  assert.equal(service.stats.messages, 1);
});

test("invalid and malformed MQTT payloads are counted safely", async () => {
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), { client, bridge });
  await service.connect();

  const result = await service.handleMessage(
    service.topics.sensor_pir,
    Buffer.from(JSON.stringify({ sensor: "UNKNOWN", motion: true }))
  );
  assert.equal(result, null);
  assert.equal(service.stats.malformed, 1);
  assert.equal(service.stats.sensors, 0);

  const bad = await service.handleMessage(service.topics.device_heartbeat, Buffer.from("{bad json"));
  assert.equal(bad, null);
  assert.equal(service.stats.malformed, 2);
});

test("backend sensor status API returns live normalized PIR and device health", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "edgeveil-sensor-api-"));
  const previousDb = process.env.EDGEVEIL_DATABASE_PATH;
  process.env.EDGEVEIL_DATABASE_PATH = path.join(dir, "sensor.db");
  const config = loadConfig();
  const app = createApp(config, { bridge });
  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), { client, bridge });
  await service.connect();
  app.locals.mqttService = service;

  try {
    await service.handleMessage(service.topics.sensor_pir, Buffer.from(JSON.stringify(ACTUAL_PIR)));
    await service.handleMessage(
      service.topics.device_heartbeat,
      Buffer.from(JSON.stringify({ device: "ESP32", heartbeat: true, status: "online" }))
    );

    const res = await request(app).get("/api/mqtt/status");
    assert.equal(res.status, 200);
    assert.equal(res.body.connected, true);
    assert.equal(res.body.sensors.mode, "PIR_ONLY");
    assert.equal(res.body.sensors.pir.active, true);
    assert.equal(res.body.sensors.mmwave, null);
    assert.equal(res.body.stats.sensors, 1);
    assert.equal(res.body.stats.device_health, 1);
    assert.equal(res.body.devices.length, 1);
    assert.equal(res.body.devices[0].device_id, "ESP32");
    assert.equal(res.body.devices[0].online, true);
  } finally {
    service.disconnect();
    app.locals.cleanup();
    if (previousDb === undefined) delete process.env.EDGEVEIL_DATABASE_PATH;
    else process.env.EDGEVEIL_DATABASE_PATH = previousDb;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});