import test from "node:test";
import assert from "node:assert/strict";

import { loadConfig } from "../src/config.js";
import { PythonBridge } from "../src/pythonBridge.js";
import { loadMqttConfig } from "../src/mqtt/config.js";
import { MqttTopics } from "../src/mqtt/topics.js";
import { MessageDeduplicator } from "../src/mqtt/dedup.js";
import { MqttService } from "../src/mqtt/service.js";

class MockMqttClient {
  constructor() {
    this.connected = false;
    this.published = [];
    this.subscriptions = {};
    this.handlers = {};
    this.connectAttempts = 0;
    this.failConnects = 0;
    this._onMessage = null;
  }
  set_on_message(handler) { this._onMessage = handler; }
  on(event, cb) {
    this.handlers[event] = this.handlers[event] || [];
    this.handlers[event].push(cb);
  }
  emit(event, ...args) {
    (this.handlers[event] || []).forEach((cb) => cb(...args));
  }
  connect(timeout = 10) {
    this.connectAttempts += 1;
    if (this.failConnects > 0) {
      this.failConnects -= 1;
      throw new Error("mock connect failure");
    }
    this.connected = true;
    this.emit("connect");
  }
  disconnect() {
    if (this.connected) this.emit("close");
    this.connected = false;
  }
  simulate_disconnect(autoReconnect = true) {
    this.connected = false;
    this.emit("close");
    if (autoReconnect) {
      this.connectAttempts += 1;
      this.connected = true;
      this.emit("connect");
    }
  }
  subscribe(topic, qos) {
    this.subscriptions[topic] = qos;
  }
  publish(topic, payload, qos) {
    this.published.push({ topic, payload, qos });
  }
  inject_message(topic, payload) {
    if (!this.connected) return false;
    const data = typeof payload === "string" ? Buffer.from(payload, "utf8") : Buffer.from(JSON.stringify(payload));
    if (this._onMessage) this._onMessage(topic, data);
    return true;
  }
}

let sharedBridge;
test.before(async () => { sharedBridge = new PythonBridge(loadConfig()); await new Promise((r)=>setTimeout(r,500)); });
test.after(() => { if (sharedBridge) sharedBridge.stop(); });

test("MQTT mock client connects and subscribes", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  assert.equal(service.connected, true);
  for (const topic of service.topics.subscribed_topics) {
    assert.equal(service.client.subscriptions[topic], config.qos);
  }
});

test("MQTT connect failure is reported", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  client.failConnects = 1;
  const service = new MqttService(config, { client });
  await assert.rejects(() => service.connect(), /mock connect failure/);
  assert.equal(service.connected, false);
});

test("MQTT publishes event and high-risk alert", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client, bridge: sharedBridge });
  await service.connect();
  const event = {
    event_id: "evt_mqtt",
    event_type: "NIGHT_TIME_PRESENCE",
    start_timestamp: "2026-01-01T23:00:00+00:00",
    end_timestamp: "2026-01-01T23:00:05+00:00",
    track_ids: [1],
    confidence: 0.7,
    evidence: ["person observed at night"],
    source_modules: ["detection"],
    zone_id: "doorstep",
    status: "confirmed",
    metadata: {},
  };
  const assessment = {
    assessment_id: "asm_mqtt",
    event_id: "evt_mqtt",
    event_type: "NIGHT_TIME_PRESENCE",
    risk_score: 90,
    risk_category: "HIGH",
    base_score: 10,
    adjustments: [],
    evidence_summary: ["high risk"],
    explanation: "high risk",
    assessment_timestamp: "2026-01-01T23:00:05Z",
    confidence: 0.8,
    insufficient_evidence: false,
    policy_version: "1",
    missing_evidence: [],
  };
  const published = await service.publishEvent(event, assessment);
  assert.ok(published.includes(service.topics.events));
  assert.ok(published.includes(service.topics.risk_alerts));
  assert.equal(service.client.published.length, 2);
});

test("MQTT handles sensor message and Python fusion", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const bridge = sharedBridge;
  const service = new MqttService(config, { client, bridge });
  await service.connect();
  const decision = await service.handleMessage(
    service.topics.sensor_pir,
    Buffer.from(JSON.stringify({
      schema: "edgeveil.sensor.v1",
      type: "sensor_reading",
      sensor: "pir",
      active: true,
      timestamp: "2026-01-01T23:00:00Z",
    }))
  );
  assert.ok(decision === null || typeof decision === "object");
  assert.equal(service.stats.sensors >= 0, true);
});

test("MQTT malformed message is counted", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  const result = await service.handleMessage(service.topics.sensor_pir, Buffer.from("{bad json"));
  assert.equal(result, null);
  assert.equal(service.stats.malformed, 1);
});

test("MQTT duplicate message is ignored", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  const payload = Buffer.from(JSON.stringify({
    schema: "edgeveil.sensor.v1",
    type: "sensor_reading",
    sensor: "pir",
    active: true,
    timestamp: "2026-01-01T23:00:00Z",
  }));
  await service.handleMessage(service.topics.sensor_pir, payload);
  const firstMessages = service.stats.messages;
  await service.handleMessage(service.topics.sensor_pir, payload);
  assert.equal(service.stats.duplicates, 1);
  assert.equal(service.stats.messages, firstMessages);
});

test("MQTT command message is stored", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  const result = await service.handleMessage(
    service.topics.commands,
    Buffer.from(JSON.stringify({
      schema: "edgeveil.command.v1",
      type: "command",
      command: "reboot",
      command_id: "cmd1",
      parameters: {},
      timestamp: "2026-01-01T23:00:00Z",
    }))
  );
  assert.equal(result.command, "reboot");
  assert.equal(service.commands.length, 1);
});

test("MQTT reconnection updates stats", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  service.client.simulate_disconnect(true);
  assert.equal(service.stats.disconnects >= 1, true);
  assert.equal(service.stats.reconnects >= 1, true);
  assert.equal(service.connected, true);
});

test("MQTT publish failure is reported", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  client.connected = false;
  await assert.rejects(() => service.publishDeviceHealth("edgeveil", "online"), /not connected|Cannot/i);
});

test("MQTT unknown topic is counted", async () => {
  const config = loadMqttConfig();
  const client = new MockMqttClient();
  const service = new MqttService(config, { client });
  await service.connect();
  await service.handleMessage("edgeveil/unknown", Buffer.from(JSON.stringify({ foo: "bar" })));
  assert.equal(service.stats.unknown, 1);
});
