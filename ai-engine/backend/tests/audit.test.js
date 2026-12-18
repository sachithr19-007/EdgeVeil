import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import request from "supertest";

import { loadConfig } from "../src/config.js";
import { createApp } from "../src/app.js";
import { loadMqttConfig } from "../src/mqtt/config.js";
import { MqttService } from "../src/mqtt/service.js";
import { PythonBridge } from "../src/pythonBridge.js";
import {
  AuditService,
  SensitiveDataError,
  GENESIS_HASH,
} from "../src/audit/index.js";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function cleanupDir(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
}

function makeAudit(dir, name = "audit.db") {
  const dbPath = path.join(dir, name);
  return { dbPath, audit: new AuditService(dbPath) };
}

test("audit record creation and retrieval", () => {
  const dir = makeTempDir("audit-create-");
  const { dbPath, audit } = makeAudit(dir);
  try {
    const id = audit.record("test_action", "event", "evt_0001", "success", {
      note: "hello",
    });
    assert.equal(typeof id, "number");
    assert.ok(id >= 1);

    const records = audit.listRecords();
    assert.equal(records.length, 1);
    assert.equal(records[0].audit_id, id);
    assert.equal(records[0].action, "test_action");
    assert.equal(records[0].entity_type, "event");
    assert.equal(records[0].entity_id, "evt_0001");
    assert.equal(records[0].status, "success");
    assert.deepEqual(records[0].metadata, { note: "hello" });
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("SHA-256 hash generation", () => {
  const dir = makeTempDir("audit-hash-");
  const { audit } = makeAudit(dir);
  try {
    audit.record("hash_action", "event", "evt_hash", "success", { value: 42 });
    const record = audit.listRecords()[0];
    assert.match(record.record_hash, /^[0-9a-f]{64}$/);
    assert.notEqual(record.record_hash, GENESIS_HASH);
    assert.equal(record.record_hash.length, 64);
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("genesis and previous-hash linkage", () => {
  const dir = makeTempDir("audit-link-");
  const { audit } = makeAudit(dir);
  try {
    const firstId = audit.record("first", "event", "evt_1", "success", { n: 1 });
    const secondId = audit.record("second", "event", "evt_2", "success", { n: 2 });
    const records = audit.listRecords();
    assert.equal(records.length, 2);
    assert.equal(records[0].audit_id, firstId);
    assert.equal(records[1].audit_id, secondId);
    assert.equal(records[0].previous_hash, GENESIS_HASH);
    assert.equal(records[1].previous_hash, records[0].record_hash);
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("genesis first-record handling", () => {
  const dir = makeTempDir("audit-genesis-");
  const { audit } = makeAudit(dir);
  try {
    audit.record("genesis_action", "privacy", "masked_image", "success", {});
    const first = audit.listRecords()[0];
    assert.equal(first.previous_hash, GENESIS_HASH);
    assert.equal(first.previous_hash, "0".repeat(64));
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("successful verification of an untampered chain", () => {
  const dir = makeTempDir("audit-verify-");
  const { audit } = makeAudit(dir);
  try {
    audit.record("a", "event", "evt_1", "success", { n: 1 });
    audit.record("b", "event", "evt_2", "success", { n: 2 });
    audit.record("c", "event", "evt_3", "success", { n: 3 });
    const result = audit.verify();
    assert.equal(result.ok, true);
    assert.equal(result.records_checked, 3);
    assert.equal(result.first_bad_audit_id, null);
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("detection of modified audit records", () => {
  const dir = makeTempDir("audit-modify-");
  const { dbPath, audit } = makeAudit(dir);
  try {
    audit.record("a", "event", "evt_1", "success", { note: "original" });
    audit.record("b", "event", "evt_2", "success", { note: "original" });
    audit.close();

    const connection = new DatabaseSync(dbPath);
    const row = connection
      .prepare("SELECT details_json FROM audit_metadata WHERE audit_id = 1")
      .get();
    const details = JSON.parse(String(row.details_json));
    details.note = "tampered";
    connection
      .prepare("UPDATE audit_metadata SET details_json = ? WHERE audit_id = ?")
      .run(JSON.stringify(details), 1);
    connection.close();

    const verifier = new AuditService(dbPath);
    try {
      const result = verifier.verify();
      assert.equal(result.ok, false);
      assert.equal(result.first_bad_audit_id, 1);
    } finally {
      verifier.close();
    }
  } finally {
    cleanupDir(dir);
  }
});

test("detection of deleted records and broken chains", () => {
  const dir = makeTempDir("audit-delete-");
  const { dbPath, audit } = makeAudit(dir);
  try {
    audit.record("a", "event", "evt_1", "success", { n: 1 });
    audit.record("b", "event", "evt_2", "success", { n: 2 });
    audit.record("c", "event", "evt_3", "success", { n: 3 });
    audit.close();

    const connection = new DatabaseSync(dbPath);
    connection.prepare("DELETE FROM audit_metadata WHERE audit_id = 2").run();
    connection.close();

    const verifier = new AuditService(dbPath);
    try {
      const result = verifier.verify();
      assert.equal(result.ok, false);
      assert.equal(result.first_bad_audit_id, 3);
    } finally {
      verifier.close();
    }
  } finally {
    cleanupDir(dir);
  }
});

test("SQLite persistence across reconnection", () => {
  const dir = makeTempDir("audit-persist-");
  const { dbPath, audit } = makeAudit(dir);
  let originalHash = "";
  try {
    const id = audit.record("persisted", "event", "evt_persist", "success", {
      note: "saved",
    });
    originalHash = audit.listRecords()[0].record_hash;
    assert.ok(id >= 1);
  } finally {
    audit.close();
  }

  const reopened = new AuditService(dbPath);
  try {
    const records = reopened.listRecords();
    assert.equal(records.length, 1);
    assert.equal(records[0].action, "persisted");
    assert.equal(records[0].record_hash, originalHash);
    assert.equal(reopened.verify().ok, true);
  } finally {
    reopened.close();
    cleanupDir(dir);
  }
});

test("concurrent audit writes and transaction safety", async () => {
  const dir = makeTempDir("audit-concurrent-");
  const dbPath = path.join(dir, "audit.db");
  const first = new AuditService(dbPath);
  const second = new AuditService(dbPath);
  try {
    const tasks = [];
    for (let i = 0; i < 20; i += 1) {
      tasks.push(
        (async () => {
          first.record("concurrent", "event", `evt_a_${i}`, "success", { i });
        })()
      );
      tasks.push(
        (async () => {
          second.record("concurrent", "event", `evt_b_${i}`, "success", { i });
        })()
      );
    }
    await Promise.all(tasks);

    const verifier = new AuditService(dbPath);
    try {
      const records = verifier.listRecords();
      const ids = new Set(records.map((record) => record.audit_id));
      assert.equal(records.length, 40);
      assert.equal(ids.size, 40);
      assert.equal(verifier.verify().ok, true);
      assert.equal(verifier.verify().records_checked, 40);
    } finally {
      verifier.close();
    }
  } finally {
    first.close();
    second.close();
    cleanupDir(dir);
  }
});

test("rejection of sensitive audit metadata", () => {
  const dir = makeTempDir("audit-sensitive-");
  const { audit } = makeAudit(dir);
  try {
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_raw", "success", {
          raw_frame: "frame-data",
        }),
      SensitiveDataError
    );
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_image", "success", {
          image: "input/frame.jpg",
        }),
      SensitiveDataError
    );
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_secret", "success", {
          password: "secret",
        }),
      SensitiveDataError
    );
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_uri", "success", {
          note: "data:image/png;base64,AAAA",
        }),
      SensitiveDataError
    );
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_binary", "success", {
          blob: Buffer.from("binary"),
        }),
      SensitiveDataError
    );
    assert.throws(
      () =>
        audit.record("bad", "event", "evt_nested", "success", {
          nested: { token: "abc" },
        }),
      SensitiveDataError
    );
    assert.throws(
      () => audit.record("bad", "event", "evt_type", "success", "not-an-object"),
      SensitiveDataError
    );
    assert.equal(audit.listRecords().length, 0);
  } finally {
    audit.close();
    cleanupDir(dir);
  }
});

test("Express API audit integration", async () => {
  const dir = makeTempDir("audit-api-");
  process.env.EDGEVEIL_DATABASE_PATH = path.join(dir, "api.db");
  process.env.EDGEVEIL_API_MAX_BODY_BYTES = "65536";
  const config = loadConfig();
  const audit = new AuditService({
    dbPath: config.dbPath,
    dbTimeoutMs: config.dbTimeoutMs,
    pythonBin: config.pythonBin,
  });
  const app = createApp(config, { auditService: audit });
  try {
    await sleep(1500);
    const payload = {
      event_id: "evt_audit_api",
      event_type: "NIGHT_TIME_PRESENCE",
      start_timestamp: "2026-01-01T23:00:00+00:00",
      end_timestamp: "2026-01-01T23:00:05+00:00",
      track_ids: [1],
      confidence: 0.7,
      evidence: ["person observed at night"],
      source_modules: ["detection"],
      zone_id: "doorstep",
      status: "confirmed",
      metadata: { face_count: 1 },
    };
    const response = await request(app)
      .post("/api/events")
      .set("Content-Type", "application/json")
      .send(payload);
    assert.equal(response.status, 201);

    const records = audit.listRecords();
    assert.ok(records.some((record) => record.action === "event_created"));
    assert.ok(
      records.some(
        (record) =>
          record.action === "api_access" &&
          record.metadata.method === "POST"
      )
    );
    assert.equal(audit.verify().ok, true);
  } finally {
    app.locals.cleanup();
    cleanupDir(dir);
  }
});

test("MQTT publish and receive audit integration", async () => {
  const dir = makeTempDir("audit-mqtt-");
  process.env.EDGEVEIL_DATABASE_PATH = path.join(dir, "mqtt.db");
  const config = loadConfig();
  const audit = new AuditService({
    dbPath: config.dbPath,
    dbTimeoutMs: config.dbTimeoutMs,
    pythonBin: config.pythonBin,
  });
  const bridge = new PythonBridge(loadConfig());
  bridge.start();
  await sleep(1500);

  class MockMqttClient {
    constructor() {
      this.connected = false;
      this.published = [];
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
    publish(topic, payload, qos) {
      this.published.push({ topic, payload, qos });
    }
    inject_message(topic, payload) {
      if (!this.connected) return false;
      const data =
        typeof payload === "string"
          ? Buffer.from(payload, "utf8")
          : Buffer.from(JSON.stringify(payload));
      if (this._onMessage) this._onMessage(topic, data);
      return true;
    }
  }

  const client = new MockMqttClient();
  const service = new MqttService(loadMqttConfig(), {
    client,
    bridge,
    auditService: audit,
  });
  try {
    await service.connect();
    const event = {
      event_id: "evt_mqtt_audit",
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
      assessment_id: "asm_mqtt_audit",
      event_id: "evt_mqtt_audit",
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
    await service.publishEvent(event, assessment);
    await service.handleMessage(
      service.topics.sensor_pir,
      Buffer.from(
        JSON.stringify({
          schema: "edgeveil.sensor.v1",
          type: "sensor_reading",
          sensor: "pir",
          active: true,
          timestamp: "2026-01-01T23:00:00Z",
        })
      )
    );

    const records = audit.listRecords();
    assert.ok(records.some((record) => record.action === "mqtt_published"));
    assert.ok(records.some((record) => record.action === "mqtt_received"));
    assert.equal(audit.verify().ok, true);
  } finally {
    service.disconnect();
    bridge.stop();
    audit.close();
    cleanupDir(dir);
  }
});
test("GET /api/audit lists newest records with chain verification", async () => {
  const dir = makeTempDir("audit-api-");
  const audit = new AuditService({ dbPath: path.join(dir, "audit.db") });
  const bridge = new PythonBridge(loadConfig());
  let app;
  try {
    audit.record("first_action", "event", "evt_a", "success", { n: 1 });
    audit.record("second_action", "config", "system_mode", "success", { n: 2 });
    app = createApp(loadConfig(), { bridge, auditService: audit });
    app.locals.auditService = audit;
    const res = await request(app).get("/api/audit?limit=5");
    assert.equal(res.status, 200);
    assert.equal(res.body.available, true);
    assert.equal(res.body.count, 2);
    assert.equal(res.body.verification.ok, true);
    assert.equal(res.body.records[0].action, "second_action");
    assert.equal(res.body.records[1].action, "first_action");

    const badLimit = await request(app).get("/api/audit?limit=0");
    assert.equal(badLimit.status, 400);
    assert.equal(badLimit.body.error.code, "invalid_query");
  } finally {
    if (app && app.locals && typeof app.locals.cleanup === "function") app.locals.cleanup();
    else bridge.stop();
    audit.close();
    cleanupDir(dir);
  }
});
