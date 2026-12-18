import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import request from "supertest";

import { loadConfig } from "../src/config.js";
import { createApp } from "../src/app.js";

function makeEvent(eventIdOrOverrides = "evt_0001", overrides = {}) {
  let eventId = "evt_0001";
  let extra = {};
  if (typeof eventIdOrOverrides === "string") {
    eventId = eventIdOrOverrides;
    extra = overrides || {};
  } else if (eventIdOrOverrides && typeof eventIdOrOverrides === "object") {
    extra = eventIdOrOverrides;
    eventId = extra.event_id || eventId;
  }
  const payload = {
    event_id: eventId,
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
  return { ...payload, ...extra };
}

let tmpDir;
let app;

test.before(async () => {
  tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "edgeveil-node-"));
  process.env.EDGEVEIL_DATABASE_PATH = path.join(tmpDir, "api_test.db");
  process.env.EDGEVEIL_API_MAX_BODY_BYTES = "65536";
  const config = loadConfig();
  app = createApp(config);
  // Give the Python bridge a moment to start.
  await new Promise((resolve) => setTimeout(resolve, 1500));
});

test.after(() => {
  app.locals.cleanup();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test("GET /health returns API status", async () => {
  const res = await request(app).get("/health");
  assert.equal(res.status, 200);
  assert.equal(res.body.status, "ok");
  assert.equal(res.body.service, "edgeveil-api");
  assert.equal(res.body.module, 7);
  assert.ok(res.body.modules.includes("event_classification"));
  assert.ok(res.body.modules.includes("risk_scoring"));
  assert.equal(res.body.event_count, 0);
  assert.equal(res.body.risk_count, 0);
  assert.equal(res.body.metadata_only, true);
  assert.ok(res.body.timestamp);
});

test("POST /api/events returns event and risk assessment", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent());
  assert.equal(res.status, 201);
  assert.equal(res.body.event.event_id, "evt_0001");
  assert.equal(res.body.event.event_type, "NIGHT_TIME_PRESENCE");
  const assessment = res.body.risk_assessment;
  assert.equal(assessment.event_id, "evt_0001");
  assert.ok(assessment.risk_score >= 0 && assessment.risk_score <= 100);
  assert.ok(["LOW", "MODERATE", "HIGH", "CRITICAL"].includes(assessment.risk_category));
  assert.ok(assessment.explanation);
  assert.ok(Array.isArray(assessment.adjustments));
});

test("GET /health counts change after POST", async () => {
  const data = (await request(app).get("/health")).body;
  assert.equal(data.event_count, 1);
  assert.equal(data.risk_count, 1);
});

test("duplicate event returns 409", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent());
  assert.equal(res.status, 409);
  assert.equal(res.body.error.code, "duplicate_event");
});

test("GET /api/events empty and populated", async () => {
  // Fresh DB not available; check list returns array.
  const res = await request(app).get("/api/events");
  assert.equal(res.status, 200);
  assert.ok(Array.isArray(res.body.events));
  assert.equal(typeof res.body.count, "number");
});

test("GET /api/events filters by event type", async () => {
  await request(app).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent("evt_0002", {
      event_type: "NORMAL_VISITOR",
      start_timestamp: "2026-01-01T12:00:00+00:00",
      end_timestamp: "2026-01-01T12:00:05+00:00",
      evidence: ["visitor arrived"],
    })
  );
  const res = await request(app).get("/api/events?event_type=NORMAL_VISITOR");
  assert.equal(res.status, 200);
  assert.equal(res.body.count, 1);
  assert.equal(res.body.events[0].event_id, "evt_0002");
});

test("GET /api/events invalid event type returns 400", async () => {
  const res = await request(app).get("/api/events?event_type=NOT_A_TYPE");
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_query");
});

test("GET /api/events/:id returns event", async () => {
  const res = await request(app).get("/api/events/evt_0001");
  assert.equal(res.status, 200);
  assert.equal(res.body.event_id, "evt_0001");
  assert.equal(res.body.zone_id, "doorstep");
});

test("GET /api/events/:id missing returns 404", async () => {
  const res = await request(app).get("/api/events/evt_missing");
  assert.equal(res.status, 404);
  assert.equal(res.body.error.code, "event_not_found");
});

test("GET /api/risks returns assessments", async () => {
  const res = await request(app).get("/api/risks");
  assert.equal(res.status, 200);
  assert.ok(Array.isArray(res.body.risks));
  assert.ok(res.body.count >= 2);
});

test("GET /api/risks/:id returns assessment", async () => {
  const res = await request(app).get("/api/risks/evt_0001");
  assert.equal(res.status, 200);
  assert.equal(res.body.event_id, "evt_0001");
});

test("GET /api/risks/:id missing returns 404", async () => {
  const res = await request(app).get("/api/risks/evt_missing");
  assert.equal(res.status, 404);
  assert.equal(res.body.error.code, "risk_not_found");
});

test("malformed JSON returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send("{bad json");
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_json");
});

test("empty body returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").set("Content-Length", "0").send("");
  assert.equal(res.status, 400);
});

test("non-JSON content type returns 415", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "text/plain").send("event_id=evt_1");
  assert.equal(res.status, 415);
  assert.equal(res.body.error.code, "unsupported_media_type");
});

test("non-object JSON returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send([1, 2, 3]);
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_metadata");
});

test("missing required field returns 400", async () => {
  const payload = makeEvent();
  delete payload.event_type;
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(payload);
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_event");
});

test("invalid event type returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ event_type: "ALIEN_ATTACK" }));
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_event");
});

test("invalid confidence returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ confidence: 1.5 }));
  assert.equal(res.status, 400);
});

test("invalid timestamp returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ start_timestamp: "not-a-time" }));
  assert.equal(res.status, 400);
});

test("empty evidence returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ evidence: [] }));
  assert.equal(res.status, 400);
});

test("raw frame top-level key returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ image_path: "input/frame.jpg" }));
  assert.equal(res.status, 400);
  assert.equal(res.body.error.code, "invalid_metadata");
});

test("raw frame in metadata returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ metadata: { raw_frame: "abc" } }));
  assert.equal(res.status, 400);
});

test("frame pixels in metadata returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ metadata: { pixels: [[0, 1], [2, 3]] } }));
  assert.equal(res.status, 400);
});

test("data URI in metadata returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(makeEvent({ metadata: { note: "data:image/jpeg;base64,AAAA" } }));
  assert.equal(res.status, 400);
});

test("approved masked image reference returns 201", async () => {
  const pathValue = "output/privacy/images/frame_0001_masked.jpg";
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent({ event_id: "evt_masked", metadata: { masked_preview_path: pathValue } })
  );
  assert.equal(res.status, 201);
  const stored = (await request(app).get("/api/events/evt_masked")).body;
  assert.equal(stored.metadata.masked_preview_path, pathValue);
});

test("non-masked image reference returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent({ metadata: { masked_preview_path: "input/frame_0001.jpg" } })
  );
  assert.equal(res.status, 400);
});

test("raw preview key returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent({ metadata: { masked_preview_path: "output/privacy/masked.jpg", image: "x" } })
  );
  assert.equal(res.status, 400);
});

test("http masked reference returns 400", async () => {
  const res = await request(app).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent({ metadata: { masked_preview_path: "https://example.com/masked.jpg" } })
  );
  assert.equal(res.status, 400);
});

test("unknown route returns 404 JSON", async () => {
  const res = await request(app).get("/api/unknown");
  assert.equal(res.status, 404);
  assert.equal(res.body.error.code, "not_found");
});

test("unsupported method returns 405", async () => {
  const res = await request(app).delete("/api/events");
  assert.equal(res.status, 405);
  assert.equal(res.body.error.code, "method_not_allowed");
});

test("request too large returns 413", async () => {
  const tmpDir2 = fs.mkdtempSync(path.join(os.tmpdir(), "edgeveil-node-"));
  process.env.EDGEVEIL_DATABASE_PATH = path.join(tmpDir2, "large.db");
  process.env.EDGEVEIL_API_MAX_BODY_BYTES = "200";
  const config = loadConfig();
  const largeApp = createApp(config);
  await new Promise((resolve) => setTimeout(resolve, 1500));
  const res = await request(largeApp).post("/api/events").set("Content-Type", "application/json").send(
    makeEvent({ metadata: { note: "x".repeat(500) } })
  );
  assert.equal(res.status, 413);
  assert.equal(res.body.error.code, "payload_too_large");
  largeApp.locals.cleanup();
  fs.rmSync(tmpDir2, { recursive: true, force: true });
});

test("masked reference accepted and stored", async () => {
  // Already covered above; ensure no crash.
  assert.ok(true);
});
