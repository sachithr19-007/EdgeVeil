import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { OfflineQueue } from "../src/offline/index.js";

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function cleanupDir(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
}

function makeQueue(dir, name = "offline.db", options = {}) {
  const dbPath = path.join(dir, name);
  return { dbPath, queue: new OfflineQueue(dbPath, options) };
}

test("offline queue insertion", () => {
  const dir = makeTempDir("offline-insert-");
  const { queue } = makeQueue(dir);
  try {
    const record = queue.enqueue(
      { event_id: "evt_offline_1", event_type: "NIGHT_TIME_PRESENCE" },
      { assessment_id: "asm_1" }
    );
    assert.equal(record.status, "PENDING");
    assert.equal(record.event_id, "evt_offline_1");
    assert.equal(queue.list().length, 1);
    assert.equal(queue.listPending().length, 1);
    assert.equal(queue.stats().pending, 1);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("offline duplicate prevention", () => {
  const dir = makeTempDir("offline-duplicate-");
  const { queue } = makeQueue(dir);
  try {
    const first = queue.enqueue({ event_id: "evt_duplicate", event_type: "NORMAL_VISITOR" });
    const second = queue.enqueue({ event_id: "evt_duplicate", event_type: "NORMAL_VISITOR" });
    assert.equal(second.queue_id, first.queue_id);
    assert.equal(queue.list().length, 1);
    assert.equal(queue.stats().total, 1);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("offline event retention", () => {
  const dir = makeTempDir("offline-retention-");
  const { queue } = makeQueue(dir);
  try {
    queue.enqueue({ event_id: "evt_retained", event_type: "DOORSTEP_LOITERING" });
    const pending = queue.listPending();
    assert.equal(pending.length, 1);
    assert.equal(pending[0].status, "PENDING");
    assert.equal(pending[0].attempts, 0);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("successful retry after reconnection", async () => {
  const dir = makeTempDir("offline-retry-success-");
  const { queue } = makeQueue(dir);
  try {
    queue.enqueue({ event_id: "evt_retry_ok", event_type: "NIGHT_TIME_PRESENCE" });
    const calls = [];
    const result = await queue.retryPending(async (record) => {
      calls.push(record.event_id);
    });
    assert.equal(result.attempted, 1);
    assert.equal(result.sent, 1);
    assert.equal(result.failed, 0);
    assert.deepEqual(calls, ["evt_retry_ok"]);
    assert.equal(queue.listPending().length, 0);
    assert.equal(queue.list("SENT").length, 1);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("retry limit handling", async () => {
  const dir = makeTempDir("offline-retry-limit-");
  const { queue } = makeQueue(dir, "offline.db", { maxAttempts: 1 });
  try {
    queue.enqueue({ event_id: "evt_retry_fail", event_type: "NIGHT_TIME_PRESENCE" });
    const result = await queue.retryPending(async () => {
      throw new Error("broker unavailable");
    });
    assert.equal(result.attempted, 1);
    assert.equal(result.sent, 0);
    assert.equal(result.failed, 1);
    const record = queue.get("evt_retry_fail");
    assert.equal(record.status, "FAILED");
    assert.equal(record.attempts, 1);
    assert.match(String(record.last_error), /broker unavailable/);

    const second = await queue.retryPending(async () => {});
    assert.equal(second.attempted, 0);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("persistence across restart", () => {
  const dir = makeTempDir("offline-persist-");
  const dbPath = path.join(dir, "offline.db");
  const first = new OfflineQueue(dbPath);
  try {
    first.enqueue({ event_id: "evt_persistent", event_type: "PACKAGE_DELIVERED" });
  } finally {
    first.close();
  }

  const second = new OfflineQueue(dbPath);
  try {
    const records = second.listPending();
    assert.equal(records.length, 1);
    assert.equal(records[0].event_id, "evt_persistent");
    assert.equal(second.stats().pending, 1);
  } finally {
    second.close();
    cleanupDir(dir);
  }
});

test("failed publishing keeps a retryable pending event", async () => {
  const dir = makeTempDir("offline-failed-publish-");
  const { queue } = makeQueue(dir, "offline.db", { maxAttempts: 2 });
  try {
    queue.enqueue({ event_id: "evt_failed_publish", event_type: "UNKNOWN_ACTIVITY" });
    const result = await queue.retryPending(async () => {
      throw new Error("network timeout");
    });
    assert.equal(result.attempted, 1);
    assert.equal(result.sent, 0);
    assert.equal(result.failed, 0);
    const record = queue.get("evt_failed_publish");
    assert.equal(record.status, "PENDING");
    assert.equal(record.attempts, 1);
    assert.match(String(record.last_error), /network timeout/);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});

test("offline queue statistics", () => {
  const dir = makeTempDir("offline-stats-");
  const { queue } = makeQueue(dir);
  try {
    const first = queue.enqueue({ event_id: "evt_stats_1", event_type: "NORMAL_VISITOR" });
    queue.enqueue({ event_id: "evt_stats_2", event_type: "NORMAL_VISITOR" });
    queue.markSent(first.queue_id);

    const stats = queue.stats();
    assert.equal(stats.total, 2);
    assert.equal(stats.pending, 1);
    assert.equal(stats.sent, 1);
    assert.equal(stats.failed, 0);
    assert.equal(stats.by_status.PENDING, 1);
    assert.equal(stats.by_status.SENT, 1);
  } finally {
    queue.close();
    cleanupDir(dir);
  }
});