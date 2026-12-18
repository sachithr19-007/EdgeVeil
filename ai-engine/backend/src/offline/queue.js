import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

import { initializeDatabase } from "../db.js";
import { resolvePythonBin } from "../config.js";

const QUEUE_PREFIX = "offline_event:";
const ALLOWED_STATUSES = new Set(["PENDING", "SENT", "FAILED"]);

function normalizeOptions(input) {
  if (typeof input === "string") {
    return { dbPath: input };
  }
  if (input && typeof input === "object") {
    return { ...input };
  }
  return {};
}

function resolveDbPath(options) {
  if (options.dbPath) return options.dbPath;
  if (options.db_path) return options.db_path;
  if (options.path) return options.path;
  if (options.databasePath) return options.databasePath;
  if (process.env.EDGEVEIL_DATABASE_PATH) {
    const value = process.env.EDGEVEIL_DATABASE_PATH;
    return path.isAbsolute(value) ? value : path.resolve(process.cwd(), value);
  }
  return path.join(process.cwd(), "data", "edgeveil.db");
}

function resolveTimeout(options) {
  const raw = options.dbTimeoutMs ?? options.db_timeout_ms ?? options.timeoutMs ?? 5000;
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value : 5000;
}

function nowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

export class OfflineQueueError extends Error {
  constructor(message, code = "offline_queue_error") {
    super(message);
    this.name = "OfflineQueueError";
    this.code = code;
    this.status = 500;
  }
}

export class OfflineQueue {
  constructor(input = {}, options = {}) {
    const opts = normalizeOptions(input);
    Object.assign(opts, normalizeOptions(options));

    const candidateDb =
      (opts.db && typeof opts.db.prepare === "function" && opts.db) ||
      (opts.store && typeof opts.store.prepare === "function" && opts.store) ||
      (opts.store && opts.store.db && typeof opts.store.db.prepare === "function" && opts.store.db) ||
      (opts.database && typeof opts.database.prepare === "function" && opts.database);

    if (candidateDb) {
      this.db = candidateDb;
      this.ownsDb = false;
    } else {
      const dbPath = resolveDbPath(opts);
      const dbTimeoutMs = resolveTimeout(opts);
      const pythonBin = opts.pythonBin || opts.python_bin || resolvePythonBin();
      initializeDatabase({ dbPath, dbTimeoutMs, pythonBin });
      this.db = new DatabaseSync(dbPath, { timeout: dbTimeoutMs });
      this.db.exec("PRAGMA foreign_keys = ON");
      this.ownsDb = true;
    }

    const rawMax = opts.maxAttempts ?? opts.maxRetries ?? opts.retryLimit ?? opts.max_attempts ?? 3;
    const maxAttempts = Number(rawMax);
    this.maxAttempts = Number.isInteger(maxAttempts) && maxAttempts > 0 ? maxAttempts : 3;
    this.closed = false;
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    if (this.ownsDb && this.db && this.db.open) {
      this.db.close();
    }
  }

  _ensureOpen() {
    if (this.closed) {
      throw new OfflineQueueError("Offline queue is closed.");
    }
  }

  _key(queueId) {
    return `${QUEUE_PREFIX}${queueId}`;
  }

  _readAll() {
    this._ensureOpen();
    const rows = this.db
      .prepare("SELECT key, value, updated_at FROM system_settings WHERE key LIKE ?")
      .all(`${QUEUE_PREFIX}%`);
    const records = [];
    for (const row of rows) {
      try {
        const parsed = JSON.parse(String(row.value));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          records.push(parsed);
        }
      } catch {
        // Ignore corrupt rows; they do not stop queue operations.
      }
    }
    return records.sort((a, b) => String(a.created_at).localeCompare(String(b.created_at)));
  }

  _write(record) {
    this._ensureOpen();
    const key = this._key(record.queue_id);
    const value = JSON.stringify(record);
    const updatedAt = record.updated_at || nowIso();
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const existing = this.db
        .prepare("SELECT 1 FROM system_settings WHERE key = ?")
        .get(key);
      if (existing) {
        this.db
          .prepare("UPDATE system_settings SET value = ?, updated_at = ? WHERE key = ?")
          .run(value, updatedAt, key);
      } else {
        this.db
          .prepare("INSERT INTO system_settings (key, value, updated_at) VALUES (?, ?, ?)")
          .run(key, value, updatedAt);
      }
      this.db.exec("COMMIT");
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      throw new OfflineQueueError(`Could not write offline queue: ${error && error.message ? error.message : error}`);
    }
  }

  _delete(queueId) {
    this._ensureOpen();
    this.db.exec("BEGIN IMMEDIATE");
    try {
      this.db.prepare("DELETE FROM system_settings WHERE key = ?").run(this._key(queueId));
      this.db.exec("COMMIT");
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      throw new OfflineQueueError(`Could not delete offline queue entry: ${error && error.message ? error.message : error}`);
    }
  }

  _normalizePayload(eventOrPayload, assessment, options) {
    let event = eventOrPayload;
    let riskAssessment = assessment;
    let opts = options || {};

    if (eventOrPayload && typeof eventOrPayload === "object" && !Array.isArray(eventOrPayload)) {
      if (Object.prototype.hasOwnProperty.call(eventOrPayload, "event")) {
        event = eventOrPayload.event;
        if (riskAssessment === undefined) {
          riskAssessment = eventOrPayload.assessment ?? eventOrPayload.risk_assessment ?? null;
        }
        opts = { ...eventOrPayload, ...opts };
      }
    }

    const eventId =
      (event && typeof event === "object" ? event.event_id : null) ||
      (eventOrPayload && typeof eventOrPayload === "object" ? eventOrPayload.event_id : null);

    if (typeof eventId !== "string" || eventId.trim() === "") {
      throw new OfflineQueueError("event_id is required to queue an offline event.");
    }

    const maxAttemptsRaw = opts.maxAttempts ?? opts.maxRetries ?? opts.retryLimit ?? opts.max_attempts ?? this.maxAttempts;
    const maxAttempts = Number(maxAttemptsRaw);
    const maxAttemptsFinal = Number.isInteger(maxAttempts) && maxAttempts > 0 ? maxAttempts : this.maxAttempts;

    return {
      event,
      assessment: riskAssessment ?? null,
      eventId: eventId.trim(),
      maxAttempts: maxAttemptsFinal,
      reason: opts.reason || opts.status_reason || null,
    };
  }

  enqueue(eventOrPayload, assessment, options) {
    this._ensureOpen();
    const normalized = this._normalizePayload(eventOrPayload, assessment, options);
    const existing = this._readAll().find((record) => record.event_id === normalized.eventId);
    if (existing) {
      return clone(existing);
    }

    const queueId = crypto.randomUUID();
    const timestamp = nowIso();
    const record = {
      queue_id: queueId,
      event_id: normalized.eventId,
      payload: {
        event: clone(normalized.event),
        assessment: normalized.assessment === null ? null : clone(normalized.assessment),
      },
      status: "PENDING",
      attempts: 0,
      max_attempts: normalized.maxAttempts,
      created_at: timestamp,
      updated_at: timestamp,
      last_error: null,
      reason: normalized.reason,
    };

    this._write(record);
    return clone(record);
  }

  list(status) {
    const records = this._readAll();
    if (status === undefined || status === null || status === "") {
      return records.map(clone);
    }
    const wanted = String(status).toUpperCase();
    return records.filter((record) => record.status === wanted).map(clone);
  }

  listPending() {
    return this.list("PENDING");
  }

  get(id) {
    if (id === undefined || id === null || String(id).trim() === "") {
      return null;
    }
    const wanted = String(id).trim();
    const record = this._readAll().find(
      (item) => item.queue_id === wanted || item.event_id === wanted
    );
    return record ? clone(record) : null;
  }

  markSent(id) {
    const record = this.get(id);
    if (!record) return null;
    record.status = "SENT";
    record.updated_at = nowIso();
    record.last_error = null;
    this._write(record);
    return clone(record);
  }

  markFailed(id, error = null, final = true) {
    const record = this.get(id);
    if (!record) return null;
    record.attempts = Number(record.attempts || 0) + 1;
    record.last_error = error ? String(error).slice(0, 500) : record.last_error;
    record.updated_at = nowIso();
    if (final || record.attempts >= record.max_attempts) {
      record.status = "FAILED";
    } else {
      record.status = "PENDING";
    }
    this._write(record);
    return clone(record);
  }

  recordFailure(id, error = null) {
    return this.markFailed(id, error, false);
  }

  remove(id) {
    const record = this.get(id);
    if (!record) return false;
    this._delete(record.queue_id);
    return true;
  }

  clear(status) {
    this._ensureOpen();
    const records = this._readAll();
    const wanted = status ? String(status).toUpperCase() : null;
    let removed = 0;
    this.db.exec("BEGIN IMMEDIATE");
    try {
      for (const record of records) {
        if (!wanted || record.status === wanted) {
          this.db.prepare("DELETE FROM system_settings WHERE key = ?").run(this._key(record.queue_id));
          removed += 1;
        }
      }
      this.db.exec("COMMIT");
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      throw new OfflineQueueError(`Could not clear offline queue: ${error && error.message ? error.message : error}`);
    }
    return removed;
  }

  stats() {
    const records = this._readAll();
    const counts = {
      total: records.length,
      pending: 0,
      sent: 0,
      failed: 0,
      retries: 0,
    };
    for (const record of records) {
      const status = String(record.status || "").toUpperCase();
      if (status === "PENDING") counts.pending += 1;
      else if (status === "SENT") counts.sent += 1;
      else if (status === "FAILED") counts.failed += 1;
      counts.retries += Number(record.attempts || 0);
    }
    return {
      ...counts,
      by_status: {
        PENDING: counts.pending,
        SENT: counts.sent,
        FAILED: counts.failed,
      },
    };
  }

  async retryPending(publisherOrService) {
    this._ensureOpen();
    let publisher = publisherOrService;
    if (publisher === undefined) {
      publisher = this.mqttService;
    }

    const resolvePublisher = () => {
      if (typeof publisher === "function") return publisher;
      if (publisher && typeof publisher.publishEvent === "function") {
        return (record) => publisher.publishEvent(record.payload.event, record.payload.assessment);
      }
      if (publisher && typeof publisher.publish_event === "function") {
        return (record) => publisher.publish_event(record.payload.event, record.payload.assessment);
      }
      if (publisher && typeof publisher.publish === "function") {
        return (record) => publisher.publish(record);
      }
      throw new OfflineQueueError("A publisher or MQTT service is required to retry offline events.");
    };

    const publish = resolvePublisher();
    if (publisher && typeof publisher.connected === "boolean" && !publisher.connected) {
      return { attempted: 0, sent: 0, failed: 0, skipped: true };
    }

    const pending = this.list("PENDING");
    let attempted = 0;
    let sent = 0;
    let failed = 0;

    for (const record of pending) {
      attempted += 1;
      try {
        await publish(record);
        this.markSent(record.queue_id);
        sent += 1;
      } catch (error) {
        const updated = this.recordFailure(record.queue_id, error && error.message ? error.message : error);
        if (updated && updated.status === "FAILED") {
          failed += 1;
        }
      }
    }

    return { attempted, sent, failed, skipped: false };
  }

  retry(publisherOrService) {
    return this.retryPending(publisherOrService);
  }

  flush(publisherOrService) {
    return this.retryPending(publisherOrService);
  }
}

export { OfflineQueue as OfflineEventQueue, OfflineQueue as OfflineEventManager };

export default OfflineQueue;