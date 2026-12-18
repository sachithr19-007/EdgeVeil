import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { DatabaseSync } from "node:sqlite";

import { AI_ENGINE_DIR } from "./config.js";

const EVENT_COLUMNS = [
  "event_id",
  "event_type",
  "start_timestamp",
  "end_timestamp",
  "track_ids_json",
  "confidence",
  "evidence_json",
  "source_modules_json",
  "zone_id",
  "status",
  "metadata_json",
  "created_at",
];

const RISK_COLUMNS = [
  "assessment_id",
  "event_id",
  "event_type",
  "risk_score",
  "risk_category",
  "base_score",
  "adjustments_json",
  "evidence_summary_json",
  "explanation",
  "assessment_timestamp",
  "confidence",
  "insufficient_evidence",
  "policy_version",
  "missing_evidence_json",
  "created_at",
];

const EVENT_TYPES = new Set([
  "PACKAGE_DELIVERED",
  "PACKAGE_REMOVED",
  "NIGHT_TIME_PRESENCE",
  "DOORSTEP_LOITERING",
  "NORMAL_VISITOR",
  "UNKNOWN_ACTIVITY",
]);

const RISK_CATEGORIES = new Set(["LOW", "MODERATE", "HIGH", "CRITICAL"]);

function parseJson(raw, label) {
  try {
    return JSON.parse(String(raw));
  } catch (error) {
    throw new Error(`Stored ${label} is not valid JSON.`);
  }
}

function cleanNumber(value) {
  const number = Math.round(Number(value) * 10000) / 10000;
  if (Number.isInteger(number)) {
    return number;
  }
  return number;
}

export function utcNowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function initializeDatabase(config) {
  fs.mkdirSync(path.dirname(config.dbPath), { recursive: true });
  const script = `from config import DatabaseConfig; from database import Database; Database(DatabaseConfig(database_path=__import__("pathlib").Path(${JSON.stringify(config.dbPath)}), busy_timeout_ms=${config.dbTimeoutMs}))`;
  const result = spawnSync(config.pythonBin, ["-c", script], {
    cwd: AI_ENGINE_DIR,
    encoding: "utf8",
  });
  if (result.status !== 0) {
    const detail = (result.stderr || result.stdout || "").trim();
    throw new Error(`Could not initialize database: ${detail}`);
  }
}

export function openDatabase(config) {
  initializeDatabase(config);
  const db = new DatabaseSync(config.dbPath, { timeout: config.dbTimeoutMs });
  db.exec("PRAGMA foreign_keys = ON");
  return db;
}

export function closeDatabase(db) {
  if (db && db.open) {
    db.close();
  }
}

export class EventStore {
  constructor(db) {
    this.db = db;
    this.insertEvent = db.prepare(
      `INSERT INTO events (${EVENT_COLUMNS.join(", ")}) VALUES (${EVENT_COLUMNS.map(() => "?").join(", ")})`
    );
    this.insertRisk = db.prepare(
      `INSERT INTO risk_assessments (${RISK_COLUMNS.join(", ")}) VALUES (${RISK_COLUMNS.map(() => "?").join(", ")})`
    );
    this.selectEvent = db.prepare("SELECT * FROM events WHERE event_id = ?");
    this.selectEvents = db.prepare("SELECT * FROM events ORDER BY rowid ASC");
    this.selectEventsByType = db.prepare(
      "SELECT * FROM events WHERE event_type = ? ORDER BY rowid ASC"
    );
    this.selectRisk = db.prepare("SELECT * FROM risk_assessments WHERE event_id = ?");
    this.selectRisks = db.prepare("SELECT * FROM risk_assessments ORDER BY rowid ASC");
    this.selectRisksByType = db.prepare(
      "SELECT * FROM risk_assessments WHERE event_type = ? ORDER BY rowid ASC"
    );
    this.selectRisksByCategory = db.prepare(
      "SELECT * FROM risk_assessments WHERE risk_category = ? ORDER BY rowid ASC"
    );
    this.selectRisksByTypeAndCategory = db.prepare(
      "SELECT * FROM risk_assessments WHERE event_type = ? AND risk_category = ? ORDER BY rowid ASC"
    );
    this.countEvents = db.prepare("SELECT COUNT(*) AS count FROM events");
    this.countRisks = db.prepare("SELECT COUNT(*) AS count FROM risk_assessments");
    this.existsEvent = db.prepare("SELECT 1 FROM events WHERE event_id = ? LIMIT 1");
  }

  eventCount() {
    return this.countEvents.get().count;
  }

  riskCount() {
    return this.countRisks.get().count;
  }

  eventExists(eventId) {
    return Boolean(this.existsEvent.get(eventId));
  }

  rowToEvent(row) {
    return {
      event_id: row.event_id,
      event_type: row.event_type,
      start_timestamp: row.start_timestamp,
      end_timestamp: row.end_timestamp,
      track_ids: parseJson(row.track_ids_json, "event track_ids"),
      confidence: cleanNumber(row.confidence),
      evidence: parseJson(row.evidence_json, "event evidence"),
      source_modules: parseJson(row.source_modules_json, "event source_modules"),
      zone_id: row.zone_id,
      status: row.status,
      metadata: parseJson(row.metadata_json, "event metadata"),
      confidence_kind: "rule_based_score_not_calibrated_probability",
    };
  }

  rowToRisk(row) {
    return {
      assessment_id: row.assessment_id,
      event_id: row.event_id,
      event_type: row.event_type,
      risk_score: cleanNumber(row.risk_score),
      risk_category: row.risk_category,
      base_score: cleanNumber(row.base_score),
      adjustments: parseJson(row.adjustments_json, "risk adjustments"),
      evidence_summary: parseJson(row.evidence_summary_json, "risk evidence_summary"),
      explanation: row.explanation,
      assessment_timestamp: row.assessment_timestamp,
      confidence:
        row.confidence === null ? null : cleanNumber(row.confidence),
      insufficient_evidence: Boolean(row.insufficient_evidence),
      policy_version: row.policy_version,
      missing_evidence: parseJson(row.missing_evidence_json, "risk missing_evidence"),
    };
  }

  listEvents(eventType) {
    const rows =
      eventType && eventType.trim() !== ""
        ? this.selectEventsByType.all(eventType)
        : this.selectEvents.all();
    return rows.map((row) => this.rowToEvent(row));
  }

  getEvent(eventId) {
    const row = this.selectEvent.get(eventId);
    return row ? this.rowToEvent(row) : null;
  }

  listRisks(eventType, riskCategory) {
    let rows;
    if (eventType && eventType.trim() !== "" && riskCategory && riskCategory.trim() !== "") {
      rows = this.selectRisksByTypeAndCategory.all(eventType, riskCategory);
    } else if (eventType && eventType.trim() !== "") {
      rows = this.selectRisksByType.all(eventType);
    } else if (riskCategory && riskCategory.trim() !== "") {
      rows = this.selectRisksByCategory.all(riskCategory);
    } else {
      rows = this.selectRisks.all();
    }
    return rows.map((row) => this.rowToRisk(row));
  }

  getRisk(eventId) {
    const row = this.selectRisk.get(eventId);
    return row ? this.rowToRisk(row) : null;
  }

  addEvent(payload, scoreResult) {
    const event = scoreResult.event;
    const assessment = scoreResult.risk_assessment;
    if (this.eventExists(event.event_id)) {
      const error = new Error(`Event ${event.event_id} already exists.`);
      error.code = "duplicate_event";
      error.status = 409;
      throw error;
    }
    try {
      this.db.exec("BEGIN IMMEDIATE");
      this.insertEvent.run(
        event.event_id,
        event.event_type,
        event.start_timestamp,
        event.end_timestamp,
        JSON.stringify(event.track_ids),
        Number(event.confidence),
        JSON.stringify(event.evidence),
        JSON.stringify(event.source_modules),
        event.zone_id,
        event.status,
        JSON.stringify(event.metadata),
        utcNowIso()
      );
      this.insertRisk.run(
        assessment.assessment_id,
        assessment.event_id,
        assessment.event_type,
        Number(assessment.risk_score),
        assessment.risk_category,
        Number(assessment.base_score),
        JSON.stringify(assessment.adjustments),
        JSON.stringify(assessment.evidence_summary),
        assessment.explanation,
        assessment.assessment_timestamp,
        assessment.confidence === null ? null : Number(assessment.confidence),
        assessment.insufficient_evidence ? 1 : 0,
        assessment.policy_version,
        JSON.stringify(assessment.missing_evidence),
        utcNowIso()
      );
      this.db.exec("COMMIT");
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      if (String(error && error.message).includes("UNIQUE constraint failed")) {
        const duplicate = new Error(`Event ${event.event_id} already exists.`);
        duplicate.code = "duplicate_event";
        duplicate.status = 409;
        throw duplicate;
      }
      const dbError = new Error("The database is unavailable or contains invalid data.");
      dbError.code = "database_error";
      dbError.status = 503;
      throw dbError;
    }
    return { event, risk_assessment: assessment };
  }

  validateEventType(value) {
    if (value === null || value === undefined || String(value).trim() === "") {
      return null;
    }
    const normalized = String(value).trim().toUpperCase();
    if (!EVENT_TYPES.has(normalized)) {
      const error = new Error(`Unknown event type ${value}.`);
      error.code = "invalid_query";
      error.status = 400;
      throw error;
    }
    return normalized;
  }

  validateRiskCategory(value) {
    if (value === null || value === undefined || String(value).trim() === "") {
      return null;
    }
    const normalized = String(value).trim().toUpperCase();
    if (!RISK_CATEGORIES.has(normalized)) {
      const error = new Error(`Unknown risk category ${value}.`);
      error.code = "invalid_query";
      error.status = 400;
      throw error;
    }
    return normalized;
  }

  _validateSettingKey(key) {
    if (typeof key !== "string" || key.trim() === "") {
      const error = new Error("Setting key must be a non-empty string.");
      error.code = "invalid_setting";
      error.status = 400;
      throw error;
    }
    if (key.trim().length > 128) {
      const error = new Error("Setting key must be 128 characters or fewer.");
      error.code = "invalid_setting";
      error.status = 400;
      throw error;
    }
    return key.trim();
  }

  _validateSettingValue(value) {
    if (typeof value !== "string") {
      const error = new Error("Setting value must be a string.");
      error.code = "invalid_setting";
      error.status = 400;
      throw error;
    }
    if (value.length > 4096) {
      const error = new Error("Setting value must be 4096 characters or fewer.");
      error.code = "invalid_setting";
      error.status = 400;
      throw error;
    }
    return value;
  }

  getSetting(key) {
    const cleanKey = this._validateSettingKey(key);
    const row = this.db.prepare("SELECT value FROM system_settings WHERE key = ?").get(cleanKey);
    return row ? row.value : null;
  }

  listSettings() {
    const rows = this.db.prepare("SELECT key, value, updated_at FROM system_settings ORDER BY key ASC").all();
    return rows.map((row) => ({
      key: row.key,
      value: row.value,
      updated_at: row.updated_at,
    }));
  }

  setSetting(key, value) {
    const cleanKey = this._validateSettingKey(key);
    const cleanValue = this._validateSettingValue(value);
    const updatedAt = utcNowIso();
    try {
      this.db.exec("BEGIN IMMEDIATE");
      this.db
        .prepare(
          "INSERT INTO system_settings (key, value, updated_at) VALUES (?, ?, ?) " +
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at"
        )
        .run(cleanKey, cleanValue, updatedAt);
      this.db.exec("COMMIT");
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      const dbError = new Error("The database is unavailable or contains invalid data.");
      dbError.code = "database_error";
      dbError.status = 503;
      throw dbError;
    }
    return { key: cleanKey, value: cleanValue, updated_at: updatedAt };
  }

  deleteSetting(key) {
    const cleanKey = this._validateSettingKey(key);
    try {
      this.db.exec("BEGIN IMMEDIATE");
      const result = this.db.prepare("DELETE FROM system_settings WHERE key = ?").run(cleanKey);
      this.db.exec("COMMIT");
      return result.changes > 0;
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      const dbError = new Error("The database is unavailable or contains invalid data.");
      dbError.code = "database_error";
      dbError.status = 503;
      throw dbError;
    }
  }
}
