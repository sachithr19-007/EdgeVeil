import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

import { AI_ENGINE_DIR, resolvePythonBin } from "../config.js";
import { initializeDatabase, utcNowIso } from "../db.js";
import { MetadataValidationError, validateEventPayload } from "./validation.js";
import {
  GENESIS_HASH,
  AuditRecord,
  AuditVerificationResult,
  fromStorage,
  sanitizeAuditMetadata,
  computeRecordHash,
  verifyChain,
} from "./models.js";

const STORE_SENSITIVE_AUDIT_KEYS = new Set([
  "password",
  "passwd",
  "secret",
  "token",
  "access_token",
  "refresh_token",
  "api_key",
  "apikey",
  "authorization",
  "auth",
  "cookie",
  "session",
  "session_id",
  "private_key",
  "client_secret",
  "credential",
  "credentials",
]);

export class AuditError extends Error {
  constructor(message, code = "audit_error") {
    super(message);
    this.name = "AuditError";
    this.code = code;
    this.status = 500;
  }
}

export class PrivacyAuditError extends AuditError {
  constructor(message, code = "audit_error") {
    super(message, code);
    this.name = "PrivacyAuditError";
  }
}

export class SensitiveDataError extends PrivacyAuditError {
  constructor(message) {
    super(message, "sensitive_data");
    this.name = "SensitiveDataError";
    this.status = 400;
  }
}

function normalizeArgs(dbOrOptions, options) {
  if (typeof dbOrOptions === "string") {
    return { dbPath: dbOrOptions, ...(options || {}) };
  }
  if (dbOrOptions && typeof dbOrOptions.prepare === "function") {
    return { db: dbOrOptions, ...(options || {}) };
  }
  return { ...(dbOrOptions || {}), ...(options || {}) };
}

function resolveDbPath(opts) {
  if (opts.dbPath) return opts.dbPath;
  if (opts.db_path) return opts.db_path;
  if (opts.path) return opts.path;
  if (opts.databasePath) return opts.databasePath;
  if (process.env.EDGEVEIL_DATABASE_PATH) {
    const value = process.env.EDGEVEIL_DATABASE_PATH;
    return path.isAbsolute(value) ? value : path.resolve(AI_ENGINE_DIR, value);
  }
  return path.join(AI_ENGINE_DIR, "data", "edgeveil.db");
}

function resolveTimeout(opts) {
  const raw = opts.dbTimeoutMs ?? opts.db_timeout_ms ?? opts.timeoutMs ?? 5000;
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value : 5000;
}

function parseJson(raw, label) {
  try {
    return JSON.parse(String(raw));
  } catch (error) {
    throw new AuditError(`Stored ${label} is not valid JSON.`, "database_error");
  }
}

export class AuditService {
  constructor(dbOrOptions = {}, options = {}) {
    const opts = normalizeArgs(dbOrOptions, options);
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
    this.dbPath = opts.dbPath || opts.db_path || opts.path || opts.databasePath || null;
    this.insertAudit = this.db.prepare(
      "INSERT INTO audit_metadata (action, entity_type, entity_id, timestamp, details_json) VALUES (?, ?, ?, ?, ?)"
    );
    this.closed = false;
  }

  close() {
    if (this.closed) {
      return;
    }
    this.closed = true;
    if (this.ownsDb && this.db && this.db.open) {
      this.db.close();
    }
  }

  _ensureOpen() {
    if (this.closed) {
      throw new AuditError("Audit service is closed.", "audit_error");
    }
  }

  _lastAuditHash() {
    const row = this.db
      .prepare("SELECT details_json FROM audit_metadata ORDER BY audit_id DESC LIMIT 1")
      .get();
    if (!row) {
      return GENESIS_HASH;
    }
    try {
      const details = parseJson(row.details_json, "audit details");
      if (!details || typeof details !== "object" || Array.isArray(details)) {
        return "";
      }
      return String(details._hash || details.record_hash || "");
    } catch {
      return "";
    }
  }

  _sanitizeAuditDetails(details) {
    const cleaned = {};
    for (const [rawKey, value] of Object.entries(details || {})) {
      if (typeof rawKey !== "string" || rawKey.trim() === "") {
        throw new MetadataValidationError("Audit detail keys must be non-empty strings.");
      }
      const key = rawKey.trim();
      const lowered = key.toLowerCase();
      if (STORE_SENSITIVE_AUDIT_KEYS.has(lowered) || lowered.startsWith("raw_")) {
        throw new MetadataValidationError(`Audit detail key ${rawKey} is sensitive and must not be logged.`);
      }
      if (typeof value === "string" && value.trim().toLowerCase().startsWith("data:")) {
        throw new MetadataValidationError("Audit details must not contain data URIs.");
      }
      if (
        value instanceof ArrayBuffer ||
        (typeof ArrayBuffer !== "undefined" && ArrayBuffer.isView && ArrayBuffer.isView(value))
      ) {
        throw new MetadataValidationError("Audit details must not contain binary data.");
      }
      cleaned[key] = value;
    }
    delete cleaned._hash;
    delete cleaned._previous_hash;
    return cleaned;
  }

  _validateStrings(action, entityType, entityId, status) {
    if (typeof action !== "string" || action.trim() === "") {
      throw new PrivacyAuditError("action must be a non-empty string.");
    }
    if (typeof entityType !== "string" || entityType.trim() === "") {
      throw new PrivacyAuditError("entity_type must be a non-empty string.");
    }
    if (typeof entityId !== "string" || entityId.trim() === "") {
      throw new PrivacyAuditError("entity_id must be a non-empty string.");
    }
    if (typeof status !== "string" || status.trim() === "") {
      throw new PrivacyAuditError("status must be a non-empty string.");
    }
  }

  record(action, entityType, entityId, status = "success", metadata = {}) {
    this._ensureOpen();
    if (action && typeof action === "object" && !Array.isArray(action)) {
      const input = action;
      action = input.action;
      entityType = input.entity_type ?? input.entityType ?? entityType;
      entityId = input.entity_id ?? input.entityId ?? entityId;
      status = input.status ?? status;
      metadata = input.metadata ?? input.details ?? metadata;
    }
    let auditStatus = status;
    let auditMetadata = metadata;
    if (
      status !== null &&
      typeof status === "object" &&
      !Array.isArray(status) &&
      (metadata === undefined || metadata === null)
    ) {
      auditMetadata = status;
      auditStatus = "success";
    }
    if (auditMetadata === null || auditMetadata === undefined) {
      auditMetadata = {};
    }
    this._validateStrings(action, entityType, entityId, auditStatus);

    let cleanMetadata;
    try {
      cleanMetadata = sanitizeAuditMetadata(auditMetadata);
    } catch (error) {
      throw new SensitiveDataError(error.message);
    }
    const payload = { status: auditStatus, ...cleanMetadata };

    let sanitized;
    try {
      sanitized = this._sanitizeAuditDetails(payload);
    } catch (error) {
      const sensitive = String(error && error.message || "").toLowerCase().includes("sensitive");
      if (sensitive) {
        throw new SensitiveDataError(error.message);
      }
      throw new PrivacyAuditError(error.message);
    }

    try {
      validateEventPayload(sanitized);
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      if (/sensitive/i.test(message)) {
        throw new SensitiveDataError(message);
      }
      throw new PrivacyAuditError(message);
    }

    const cleanAction = action.trim();
    const cleanEntityType = entityType.trim();
    const cleanEntityId = entityId.trim();
    const cleanStatus = auditStatus.trim();

    this.db.exec("BEGIN IMMEDIATE");
    try {
      const timestamp = utcNowIso();
      sanitized.status = sanitized.status || cleanStatus;
      const previousHash = this._lastAuditHash();
      const recordHash = computeRecordHash({
        timestamp,
        action: cleanAction,
        entity_type: cleanEntityType,
        entity_id: cleanEntityId,
        details: sanitized,
        previous_hash: previousHash,
      });
      sanitized._previous_hash = previousHash;
      sanitized._hash = recordHash;

      const cursor = this.insertAudit.run(
        cleanAction,
        cleanEntityType,
        cleanEntityId,
        timestamp,
        JSON.stringify(sanitized)
      );
      this.db.exec("COMMIT");
      return Number(cursor.lastInsertRowid);
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback errors.
      }
      throw new PrivacyAuditError(`Could not write audit record: ${error && error.message ? error.message : error}`);
    }
  }

  recordAudit(action, entityType, entityId, details = {}) {
    return this.record(action, entityType, entityId, "success", details || {});
  }

  listRecords(entityTypeOrOptions = null, entityId = null, limit = null) {
    this._ensureOpen();
    let entityType = null;
    let entityFilter = null;
    let recordLimit = limit;

    if (entityTypeOrOptions && typeof entityTypeOrOptions === "object" && !Array.isArray(entityTypeOrOptions)) {
      entityType = entityTypeOrOptions.entityType ?? entityTypeOrOptions.entity_type ?? null;
      entityFilter = entityTypeOrOptions.entityId ?? entityTypeOrOptions.entity_id ?? null;
      recordLimit = entityTypeOrOptions.limit ?? recordLimit;
    } else {
      entityType = entityTypeOrOptions;
      entityFilter = entityId;
    }

    if (recordLimit !== null && recordLimit !== undefined) {
      if (typeof recordLimit === "boolean" || !Number.isInteger(recordLimit) || recordLimit < 0) {
        throw new MetadataValidationError("limit must be a non-negative integer.");
      }
    }

    const clauses = [];
    const params = [];
    if (entityType !== null && entityType !== undefined) {
      clauses.push("entity_type = ?");
      params.push(String(entityType));
    }
    if (entityFilter !== null && entityFilter !== undefined) {
      clauses.push("entity_id = ?");
      params.push(String(entityFilter));
    }
    let sql =
      "SELECT audit_id, action, entity_type, entity_id, timestamp, details_json FROM audit_metadata";
    if (clauses.length > 0) {
      sql += ` WHERE ${clauses.join(" AND ")}`;
    }
    sql += " ORDER BY audit_id ASC";
    if (recordLimit !== null && recordLimit !== undefined) {
      sql += " LIMIT ?";
      params.push(recordLimit);
    }

    const rows = this.db.prepare(sql).all(...params);
    return rows.map((row) => {
      const converted = {
        audit_id: row.audit_id,
        action: row.action,
        entity_type: row.entity_type,
        entity_id: row.entity_id,
        timestamp: row.timestamp,
        details_json: row.details_json,
      };
      return fromStorage(converted);
    });
  }

  list_audit(...args) {
    return this.listRecords(...args);
  }

  listAudit(...args) {
    return this.listRecords(...args);
  }

  verify() {
    this._ensureOpen();
    const records = this.listRecords();
    return verifyChain(records);
  }

  // Convenience loggers
  logFaceMasking(maskedImagePath = null, facesDetected = 0, privacyStatus = "unknown", maskingMethod = "solid") {
    let entityId = "masked_image";
    if (maskedImagePath !== null && maskedImagePath !== undefined) {
      const name = path.basename(String(maskedImagePath));
      if (name) {
        entityId = name;
      }
    }
    return this.record("face_masked", "privacy", entityId, "success", {
      faces_detected: Number(facesDetected),
      privacy_status: String(privacyStatus),
      masking_method: String(maskingMethod),
    });
  }

  log_face_masking(...args) {
    return this.logFaceMasking(...args);
  }

  logPrivacyVerification(verification = null) {
    const data = verification && typeof verification === "object" ? { ...verification } : {};
    const allowed = new Set([
      "privacy_status",
      "faces_detected",
      "regions_checked",
      "regions_masked",
      "residual_faces",
      "masking_method",
      "image_width",
      "image_height",
    ]);
    const safe = {};
    for (const [key, value] of Object.entries(data)) {
      if (allowed.has(key)) {
        safe[key] = value;
      }
    }
    return this.record("privacy_verified", "privacy", "masked_image", "success", safe);
  }

  log_privacy_verification(...args) {
    return this.logPrivacyVerification(...args);
  }

  logEventCreated(eventId, eventType, riskCategory, assessmentId = "") {
    const metadata = {
      event_type: String(eventType),
      risk_category: String(riskCategory),
    };
    if (assessmentId) {
      metadata.assessment_id = String(assessmentId);
    }
    return this.record("event_created", "event", String(eventId), "success", metadata);
  }

  log_event_created(...args) {
    return this.logEventCreated(...args);
  }

  logEventDeleted(eventId) {
    return this.record("event_deleted", "event", String(eventId), "success", {});
  }

  log_event_deleted(...args) {
    return this.logEventDeleted(...args);
  }

  logRiskAssessment(assessmentId, eventId, riskCategory, riskScore) {
    return this.record("risk_assessed", "risk_assessment", String(assessmentId), "success", {
      event_id: String(eventId),
      risk_category: String(riskCategory),
      risk_score: Number(riskScore),
    });
  }

  log_risk_assessment(...args) {
    return this.logRiskAssessment(...args);
  }

  logApiAccess(method, requestPath, statusCode) {
    const code = Number(statusCode);
    return this.record("api_access", "api", String(requestPath), code < 400 ? "success" : "error", {
      method: String(method).toUpperCase(),
      status_code: code,
    });
  }

  log_api_access(...args) {
    return this.logApiAccess(...args);
  }

  logApiError(method, requestPath, statusCode, errorCode = "") {
    const metadata = {
      method: String(method).toUpperCase(),
      status_code: Number(statusCode),
    };
    if (errorCode) {
      metadata.error_code = String(errorCode);
    }
    return this.record("api_error", "api", String(requestPath), "error", metadata);
  }

  log_api_error(...args) {
    return this.logApiError(...args);
  }

  logMqttPublish(topic, messageType, status = "success", metadata = null) {
    const payload = { message_type: String(messageType) };
    if (metadata && typeof metadata === "object") {
      Object.assign(payload, sanitizeAuditMetadata(metadata));
    }
    return this.record("mqtt_published", "mqtt", String(topic), status, payload);
  }

  log_mqtt_publish(...args) {
    return this.logMqttPublish(...args);
  }

  logMqttReceive(topic, messageType, status = "success", metadata = null) {
    const payload = { message_type: String(messageType) };
    if (metadata && typeof metadata === "object") {
      Object.assign(payload, sanitizeAuditMetadata(metadata));
    }
    return this.record("mqtt_received", "mqtt", String(topic), status, payload);
  }

  log_mqtt_receive(...args) {
    return this.logMqttReceive(...args);
  }

  logConfigChange(key, status = "updated") {
    return this.record("config_changed", "config", String(key), status, {});
  }

  log_config_change(...args) {
    return this.logConfigChange(...args);
  }
}

// Aliases matching the Python AuditLogger interface.
AuditService.prototype.record_audit = AuditService.prototype.record;
AuditService.prototype.recordAudit = AuditService.prototype.record;
AuditService.prototype.list_records = AuditService.prototype.listRecords;
AuditService.prototype.verify_chain = AuditService.prototype.verify;

export { AuditService as AuditLogger, AuditService as PrivacyAuditLogger };

export default AuditService;