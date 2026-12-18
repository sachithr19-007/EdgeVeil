import crypto from "node:crypto";

export const GENESIS_HASH = "0".repeat(64);

export const SENSITIVE_KEYS = new Set([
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
  "set_cookie",
  "session",
  "session_id",
  "private_key",
  "client_secret",
  "credential",
  "credentials",
  "raw_frame",
  "raw_frames",
  "raw_image",
  "raw_video",
  "frame",
  "frames",
  "image",
  "image_path",
  "video_path",
  "pixels",
  "base64",
]);

export const HASH_FIELDS = new Set(["_hash", "_previous_hash"]);

export function utcNowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function canonicalJson(value) {
  if (value === null) {
    return "null";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new Error("Audit metadata must not contain NaN or infinity.");
    }
    return JSON.stringify(value);
  }
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  }
  if (value && typeof value === "object") {
    const keys = Object.keys(value).sort();
    return `{${keys
      .map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`)
      .join(",")}}`;
  }
  throw new Error("Audit metadata must be JSON serializable.");
}

export function sanitizeAuditMetadata(metadata = null) {
  if (metadata === null || metadata === undefined) {
    return {};
  }
  if (typeof metadata !== "object" || Array.isArray(metadata)) {
    throw new Error("Audit metadata must be a JSON object.");
  }
  const cleaned = {};
  for (const [rawKey, value] of Object.entries(metadata)) {
    if (typeof rawKey !== "string" || rawKey.trim() === "") {
      throw new Error("Audit metadata keys must be non-empty strings.");
    }
    const key = rawKey.trim();
    const lowered = key.toLowerCase();
    if (SENSITIVE_KEYS.has(lowered) || lowered.startsWith("raw_")) {
      throw new Error(`Audit metadata key ${rawKey} is sensitive and must not be logged.`);
    }
    if (typeof value === "string" && value.trim().toLowerCase().startsWith("data:")) {
      throw new Error("Audit metadata must not contain data URIs.");
    }
    if (
      value instanceof ArrayBuffer ||
      (typeof ArrayBuffer !== "undefined" && ArrayBuffer.isView && ArrayBuffer.isView(value))
    ) {
      throw new Error("Audit metadata must not contain binary data.");
    }
    if (value && typeof value === "object" && !Array.isArray(value)) {
      cleaned[key] = sanitizeAuditMetadata(value);
    } else if (Array.isArray(value)) {
      cleaned[key] = value.map((item) =>
        item && typeof item === "object" && !Array.isArray(item)
          ? sanitizeAuditMetadata(item)
          : item
      );
    } else {
      cleaned[key] = value;
    }
  }
  for (const fieldName of HASH_FIELDS) {
    delete cleaned[fieldName];
  }
  return cleaned;
}

export function computeRecordHash({ timestamp, action, entity_type, entity_id, details, previous_hash }) {
  const payload = {
    timestamp,
    action,
    entity_type,
    entity_id,
    details: sanitizeAuditMetadata(details || {}),
    previous_hash,
  };
  return crypto.createHash("sha256").update(canonicalJson(payload), "utf8").digest("hex");
}

export function recordHashMatches(timestamp, action, entity_type, entity_id, details, previous_hash, expected_hash) {
  const actual = computeRecordHash({ timestamp, action, entity_type, entity_id, details, previous_hash });
  const expected = String(expected_hash || "");
  if (actual.length !== expected.length) {
    return false;
  }
  try {
    return crypto.timingSafeEqual(Buffer.from(actual, "utf8"), Buffer.from(expected, "utf8"));
  } catch {
    return false;
  }
}

export class AuditRecord {
  constructor({ audit_id, timestamp, action, entity_type, entity_id, status = "success", metadata = {}, previous_hash = "", record_hash = "" }) {
    this.audit_id = Number(audit_id);
    this.timestamp = String(timestamp);
    this.action = String(action);
    this.entity_type = String(entity_type);
    this.entity_id = String(entity_id);
    this.status = String(status || "success");
    this.metadata = metadata && typeof metadata === "object" && !Array.isArray(metadata) ? { ...metadata } : {};
    this.previous_hash = String(previous_hash || "");
    this.record_hash = String(record_hash || "");
  }

  get has_hash() {
    return Boolean(this.record_hash);
  }

  to_dict() {
    return {
      audit_id: this.audit_id,
      timestamp: this.timestamp,
      action: this.action,
      entity_type: this.entity_type,
      entity_id: this.entity_id,
      status: this.status,
      metadata: { ...this.metadata },
      previous_hash: this.previous_hash,
      record_hash: this.record_hash,
    };
  }

  toJSON() {
    return this.to_dict();
  }
}

export class AuditVerificationResult {
  constructor({ ok, records_checked, first_bad_audit_id = null, reason = "" }) {
    this.ok = Boolean(ok);
    this.records_checked = Number(records_checked || 0);
    this.first_bad_audit_id = first_bad_audit_id === null || first_bad_audit_id === undefined ? null : Number(first_bad_audit_id);
    this.reason = String(reason || "");
  }

  to_dict() {
    return {
      ok: this.ok,
      records_checked: this.records_checked,
      first_bad_audit_id: this.first_bad_audit_id,
      reason: this.reason,
    };
  }

  toJSON() {
    return this.to_dict();
  }
}

export function fromStorage(row) {
  const rawDetails =
    row && row.details !== undefined
      ? row.details
      : row && row.details_json !== undefined
      ? row.details_json
      : "{}";
  let details = {};
  if (typeof rawDetails === "string") {
    try {
      details = JSON.parse(rawDetails);
    } catch {
      details = {};
    }
  } else if (rawDetails && typeof rawDetails === "object") {
    details = { ...rawDetails };
  }
  if (!details || typeof details !== "object" || Array.isArray(details)) {
    details = {};
  }
  const recordHash = String(details._hash || details.record_hash || "");
  const previousHash = String(details._previous_hash || details.previous_hash || "");
  const status = String(details.status || "success");
  const metadata = { ...details };
  delete metadata._hash;
  delete metadata._previous_hash;
  delete metadata.record_hash;
  delete metadata.previous_hash;
  delete metadata.status;

  return new AuditRecord({
    audit_id: row.audit_id,
    timestamp: row.timestamp,
    action: row.action,
    entity_type: row.entity_type,
    entity_id: row.entity_id,
    status,
    metadata,
    previous_hash: previousHash,
    record_hash: recordHash,
  });
}

export function verifyChain(records) {
  const ordered = Array.isArray(records) ? records : [];
  let previous = GENESIS_HASH;
  for (const record of ordered) {
    if (!record || !record.has_hash) {
      return new AuditVerificationResult({
        ok: false,
        records_checked: 0,
        first_bad_audit_id: record ? record.audit_id : null,
        reason: "Audit record has no hash.",
      });
    }
    if (record.previous_hash !== previous) {
      return new AuditVerificationResult({
        ok: false,
        records_checked: 0,
        first_bad_audit_id: record.audit_id,
        reason: "Audit chain linkage is broken.",
      });
    }
    const details = { ...record.metadata, status: record.status };
    if (
      !recordHashMatches(
        record.timestamp,
        record.action,
        record.entity_type,
        record.entity_id,
        details,
        record.previous_hash,
        record.record_hash
      )
    ) {
      return new AuditVerificationResult({
        ok: false,
        records_checked: 0,
        first_bad_audit_id: record.audit_id,
        reason: "Audit record hash does not match.",
      });
    }
    previous = record.record_hash;
  }
  return new AuditVerificationResult({
    ok: true,
    records_checked: ordered.length,
    reason: ordered.length ? "Audit chain verified." : "Empty audit chain.",
  });
}