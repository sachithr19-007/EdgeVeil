const PIR_ALIASES = new Set(["pir", "hc-sr501", "hc_sr501", "hcsr501", "motion", "pir_sensor"]);
const MMWAVE_ALIASES = new Set(["mmwave", "mm_wave", "mm-wave", "radar", "presence", "ld2410", "human_presence"]);

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function firstDefined(data, keys) {
  for (const key of keys) {
    if (Object.prototype.hasOwnProperty.call(data, key) && data[key] !== undefined && data[key] !== null) {
      return data[key];
    }
  }
  return undefined;
}

function toBoolean(value) {
  if (typeof value === "boolean") return value;
  if (typeof value === "number" && (value === 0 || value === 1)) return value === 1;
  if (typeof value === "string") {
    const text = value.trim().toLowerCase();
    if (["true", "1", "on", "active", "yes", "motion"].includes(text)) return true;
    if (["false", "0", "off", "inactive", "no", "clear"].includes(text)) return false;
  }
  return null;
}

export function normalizeSensorType(value) {
  if (value === undefined || value === null) return null;
  const text = String(value).trim().toLowerCase();
  if (!text) return null;
  if (PIR_ALIASES.has(text)) return "pir";
  if (MMWAVE_ALIASES.has(text)) return "mmwave";
  return null;
}

function sensorFromTopic(topic) {
  const text = String(topic || "").toLowerCase();
  if (text.includes("mmwave") || text.includes("mm_wave") || text.includes("radar")) return "mmwave";
  if (text.includes("pir") || text.includes("motion")) return "pir";
  return null;
}

function timestampFrom(data, now) {
  const raw = firstDefined(data, ["timestamp", "ts"]);
  if (typeof raw === "string" && raw.trim()) return raw.trim();
  return now;
}

export function normalizeSensorPayload(data, options = {}) {
  if (!isObject(data)) {
    throw new Error("Sensor payload must be a JSON object.");
  }
  const now = options.now || new Date().toISOString();
  const rawSensor = firstDefined(data, ["sensor", "sensor_type", "sensorType"]);
  const hasRawSensor = rawSensor !== undefined && String(rawSensor).trim() !== "";
  const sensor = hasRawSensor ? normalizeSensorType(rawSensor) : sensorFromTopic(options.topic);
  if (!sensor) {
    throw new Error(`Unknown sensor type ${rawSensor === undefined ? "(missing)" : JSON.stringify(rawSensor)}.`);
  }

  let active = toBoolean(firstDefined(data, ["active", "state", "value"]));
  if (active === null) {
    const keys = sensor === "pir" ? ["pir", "motion", "pir_active"] : ["mmwave", "mm_wave", "radar", "presence"];
    for (const key of keys) {
      if (!Object.prototype.hasOwnProperty.call(data, key)) continue;
      active = toBoolean(data[key]);
      if (active !== null) break;
    }
  }
  if (active === null) {
    throw new Error("Sensor payload must include active, motion or pir state.");
  }

  const hasMmwaveField = ["mmwave", "mm_wave", "radar", "presence"].some((key) =>
    Object.prototype.hasOwnProperty.call(data, key)
  );
  const rawMode = firstDefined(data, ["mode"]);
  const mode =
    rawMode !== undefined && String(rawMode).trim() !== ""
      ? String(rawMode).trim().toUpperCase()
      : sensor === "pir" && !hasMmwaveField
        ? "PIR_ONLY"
        : null;

  const normalized = {
    schema: "edgeveil.sensor.v1",
    type: "sensor_reading",
    sensor,
    active,
    timestamp: timestampFrom(data, now),
    original_payload: data,
  };

  const confidence = firstDefined(data, ["confidence"]);
  if (confidence !== undefined) {
    const numeric = Number(confidence);
    if (Number.isFinite(numeric)) normalized.confidence = numeric;
  }
  const deviceId = firstDefined(data, ["device_id", "deviceId", "device"]);
  if (deviceId !== undefined && String(deviceId).trim() !== "") {
    normalized.device_id = String(deviceId).trim();
  }
  if (mode) normalized.mode = mode;
  for (const key of ["night", "rtc_available"]) {
    if (Object.prototype.hasOwnProperty.call(data, key)) {
      normalized[key] = Boolean(data[key]);
    }
  }
  return normalized;
}

export function normalizeHeartbeatPayload(data, options = {}) {
  if (!isObject(data)) {
    throw new Error("Heartbeat payload must be a JSON object.");
  }
  const now = options.now || new Date().toISOString();
  const deviceId = firstDefined(data, ["device_id", "deviceId", "device", "id", "name"]);
  if (deviceId === undefined || String(deviceId).trim() === "") {
    throw new Error("Heartbeat payload must include a device identifier.");
  }

  let status = "";
  const rawStatus = firstDefined(data, ["status", "state"]);
  if (rawStatus !== undefined && String(rawStatus).trim() !== "") {
    status = String(rawStatus).trim().toLowerCase();
  } else if (data.online === false || data.alive === false || data.heartbeat === false) {
    status = "offline";
  } else {
    status = "online";
  }

  const details = {
    source_topic: options.topic || null,
    original_payload: data,
  };
  if (isObject(data.details)) {
    Object.assign(details, data.details);
  }

  return {
    schema: "edgeveil.device_health.v1",
    type: "device_health",
    device_id: String(deviceId).trim(),
    status,
    timestamp: timestampFrom(data, now),
    details,
  };
}
