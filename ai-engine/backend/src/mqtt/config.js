import fs from "node:fs";
import path from "node:path";
import { AI_ENGINE_DIR } from "../config.js";

function envInt(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || String(raw).trim() === "") return fallback;
  const value = Number.parseInt(String(raw), 10);
  if (!Number.isFinite(value)) throw new Error(`Environment variable ${name} must be an integer.`);
  return value;
}

function envFloat(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || String(raw).trim() === "") return fallback;
  const value = Number.parseFloat(String(raw));
  if (!Number.isFinite(value)) throw new Error(`Environment variable ${name} must be a number.`);
  return value;
}

function envBool(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || String(raw).trim() === "") return fallback;
  return ["1", "true", "yes", "on"].includes(String(raw).trim().toLowerCase());
}

function envPath(name) {
  const raw = process.env[name];
  if (!raw || String(raw).trim() === "") return null;
  const value = String(raw).trim();
  return path.isAbsolute(value) ? value : path.resolve(AI_ENGINE_DIR, value);
}

export function loadMqttConfig() {
  const host = (process.env.EDGEVEIL_MQTT_HOST || "127.0.0.1").trim() || "127.0.0.1";
  const port = envInt("EDGEVEIL_MQTT_PORT", 1883);
  if (port < 1 || port > 65535) throw new Error("EDGEVEIL_MQTT_PORT must be in [1, 65535].");
  const qos = envInt("EDGEVEIL_MQTT_QOS", 1);
  if (![0, 1, 2].includes(qos)) throw new Error("EDGEVEIL_MQTT_QOS must be 0, 1 or 2.");
  const keepalive = envInt("EDGEVEIL_MQTT_KEEPALIVE", 60);
  if (keepalive < 1 || keepalive > 3600) throw new Error("EDGEVEIL_MQTT_KEEPALIVE must be in [1, 3600].");
  const explicitClientId = (process.env.EDGEVEIL_MQTT_CLIENT_ID || "").trim();
  const clientId = explicitClientId || `edgeveil-ai-engine-${process.pid}`;
  return {
    broker_host: host,
    broker_port: port,
    client_id: clientId,
    username: process.env.EDGEVEIL_MQTT_USERNAME || "",
    password: process.env.EDGEVEIL_MQTT_PASSWORD || "",
    keepalive_seconds: keepalive,
    qos,
    topic_prefix: process.env.EDGEVEIL_MQTT_TOPIC_PREFIX || "edgeveil",
    topic_events: process.env.EDGEVEIL_MQTT_TOPIC_EVENTS || "",
    topic_risk_alerts: process.env.EDGEVEIL_MQTT_TOPIC_RISK_ALERTS || "",
    topic_sensor_pir: process.env.EDGEVEIL_MQTT_TOPIC_SENSOR_PIR || "",
    topic_sensor_mmwave: process.env.EDGEVEIL_MQTT_TOPIC_SENSOR_MMWAVE || "",
    topic_commands: process.env.EDGEVEIL_MQTT_TOPIC_COMMANDS || "",
    topic_system_status: process.env.EDGEVEIL_MQTT_TOPIC_STATUS || "",
    topic_device_health: process.env.EDGEVEIL_MQTT_TOPIC_DEVICE_HEALTH || "",
    topic_device_heartbeat: process.env.EDGEVEIL_MQTT_TOPIC_DEVICE_HEARTBEAT || "",
    sensor_stale_seconds: envFloat("EDGEVEIL_SENSOR_STALE_SECONDS", 30.0),
    device_stale_seconds: envFloat("EDGEVEIL_DEVICE_STALE_SECONDS", 60.0),
    reconnect_min_delay: envFloat("EDGEVEIL_MQTT_RECONNECT_MIN_DELAY", 1.0),
    reconnect_max_delay: envFloat("EDGEVEIL_MQTT_RECONNECT_MAX_DELAY", 30.0),
    tls_enabled: envBool("EDGEVEIL_MQTT_TLS", false),
    tls_ca_certs: envPath("EDGEVEIL_MQTT_TLS_CA_CERTS"),
    tls_certfile: envPath("EDGEVEIL_MQTT_TLS_CERTFILE"),
    tls_keyfile: envPath("EDGEVEIL_MQTT_TLS_KEYFILE"),
    tls_insecure: envBool("EDGEVEIL_MQTT_TLS_INSECURE", false),
    max_message_bytes: envInt("EDGEVEIL_MQTT_MAX_MESSAGE_BYTES", 65536),
  };
}
