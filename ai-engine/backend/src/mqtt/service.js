import crypto from "node:crypto";
import mqtt from "mqtt";

import { MqttTopics } from "./topics.js";
import { MessageDeduplicator } from "./dedup.js";
import { loadMqttConfig } from "./config.js";
import { normalizeHeartbeatPayload, normalizeSensorPayload } from "./normalize.js";

export class MqttService {
  constructor(config, options = {}) {
    this.config = config || loadMqttConfig();
    this.topics = options.topics || MqttTopics.fromConfig(this.config);
    this.bridge = options.bridge || null;
    this.dedup = options.dedup || new MessageDeduplicator();
    this.commandHandler = options.command_handler || null;
    this.auditLogger = options.auditService || options.auditLogger || options.audit_logger || null;
    this.offlineQueue = options.offlineQueue || options.offline_queue || null;
    this.commands = [];
    this.systemStatuses = [];
    this.lastSystemStatus = null;
    this.lastDeviceHealth = null;
    this.deviceHealth = new Map();
    this.lastSensorStatus = { pir: null, mmwave: null };
    this.sensorStaleSeconds = options.sensor_stale_seconds ?? this.config.sensor_stale_seconds ?? 30;
    this.deviceStaleSeconds = options.device_stale_seconds ?? this.config.device_stale_seconds ?? 60;
    this.errors = [];
    this.stats = {
      messages: 0,
      duplicates: 0,
      malformed: 0,
      sensors: 0,
      commands: 0,
      system_status: 0,
      device_health: 0,
      unknown: 0,
      handler_errors: 0,
      reconnects: 0,
      disconnects: 0,
      publishes: 0,
      publish_errors: 0,
    };
    this._hasConnected = false;
    this._connected = false;

    this._messageHandler = (topic, payload) => {
      this.handleMessage(topic, payload).catch((err) => {
        this.stats.malformed += 1;
        this._recordError(String(err && err.message ? err.message : err));
      });
    };

    this.client = null;
    if (options.client) {
      this._attachClient(options.client);
    }
  }

  _createClient() {
    const url = `${this.config.tls_enabled ? "mqtts" : "mqtt"}://${this.config.broker_host}:${this.config.broker_port}`;
    const client = mqtt.connect(url, {
      clientId: this.config.client_id,
      username: this.config.username || undefined,
      password: this.config.password || undefined,
      keepalive: this.config.keepalive_seconds,
      reconnectPeriod: Math.max(1000, Math.round(this.config.reconnect_min_delay * 1000)),
      connectTimeout: Math.max(1000, Math.round(this.config.reconnect_max_delay * 1000)),
      resubscribe: false,
      ca: this.config.tls_ca_certs || undefined,
      cert: this.config.tls_certfile || undefined,
      key: this.config.tls_keyfile || undefined,
      rejectUnauthorized: !this.config.tls_insecure,
    });
    this._attachClient(client);
    return client;
  }

  _attachClient(client) {
    this.client = client;
    if (typeof client.set_on_message === "function") {
      client.set_on_message(this._messageHandler);
    } else if (typeof client.on === "function") {
      client.on("message", this._messageHandler);
    }

    if (typeof client.on === "function") {
      client.on("connect", () => {
        if (this._hasConnected) this.stats.reconnects += 1;
        this._hasConnected = true;
        this._connected = true;
        for (const topic of this.topics.subscribed_topics) {
          this._subscribe(topic, this.config.qos);
        }
      });
      client.on("close", () => {
        if (this._connected) this.stats.disconnects += 1;
        this._connected = false;
      });
      client.on("offline", () => {
        this._connected = false;
      });
      client.on("error", (err) => {
        this._recordError(String(err && err.message ? err.message : err));
      });
    }
  }

  get connected() {
    if (!this.client) return false;
    if (typeof this.client.connected === "boolean") return this.client.connected;
    return this._connected;
  }

  _isMock() {
    return Boolean(this.client) && typeof this.client.inject_message === "function";
  }

  _recordError(message) {
    this.errors.push(String(message).slice(0, 200));
    if (this.errors.length > 100) this.errors.shift();
  }

  _subscribe(topic, qos) {
    if (this._isMock()) {
      this.client.subscribe(topic, qos);
    } else {
      this.client.subscribe(topic, { qos }, (err) => {
        if (err) this._recordError(`subscribe ${topic}: ${err.message}`);
      });
    }
  }

  _publish(topic, payload, qos) {
    const data = typeof payload === "string" ? payload : JSON.stringify(payload);
    if (this._isMock()) {
      this.client.publish(topic, data, qos);
    } else {
      this.client.publish(topic, data, { qos, retain: false }, (err) => {
        if (err) {
          this.stats.publish_errors += 1;
          this._recordError(`publish ${topic}: ${err.message}`);
        }
      });
    }
    this.stats.publishes += 1;
  }

  async connect(timeoutSeconds = 10) {
    if (this.connected) return;
    if (!this.client) {
      this._createClient();
    }
    if (this._isMock()) {
      this.client.connect(timeoutSeconds);
      this._connected = this.client.connected;
      if (this._connected && this.offlineQueue) {
        try {
          await this._retryOfflineQueue();
        } catch (err) {
          this._recordError(String(err && err.message ? err.message : err));
        }
      }
      return;
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error("MQTT connect timeout."));
      }, Math.max(100, timeoutSeconds * 1000));
      const cleanup = () => {
        this.client.removeListener("connect", onConnect);
        this.client.removeListener("error", onError);
      };
      const onConnect = async () => {
        clearTimeout(timer);
        cleanup();
        this._connected = true;
        if (this.offlineQueue) {
          try {
            await this._retryOfflineQueue();
          } catch (err) {
            this._recordError(String(err && err.message ? err.message : err));
          }
        }
        resolve();
      };
      const onError = (err) => {
        clearTimeout(timer);
        cleanup();
        reject(err instanceof Error ? err : new Error(String(err)));
      };
      if (typeof this.client.once === "function") {
        this.client.once("connect", onConnect);
        this.client.once("error", onError);
      }
      if (this.client.connected) {
        clearTimeout(timer);
        cleanup();
        this._connected = true;
        resolve();
      }
    });
  }

  disconnect() {
    if (!this.client) {
      this._connected = false;
      return;
    }
    try {
      if (this._isMock()) this.client.disconnect();
      else this.client.end(true);
    } catch (err) {
      this._recordError(String(err && err.message ? err.message : err));
    }
    this._connected = false;
  }

  async _retryOfflineQueue() {
    if (!this.offlineQueue) return;
    try {
      await this.offlineQueue.retryPending(this);
    } catch (err) {
      this._recordError(String(err && err.message ? err.message : err));
    }
  }

  async _bridgeRequest(payload) {
    if (this.bridge && typeof this.bridge.request === "function") {
      try {
        return await this.bridge.request(payload);
      } catch {
        return null;
      }
    }
    return null;
  }

  async _decodeMessage(raw) {
    const text = Buffer.isBuffer(raw) ? raw.toString("utf8") : String(raw);
    const response = await this._bridgeRequest({ action: "mqtt_decode_message", payload: text, max_bytes: this.config.max_message_bytes });
    if (response && response.ok) return response.message;
    if (response && !response.ok) throw new Error(response.message || "Invalid MQTT message.");
    // Fallback local parse.
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("MQTT message must be a JSON object.");
    }
    return parsed;
  }

  _rawDigest(raw) {
    const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(String(raw), "utf8");
    return crypto.createHash("sha1").update(buf).digest("hex");
  }

  _shouldDedup(topic, data) {
    const hasTimestamp =
      (typeof data?.timestamp === "string" && data.timestamp.trim() !== "") ||
      (typeof data?.ts === "string" && data.ts.trim() !== "");
    const hasIdentity = Boolean(data?.message_id || data?.event_id || data?.command_id);
    if (hasTimestamp || hasIdentity) return true;
    if (
      this.topics.sensor_topics.includes(topic) ||
      topic === this.topics.device_heartbeat
    ) {
      return false;
    }
    return true;
  }

  async handleMessage(topic, rawPayload) {
    let data;
    try {
      data = await this._decodeMessage(rawPayload);
    } catch (err) {
      this.stats.malformed += 1;
      this._recordError(String(err && err.message ? err.message : err));
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, "unknown", "error", { error: String(err && err.message ? err.message : err) }); } catch {}
      }
      return null;
    }

    if (this._shouldDedup(topic, data)) {
      const digest = this._rawDigest(rawPayload);
      if (this.dedup.seen(`${topic}:${digest}`)) {
        this.stats.duplicates += 1;
        return null;
      }
    }
    this.stats.messages += 1;
    const messageType = String((data && (data.type || data.message_type)) || "unknown");

    if (this.topics.sensor_topics.includes(topic)) {
      let normalized;
      try {
        normalized = normalizeSensorPayload(data, { topic, now: new Date().toISOString() });
      } catch (err) {
        this.stats.malformed += 1;
        this._recordError(String(err && err.message ? err.message : err));
        if (this.auditLogger) {
          try { this.auditLogger.log_mqtt_receive(topic, messageType, "error", { error: String(err && err.message ? err.message : err) }); } catch {}
        }
        return null;
      }
      const sensorName = normalized.sensor;
      this.lastSensorStatus[sensorName] = {
        sensor: sensorName,
        active: normalized.active,
        timestamp: normalized.timestamp,
        mode: normalized.mode || null,
        device_id: normalized.device_id || null,
        original_payload: normalized.original_payload,
      };
      this.stats.sensors += 1;
      let decision = null;
      if (this.bridge) {
        try {
          const response = await this._bridgeRequest({ action: "sensor_handle_payload", payload: normalized, topic });
          decision = response && response.ok ? response.decision : null;
        } catch {
          decision = null;
        }
      }
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
      }
      return decision;
    }

    if (topic === this.topics.commands) {
      const result = await this._handleCommand(data);
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
      }
      return result;
    }
    if (topic === this.topics.system_status) {
      const result = await this._handleSystemStatus(data);
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
      }
      return result;
    }
    if (topic === this.topics.device_heartbeat) {
      let normalized;
      try {
        normalized = normalizeHeartbeatPayload(data, { topic, now: new Date().toISOString() });
      } catch (err) {
        this.stats.malformed += 1;
        this._recordError(String(err && err.message ? err.message : err));
        return null;
      }
      const result = await this._handleDeviceHealth(normalized);
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
      }
      return result;
    }
    if (topic === this.topics.device_health) {
      const result = await this._handleDeviceHealth(data);
      if (this.auditLogger) {
        try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
      }
      return result;
    }

    this.stats.unknown += 1;
    if (this.auditLogger) {
      try { this.auditLogger.log_mqtt_receive(topic, messageType, "success"); } catch {}
    }
    return null;
  }

  async _handleCommand(data) {
    let command = null;
    if (this.bridge) {
      try {
        const response = await this._bridgeRequest({ action: "mqtt_parse_command", payload: data });
        if (response && response.ok) command = response.parsed;
      } catch {}
    }
    if (!command) {
      const name = data.command || data.name;
      if (typeof name !== "string" || !name.trim()) {
        this.stats.malformed += 1;
        this._recordError("Command message needs a non-empty 'command' field.");
        return null;
      }
      command = {
        command: name.trim(),
        command_id: String(data.command_id || "").trim(),
        parameters: (data.parameters && typeof data.parameters === "object") ? data.parameters : {},
        timestamp: String(data.timestamp || "").trim(),
      };
    }
    this.commands.push(command);
    if (this.commands.length > 100) this.commands.shift();
    this.stats.commands += 1;
    if (this.commandHandler) {
      try { this.commandHandler(command); }
      catch (err) {
        this.stats.handler_errors += 1;
        this._recordError(`command handler error: ${err && err.message ? err.message : err}`);
      }
    }
    return command;
  }

  async _handleSystemStatus(data) {
    let status = null;
    if (this.bridge) {
      try {
        const response = await this._bridgeRequest({ action: "mqtt_parse_system_status", payload: data });
        if (response && response.ok) status = response.parsed;
      } catch {}
    }
    if (!status) {
      if (typeof data.status !== "string" || !data.status.trim()) {
        this.stats.malformed += 1;
        this._recordError("System status message needs a non-empty 'status' field.");
        return null;
      }
      status = {
        status: data.status.trim(),
        timestamp: String(data.timestamp || "").trim(),
        details: (data.details && typeof data.details === "object") ? data.details : {},
      };
    }
    this.systemStatuses.push(status);
    if (this.systemStatuses.length > 100) this.systemStatuses.shift();
    this.lastSystemStatus = status;
    this.stats.system_status += 1;
    return status;
  }

  async _handleDeviceHealth(data) {
    let health = null;
    if (this.bridge) {
      try {
        const response = await this._bridgeRequest({ action: "mqtt_parse_device_health", payload: data });
        if (response && response.ok) health = response.parsed;
      } catch {}
    }
    if (!health) {
      if (typeof data.device_id !== "string" || !data.device_id.trim() || typeof data.status !== "string" || !data.status.trim()) {
        this.stats.malformed += 1;
        this._recordError("Device health message needs device_id and status.");
        return null;
      }
      health = {
        device_id: data.device_id.trim(),
        status: data.status.trim().toLowerCase(),
        timestamp: String(data.timestamp || "").trim(),
        details: (data.details && typeof data.details === "object") ? data.details : {},
      };
    }
    this.lastDeviceHealth = health;
    const lastSeen = String(health.timestamp || "").trim() || new Date().toISOString();
    this.deviceHealth.set(health.device_id, {
      ...health,
      last_seen: lastSeen,
    });
    this.stats.device_health += 1;
    return health;
  }

  _decorateTimestamp(entry, staleSeconds, nowMs) {
    if (!entry) return null;
    const parsed = Date.parse(entry.timestamp || "");
    const age = Number.isFinite(parsed) ? Math.max(0, (nowMs - parsed) / 1000) : null;
    const stale = age === null ? true : age > staleSeconds;
    return {
      ...entry,
      age_seconds: age === null ? null : Math.round(age * 1000) / 1000,
      stale,
    };
  }

  sensorStatus(nowMs = Date.now()) {
    const pir = this._decorateTimestamp(this.lastSensorStatus.pir, this.sensorStaleSeconds, nowMs);
    const mmwave = this._decorateTimestamp(this.lastSensorStatus.mmwave, this.sensorStaleSeconds, nowMs);
    return {
      pir,
      mmwave,
      mode: (pir && pir.mode) || (mmwave && mmwave.mode) || null,
    };
  }

  deviceStatus(nowMs = Date.now()) {
    const devices = [];
    for (const entry of this.deviceHealth.values()) {
      const decorated = this._decorateTimestamp(
        { ...entry, timestamp: entry.last_seen || entry.timestamp },
        this.deviceStaleSeconds,
        nowMs
      );
      const baseStatus = String(decorated.status || "online").toLowerCase();
      const explicitlyOffline = ["offline", "disconnected", "error"].includes(baseStatus);
      decorated.online = !decorated.stale && !explicitlyOffline;
      decorated.status = decorated.online ? baseStatus : "offline";
      devices.push(decorated);
    }
    return devices;
  }

  async publishCommand(command, parameters = {}, commandId = "", timestamp = null) {
    if (!this.connected) {
      if (this.offlineQueue) {
        this.offlineQueue.enqueue(
          { event_id: `command_${Date.now()}`, command, parameters },
          null,
          { reason: "mqtt_disconnected" }
        );
        return ["queued"];
      }
      throw new Error("MQTT client is not connected.");
    }
    const response = await this._bridgeRequest({
      action: "mqtt_build_command_message",
      command,
      parameters,
      command_id: commandId,
      timestamp,
    });
    if (!response || !response.ok) {
      throw new Error((response && response.message) || "Could not build command message.");
    }
    this._publish(this.topics.commands, response.message, this.config.qos);
    if (this.auditLogger) {
      try {
        this.auditLogger.log_mqtt_publish(this.topics.commands, "command", "success", {});
      } catch {
        // Ignore audit failures.
      }
    }
    return this.topics.commands;
  }

  async publishEvent(event, assessment = null) {
    if (!this.connected) {
      if (this.offlineQueue) {
        this.offlineQueue.enqueue({ event, assessment }, { reason: "mqtt_disconnected" });
        return ["queued"];
      }
      throw new Error("MQTT client is not connected.");
    }
    const result = [];
    try {
      const response = await this._bridgeRequest({ action: "mqtt_build_event_message", event });
      if (!response || !response.ok) throw new Error((response && response.message) || "Could not build event message.");
      this._publish(this.topics.events, response.message, this.config.qos);
      result.push(this.topics.events);
    } catch (err) {
      this.stats.publish_errors += 1;
      throw err;
    }
    if (assessment) {
      const category = String((assessment.risk_category && (assessment.risk_category.value || assessment.risk_category)) || "").toUpperCase();
      if (["HIGH", "CRITICAL"].includes(category)) {
        try {
          const response = await this._bridgeRequest({ action: "mqtt_build_risk_alert_message", assessment, event_id: event.event_id });
          if (response && response.ok) {
            this._publish(this.topics.risk_alerts, response.message, this.config.qos);
            result.push(this.topics.risk_alerts);
          }
        } catch (err) {
          this.stats.publish_errors += 1;
          throw err;
        }
      }
    }
    if (this.auditLogger) {
      try { this.auditLogger.log_mqtt_publish(this.topics.events, "event", "success", { topics: result }); } catch {}
    }
    return result;
  }

  publish_event(event, assessment = null) { return this.publishEvent(event, assessment); }
  publish_event_and_risk(event, assessment = null) { return this.publishEvent(event, assessment); }

  async publishRiskAlert(assessment) {
    if (!this.connected) throw new Error("MQTT client is not connected.");
    const category = String((assessment.risk_category && (assessment.risk_category.value || assessment.risk_category)) || "").toUpperCase();
    if (!["HIGH", "CRITICAL"].includes(category)) return [];
    const result = [];
    try {
      const response = await this._bridgeRequest({ action: "mqtt_build_risk_alert_message", assessment });
      if (!response || !response.ok) throw new Error((response && response.message) || "Could not build risk alert.");
      this._publish(this.topics.risk_alerts, response.message, this.config.qos);
      result.push(this.topics.risk_alerts);
    } catch (err) {
      this.stats.publish_errors += 1;
      throw err;
    }
    if (this.auditLogger) {
      try { this.auditLogger.log_mqtt_publish(this.topics.risk_alerts, "risk_alert", "success", {}); } catch {}
    }
    return result;
  }

  publish_risk_alert(assessment) { return this.publishRiskAlert(assessment); }

  async publishDeviceHealth(deviceId = "ai-engine", status = "online", details = null, timestamp = null) {
    if (!this.connected) throw new Error("MQTT client is not connected.");
    const response = await this._bridgeRequest({ action: "mqtt_build_device_health_message", device_id: deviceId, status, timestamp, details });
    if (!response || !response.ok) throw new Error((response && response.message) || "Could not build device health.");
    this._publish(this.topics.device_health, response.message, this.config.qos);
    if (this.auditLogger) {
      try { this.auditLogger.log_mqtt_publish(this.topics.device_health, "device_health", "success", {}); } catch {}
    }
    return this.topics.device_health;
  }

  publish_device_health(deviceId, status, details, timestamp) {
    return this.publishDeviceHealth(deviceId, status, details, timestamp);
  }
}
