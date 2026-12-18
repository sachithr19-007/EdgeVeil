import { loadConfig } from "./config.js";
import { createApp } from "./app.js";
import { PythonBridge } from "./pythonBridge.js";
import { loadMqttConfig } from "./mqtt/config.js";
import { MqttService } from "./mqtt/service.js";
import { AuditService } from "./audit/index.js";
import { OfflineQueue } from "./offline/index.js";

const config = loadConfig();
const bridge = new PythonBridge(config);
const auditService = new AuditService({
  dbPath: config.dbPath,
  dbTimeoutMs: config.dbTimeoutMs,
  pythonBin: config.pythonBin,
});
const offlineQueue = new OfflineQueue({
  dbPath: config.dbPath,
  dbTimeoutMs: config.dbTimeoutMs,
  pythonBin: config.pythonBin,
  maxAttempts: Number(process.env.EDGEVEIL_OFFLINE_MAX_ATTEMPTS || 3),
});
const app = createApp(config, { bridge, auditService, offlineQueue });
const mqttService = new MqttService(loadMqttConfig(), { bridge, auditService, offlineQueue });
app.locals.mqttService = mqttService;
app.locals.auditService = auditService;
app.locals.offlineQueue = offlineQueue;

if (process.env.EDGEVEIL_MQTT_ENABLED === "1") {
  mqttService.connect().catch((err) => {
    console.error("MQTT connect failed:", err && err.message ? err.message : err);
  });
}

const server = app.listen(config.port, config.host, () => {
  console.log(`EdgeVeil API listening on http://${config.host}:${config.port}`);
});

function shutdown() {
  if (app.locals.mqttService) {
    app.locals.mqttService.disconnect();
  }
  if (app.locals.auditService && typeof app.locals.auditService.close === "function") {
    app.locals.auditService.close();
  }
  if (app.locals.offlineQueue && typeof app.locals.offlineQueue.close === "function") {
    app.locals.offlineQueue.close();
  }
  app.locals.cleanup();
  server.close(() => process.exit(0));
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
