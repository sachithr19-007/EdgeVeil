import http from "node:http";
import express from "express";
import { openDatabase, closeDatabase, EventStore, utcNowIso } from "./db.js";
import { PythonBridge } from "./pythonBridge.js";

const SERVICE_NAME = "edgeveil-api";
const SERVICE_MODULES = ["event_classification", "risk_scoring"];

function sendError(res, status, code, message) {
  return res.status(status).json({ error: { code, message } });
}

export function createApp(config, options = {}) {
  const ownsDb = !options.db;
  const ownsBridge = !options.bridge;
  const db = options.db || openDatabase(config);
  const store = new EventStore(db);
  const bridge = options.bridge || new PythonBridge(config);
  if (ownsBridge) {
    bridge.start();
  }

  const app = express();
  app.locals.config = config;
  app.locals.db = db;
  app.locals.store = store;
  app.locals.bridge = bridge;
  app.locals.auditService = options.auditService || options.auditLogger || null;
  app.locals.auditLogger = options.auditLogger || options.auditService || null;
  app.locals.offlineQueue = options.offlineQueue || options.offline_queue || null;
  app.locals.cleanup = () => {
    if (app.locals.auditService && typeof app.locals.auditService.close === "function") {
      app.locals.auditService.close();
    }
    if (app.locals.offlineQueue && typeof app.locals.offlineQueue.close === "function") {
      app.locals.offlineQueue.close();
    }
    if (ownsBridge) {
      bridge.stop();
    }
    if (ownsDb) {
      closeDatabase(db);
    }
  };

  app.use(express.json({ limit: config.maxBodyBytes, strict: true }));

  app.use((req, res, next) => {
    res.on("finish", () => {
      const audit = app.locals.auditService || app.locals.auditLogger;
      if (!audit) {
        return;
      }
      try {
        if (res.statusCode < 400 && typeof audit.logApiAccess === "function") {
          audit.logApiAccess(req.method, req.path, res.statusCode);
        } else if (typeof audit.logApiError === "function") {
          audit.logApiError(req.method, req.path, res.statusCode);
        }
      } catch {
        // Audit failures never fail the HTTP request.
      }
    });
    next();
  });

  const methodGuard = (allowed) => (req, res, next) => {
    if (!allowed.includes(req.method)) {
      return sendError(res, 405, "method_not_allowed", "Method not allowed.");
    }
    return next();
  };
  app.use("/health", methodGuard(["GET"]));
  app.use("/api/events", methodGuard(["GET", "POST"]));
  app.use("/api/risks", methodGuard(["GET"]));
  app.use("/api/settings", methodGuard(["GET", "POST", "DELETE"]));
  app.use("/api/mqtt", methodGuard(["GET"]));
  app.use("/api/detections", methodGuard(["GET"]));
  app.use("/api/audit", methodGuard(["GET"]));
  app.use("/api/commands", methodGuard(["POST"]));

  app.use((err, req, res, next) => {
    if (err && err.type === "entity.too.large") {
      return sendError(
        res,
        413,
        "payload_too_large",
        "Request body is too large. The API accepts small metadata-only JSON bodies, never frames."
      );
    }
    if (err instanceof SyntaxError && err.status === 400 && "body" in err) {
      return sendError(res, 400, "invalid_json", "Request body is missing or not valid JSON.");
    }
    if (err && err.status) {
      return sendError(res, err.status, err.code || "http_error", err.message || "Request failed.");
    }
    console.error(err);
    return sendError(res, 500, "internal_error", "Internal server error.");
  });

  app.get("/health", (req, res) => {
    return res.status(200).json({
      status: "ok",
      service: SERVICE_NAME,
      module: 7,
      modules: SERVICE_MODULES,
      event_count: store.eventCount(),
      risk_count: store.riskCount(),
      metadata_only: true,
      storage: "sqlite",
      timestamp: utcNowIso(),
    });
  });

  app.get("/api/events", (req, res) => {
    try {
      const rawType = req.query.event_type;
      const eventType =
        rawType === undefined || String(rawType).trim() === ""
          ? null
          : store.validateEventType(rawType);
      const events = store.listEvents(eventType);
      return res.status(200).json({ count: events.length, events });
    } catch (error) {
      return sendError(res, error.status || 400, error.code || "invalid_query", error.message);
    }
  });

  app.post("/api/events", async (req, res) => {
    if (!req.is("application/json")) {
      return sendError(
        res,
        415,
        "unsupported_media_type",
        "Content-Type must be application/json. Raw frames are not accepted."
      );
    }
    if (req.get("content-length") === "0") {
      return sendError(res, 400, "invalid_json", "Request body is missing or not valid JSON.");
    }
    const body = req.body;
    if (body === null || body === undefined) {
      return sendError(res, 400, "invalid_json", "Request body is missing or not valid JSON.");
    }

    let validationResult;
    try {
      validationResult = await bridge.validateEvent(body);
    } catch (error) {
      return sendError(
        res,
        error.status || 400,
        error.code || "invalid_metadata",
        error.message || "Invalid event metadata."
      );
    }

    if (store.eventExists(validationResult.event.event_id)) {
      return sendError(
        res,
        409,
        "duplicate_event",
        `Event ${validationResult.event.event_id} already exists.`
      );
    }

    let scoreResult;
    try {
      scoreResult = await bridge.scoreEvent(body);
    } catch (error) {
      return sendError(
        res,
        error.status || 400,
        error.code || "invalid_metadata",
        error.message || "Invalid event metadata."
      );
    }

    try {
      const result = store.addEvent(body, scoreResult);
      try {
        const audit = app.locals.auditService || app.locals.auditLogger;
        if (audit && typeof audit.logEventCreated === "function") {
          audit.logEventCreated(
            result.event.event_id,
            result.event.event_type,
            result.risk_assessment.risk_category,
            result.risk_assessment.assessment_id
          );
        } else {
          await bridge.recordAudit(
            config.dbPath,
            "event_created",
            "event",
            result.event.event_id,
            {
              event_type: result.event.event_type,
              assessment_id: result.risk_assessment.assessment_id,
              risk_category: result.risk_assessment.risk_category,
            }
          );
        }
      } catch {
        // Audit failures never fail the HTTP request.
      }
      return res.status(201).json({
        event: result.event,
        risk_assessment: result.risk_assessment,
      });
    } catch (error) {
      return sendError(
        res,
        error.status || 500,
        error.code || "database_error",
        error.message || "The database is unavailable or contains invalid data."
      );
    }
  });

  app.get("/api/events/:event_id", (req, res) => {
    const event = store.getEvent(req.params.event_id);
    if (!event) {
      return sendError(res, 404, "event_not_found", `Event ${req.params.event_id} was not found.`);
    }
    return res.status(200).json(event);
  });

  app.get("/api/risks", (req, res) => {
    try {
      const eventType =
        req.query.event_type === undefined || String(req.query.event_type).trim() === ""
          ? null
          : store.validateEventType(req.query.event_type);
      const riskCategory =
        req.query.risk_category === undefined || String(req.query.risk_category).trim() === ""
          ? null
          : store.validateRiskCategory(req.query.risk_category);
      const risks = store.listRisks(eventType, riskCategory);
      return res.status(200).json({ count: risks.length, risks });
    } catch (error) {
      return sendError(res, error.status || 400, error.code || "invalid_query", error.message);
    }
  });

  app.get("/api/risks/:event_id", (req, res) => {
    const assessment = store.getRisk(req.params.event_id);
    if (!assessment) {
      return sendError(
        res,
        404,
        "risk_not_found",
        `Risk assessment for event ${req.params.event_id} was not found.`
      );
    }
    return res.status(200).json(assessment);
  });

  app.get("/api/settings", (req, res) => {
    try {
      return res.status(200).json({ settings: store.listSettings() });
    } catch (error) {
      return sendError(res, error.status || 500, error.code || "database_error", error.message);
    }
  });

  app.get("/api/settings/:key", (req, res) => {
    try {
      const value = store.getSetting(req.params.key);
      if (value === null) {
        return sendError(res, 404, "setting_not_found", `Setting ${req.params.key} was not found.`);
      }
      return res.status(200).json({ key: req.params.key, value });
    } catch (error) {
      return sendError(res, error.status || 500, error.code || "database_error", error.message);
    }
  });

  app.post("/api/settings", (req, res) => {
    if (!req.is("application/json")) {
      return sendError(res, 415, "unsupported_media_type", "Content-Type must be application/json.");
    }
    const body = req.body || {};
    try {
      const result = store.setSetting(body.key, body.value);
      const audit = app.locals.auditService || app.locals.auditLogger;
      if (audit && typeof audit.logConfigChange === "function") {
        try {
          audit.logConfigChange(result.key, "updated");
        } catch {
          // Ignore audit failures.
        }
      }
      return res.status(200).json(result);
    } catch (error) {
      return sendError(res, error.status || 400, error.code || "invalid_setting", error.message);
    }
  });

  app.delete("/api/settings/:key", (req, res) => {
    try {
      const deleted = store.deleteSetting(req.params.key);
      if (!deleted) {
        return sendError(res, 404, "setting_not_found", `Setting ${req.params.key} was not found.`);
      }
      return res.status(200).json({ deleted: true });
    } catch (error) {
      return sendError(res, error.status || 500, error.code || "database_error", error.message);
    }
  });

  app.get("/api/mqtt/status", (req, res) => {
    const service = app.locals.mqttService;
    if (!service) {
      return res.status(200).json({
        connected: false,
        stats: null,
        sensors: { pir: null, mmwave: null, mode: null },
        devices: [],
      });
    }
    return res.status(200).json({
      connected: Boolean(service.connected),
      stats: service.stats || null,
      sensors:
        typeof service.sensorStatus === "function"
          ? service.sensorStatus()
          : { pir: null, mmwave: null, mode: null },
      devices: typeof service.deviceStatus === "function" ? service.deviceStatus() : [],
    });
  });

  app.get("/api/audit", (req, res) => {
    const audit = app.locals.auditService || app.locals.auditLogger;
    if (!audit) {
      return res.status(200).json({ available: false, count: 0, records: [], verification: null });
    }
    try {
      let limit = 200;
      if (req.query.limit !== undefined && String(req.query.limit).trim() !== "") {
        limit = Number.parseInt(String(req.query.limit), 10);
        if (!Number.isFinite(limit) || limit < 1) {
          return sendError(res, 400, "invalid_query", "limit must be a positive integer.");
        }
        limit = Math.min(limit, 500);
      }
      const all = typeof audit.listRecords === "function" ? audit.listRecords() : [];
      const records = all.slice(-limit).reverse();
      const verification = typeof audit.verify === "function" ? audit.verify() : null;
      return res.status(200).json({
        available: true,
        count: records.length,
        records,
        verification,
      });
    } catch (error) {
      return sendError(
        res,
        error.status || 500,
        error.code || "database_error",
        error.message || "Could not load audit records."
      );
    }
  });

  app.post("/api/commands", async (req, res) => {
    if (!req.is("application/json")) {
      return sendError(res, 415, "unsupported_media_type", "Content-Type must be application/json.");
    }
    const body = req.body || {};
    const service = app.locals.mqttService;
    if (!service) {
      return sendError(res, 503, "mqtt_unavailable", "MQTT service is not available.");
    }
    try {
      const result = await service.publishCommand(
        body.command,
        body.parameters && typeof body.parameters === "object" ? body.parameters : {},
        body.command_id || "",
        body.timestamp || null
      );
      return res.status(200).json({ success: true, result });
    } catch (error) {
      return sendError(res, 503, "command_failed", error && error.message ? error.message : "Command failed.");
    }
  });

  app.get("/api/detections", (req, res) => {
    const upstream = http.get(
      "http://127.0.0.1:5001/detections",
      (cameraRes) => {
        let body = "";
        cameraRes.setEncoding("utf8");

        cameraRes.on("data", (chunk) => {
          body += chunk;
        });

        cameraRes.on("end", () => {
          if (cameraRes.statusCode !== 200) {
            return sendError(
              res, 502, "detection_unavailable",
              "Camera detection service returned an error."
            );
          }

          try {
            return res.status(200)
              .set("Cache-Control", "no-store")
              .json(JSON.parse(body));
          } catch {
            return sendError(
              res, 502, "invalid_detection_response",
              "Camera detection service returned invalid JSON."
            );
          }
        });
      }
    );

    upstream.setTimeout(3000, () => upstream.destroy());

    upstream.on("error", () => {
      if (!res.headersSent) {
        sendError(
          res, 503, "detection_unavailable",
          "Start the camera worker first."
        );
      }
    });

    res.on("close", () => upstream.destroy());
  });

  app.get("/api/camera/stream", (req, res) => {
    const upstream = http.get("http://127.0.0.1:5001/stream", (cameraRes) => {
      if (cameraRes.statusCode !== 200) {
        cameraRes.resume();
        return sendError(res, 502, "camera_unavailable", "Camera stream unavailable.");
      }
      res.status(200);
      res.setHeader("Content-Type", cameraRes.headers["content-type"]);
      res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate");
      cameraRes.pipe(res);
    });

    upstream.on("error", () => {
      if (!res.headersSent) {
        sendError(res, 503, "camera_unavailable", "Start the camera worker first.");
      } else {
        res.destroy();
      }
    });

    res.on("close", () => upstream.destroy());
  });

  app.use((req, res) => {
    return sendError(res, 404, "not_found", `Route ${req.path} was not found.`);
  });

  return app;
}
