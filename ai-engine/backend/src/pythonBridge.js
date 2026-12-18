import { spawn } from "node:child_process";
import path from "node:path";
import { AI_ENGINE_DIR } from "./config.js";

export class PythonBridge {
  constructor(config) {
    this.config = config;
    this.process = null;
    this.buffer = "";
    this.pending = new Map();
    this.nextId = 1;
    this.stopped = false;
  }

  start() {
    if (this.process) {
      return;
    }
    this.process = spawn(
      this.config.pythonBin,
      ["-u", path.join(AI_ENGINE_DIR, "backend", "python", "bridge.py")],
      {
        cwd: AI_ENGINE_DIR,
        stdio: ["pipe", "pipe", "pipe"],
      }
    );
    this.process.stdout.setEncoding("utf8");
    this.process.stdout.on("data", (chunk) => {
      this.buffer += chunk;
      let newlineIndex = this.buffer.indexOf("\n");
      while (newlineIndex !== -1) {
        const line = this.buffer.slice(0, newlineIndex).trim();
        this.buffer = this.buffer.slice(newlineIndex + 1);
        if (line) {
          this.handleLine(line);
        }
        newlineIndex = this.buffer.indexOf("\n");
      }
    });
    this.process.stderr.on("data", (chunk) => {
      // Keep stderr for debugging without failing requests.
      process.stderr.write(chunk);
    });
    this.process.on("exit", (code) => {
      const error = new Error(`Python bridge exited with code ${code}.`);
      for (const { reject } of this.pending.values()) {
        reject(error);
      }
      this.pending.clear();
      this.process = null;
      if (!this.stopped) {
        // Restart on unexpected exit.
        try {
          this.start();
        } catch {
          // Ignore restart failures; requests will surface the error.
        }
      }
    });
  }

  handleLine(line) {
    let payload;
    try {
      payload = JSON.parse(line);
    } catch {
      return;
    }
    const id = payload && payload.id;
    const waiter = this.pending.get(id);
    if (!waiter) {
      return;
    }
    this.pending.delete(id);
    if (payload.ok === false) {
      const error = new Error(payload.message || "Python bridge request failed.");
      error.code = payload.code || "python_error";
      error.status = payload.status || 500;
      waiter.reject(error);
    } else {
      waiter.resolve(payload);
    }
  }

  request(input) {
    if (!this.process) {
      this.start();
    }
    const id = this.nextId++;
    const body = { id, ...input };
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.process.stdin.write(JSON.stringify(body) + "\n", (error) => {
        if (error) {
          this.pending.delete(id);
          reject(error);
        }
      });
    });
  }

  async validateEvent(payload) {
    const response = await this.request({ action: "validate_event", payload });
    return { event: response.event };
  }

  async scoreEvent(payload) {
    const response = await this.request({ action: "score_event", payload });
    return {
      event: response.event,
      risk_assessment: response.risk_assessment,
    };
  }

  async recordAudit(dbPath, auditAction, entityType, entityId, details) {
    await this.request({
      action: "record_audit",
      db_path: dbPath,
      audit_action: auditAction,
      entity_type: entityType,
      entity_id: entityId,
      details: details || {},
    });
  }

  stop() {
    this.stopped = true;
    if (this.process) {
      this.process.kill();
      this.process = null;
    }
  }
}
