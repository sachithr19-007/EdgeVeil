import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const AI_ENGINE_DIR = path.resolve(__dirname, "..", "..");

function envInt(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === null || String(raw).trim() === "") {
    return fallback;
  }
  const value = Number.parseInt(String(raw), 10);
  if (!Number.isFinite(value)) {
    throw new Error(`Environment variable ${name} must be an integer, got ${raw}.`);
  }
  return value;
}

export function resolvePythonBin() {
  const candidates = [
    path.join(AI_ENGINE_DIR, ".venv", "Scripts", "python.exe"),
    path.join(AI_ENGINE_DIR, ".venv", "bin", "python"),
    path.join(AI_ENGINE_DIR, "venv", "Scripts", "python.exe"),
    path.join(AI_ENGINE_DIR, "venv", "bin", "python"),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return "python";
}

function resolveDbPath(raw) {
  if (!raw || String(raw).trim() === "") {
    return path.join(AI_ENGINE_DIR, "data", "edgeveil.db");
  }
  const value = String(raw).trim();
  return path.isAbsolute(value) ? value : path.resolve(AI_ENGINE_DIR, value);
}

export function loadConfig() {
  const maxBodyBytes = envInt("EDGEVEIL_API_MAX_BODY_BYTES", 65536);
  if (maxBodyBytes <= 0) {
    throw new Error("EDGEVEIL_API_MAX_BODY_BYTES must be positive.");
  }
  return {
    host: process.env.EDGEVEIL_API_HOST || "127.0.0.1",
    port: envInt("EDGEVEIL_API_PORT", 5000),
    maxBodyBytes,
    dbPath: resolveDbPath(process.env.EDGEVEIL_DATABASE_PATH),
    dbTimeoutMs: envInt("EDGEVEIL_DATABASE_TIMEOUT_MS", 5000),
    pythonBin: process.env.EDGEVEIL_PYTHON || resolvePythonBin(),
  };
}