export const EVENT_TYPES = [
  "PACKAGE_DELIVERED",
  "PACKAGE_REMOVED",
  "NIGHT_TIME_PRESENCE",
  "DOORSTEP_LOITERING",
  "NORMAL_VISITOR",
  "UNKNOWN_ACTIVITY",
];

export const RISK_CATEGORIES = ["LOW", "MODERATE", "HIGH", "CRITICAL"];

export function formatTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatFullTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString([], {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatClock(date) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDate(date) {
  return date.toLocaleDateString([], {
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

export function formatRelative(value, nowMs = Date.now()) {
  if (!value) return "-";
  const time = Date.parse(value);
  if (!Number.isFinite(time)) return String(value);
  const diffSeconds = Math.round((nowMs - time) / 1000);
  if (diffSeconds < 0) return "just now";
  if (diffSeconds < 60) return `${diffSeconds}s ago`;
  const minutes = Math.floor(diffSeconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}

export function sensorLabel(entry) {
  if (!entry) return "unknown";
  if (entry.stale) return "stale";
  return entry.active ? "active" : "inactive";
}

export function sensorTone(entry) {
  if (!entry) return "muted";
  if (entry.stale) return "coral";
  return entry.active ? "mint" : "muted";
}

export function riskTone(category) {
  const value = String(category || "").toUpperCase();
  if (value === "LOW") return "mint";
  if (value === "MODERATE") return "amber";
  if (value === "HIGH" || value === "CRITICAL") return "coral";
  return "muted";
}

export function riskLabel(category) {
  const value = String(category || "").toUpperCase();
  if (value === "LOW") return "Low";
  if (value === "MODERATE") return "Moderate";
  if (value === "HIGH") return "High";
  if (value === "CRITICAL") return "Critical";
  return "Unknown";
}

export function settingsToMap(settings) {
  const result = {};
  for (const item of settings || []) {
    result[item.key] = item.value;
  }
  return result;
}

export function isAlertEvent(event, risk) {
  if (!event) return false;
  if (event.event_type === "NIGHT_TIME_PRESENCE" || event.event_type === "DOORSTEP_LOITERING") {
    return true;
  }
  return Boolean(risk && (risk.risk_category === "HIGH" || risk.risk_category === "CRITICAL"));
}

export function findLatestRisk(risks) {
  if (!Array.isArray(risks) || risks.length === 0) return null;
  let best = risks[risks.length - 1];
  let bestTime = Date.parse(best?.assessment_timestamp || "");
  if (!Number.isFinite(bestTime)) return best;
  for (const risk of risks) {
    const time = Date.parse(risk?.assessment_timestamp || "");
    if (Number.isFinite(time) && time >= bestTime) {
      best = risk;
      bestTime = time;
    }
  }
  return best;
}

export function eventStatusTone(status) {
  const value = String(status || "").toLowerCase();
  if (value === "confirmed") return "mint";
  if (value === "unknown" || value === "insufficient_evidence" || value === "unsupported") return "amber";
  return "muted";
}

export function scoreText(score) {
  const number = Number(score);
  if (!Number.isFinite(number)) return "-";
  return Number.isInteger(number) ? String(number) : String(Math.round(number * 10) / 10);
}
