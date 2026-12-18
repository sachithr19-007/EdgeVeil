import { useMemo, useState } from "react";
import { EmptyState } from "./Badges";

const PERIODS = [
  { key: "24h", label: "24H", hours: 24, bins: 24, tickLabel: "24 hours" },
  { key: "7d", label: "7D", hours: 24 * 7, bins: 28, tickLabel: "7 days" },
  { key: "30d", label: "30D", hours: 24 * 30, bins: 30, tickLabel: "30 days" },
];

const W = 760;
const H = 240;
const PAD_L = 36;
const PAD_R = 16;
const PAD_T = 18;
const PAD_B = 34;

function binLabel(date, period, binMs) {
  const end = new Date(date.getTime() + binMs);
  if (period.key === "24h") {
    const fmt = (d) => d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    return `${fmt(date)} – ${fmt(end)}`;
  }
  if (period.key === "7d") {
    const fmt = (d) => d.toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });
    return `${fmt(date)} – ${fmt(end)}`;
  }
  return date.toLocaleDateString([], { day: "numeric", month: "short" });
}

function axisLabel(date, period) {
  if (period.key === "24h") {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { day: "numeric", month: "short" });
}

function smoothPath(points) {
  if (points.length === 0) return "";
  if (points.length === 1) return `M ${points[0].x} ${points[0].y}`;
  let d = `M ${points[0].x} ${points[0].y}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[i - 1] || points[i];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[i + 2] || p2;
    const c1x = p1.x + (p2.x - p0.x) / 6;
    const c1y = p1.y + (p2.y - p0.y) / 6;
    const c2x = p2.x - (p3.x - p1.x) / 6;
    const c2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${c1x} ${c1y}, ${c2x} ${c2y}, ${p2.x} ${p2.y}`;
  }
  return d;
}

export default function ActivityChart({ events, nowMs }) {
  const [periodKey, setPeriodKey] = useState("24h");
  const [hoverIndex, setHoverIndex] = useState(null);
  const period = PERIODS.find((item) => item.key === periodKey) || PERIODS[0];

  const model = useMemo(() => {
    const windowMs = period.hours * 3600 * 1000;
    const endMs = nowMs;
    const startMs = endMs - windowMs;
    const binMs = windowMs / period.bins;
    const counts = new Array(period.bins).fill(0);
    let total = 0;
    for (const event of events || []) {
      const time = Date.parse(event?.start_timestamp || "");
      if (!Number.isFinite(time) || time < startMs || time > endMs) continue;
      const index = Math.min(period.bins - 1, Math.max(0, Math.floor((time - startMs) / binMs)));
      counts[index] += 1;
      total += 1;
    }
    const maxCount = Math.max(1, ...counts);
    const plotW = W - PAD_L - PAD_R;
    const plotH = H - PAD_T - PAD_B;
    const points = counts.map((count, index) => ({
      x: PAD_L + (index / (period.bins - 1)) * plotW,
      y: PAD_T + (1 - count / maxCount) * plotH,
      count,
      start: new Date(startMs + index * binMs),
    }));
    const ticks = [...new Set([0, Math.round(maxCount / 2), maxCount])];
    const labelIndexes = [...new Set([0, Math.round((period.bins - 1) / 3), Math.round(((period.bins - 1) * 2) / 3), period.bins - 1])];
    return { counts, total, maxCount, points, ticks, labelIndexes, binMs, startMs, plotH, plotW };
  }, [events, nowMs, period]);

  const line = smoothPath(model.points);
  const area =
    model.points.length > 0
      ? `${line} L ${model.points[model.points.length - 1].x} ${H - PAD_B} L ${model.points[0].x} ${H - PAD_B} Z`
      : "";
  const hovered = hoverIndex !== null ? model.points[hoverIndex] : null;

  function handlePointerMove(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    const xInSvg = ratio * W;
    const plotRatio = Math.min(1, Math.max(0, (xInSvg - PAD_L) / model.plotW));
    setHoverIndex(Math.round(plotRatio * (period.bins - 1)));
  }

  return (
    <article className="card chart-card">
      <div className="panel-head">
        <div>
          <h2>Event Activity</h2>
          <p className="panel-sub">Detected events over the selected period</p>
        </div>
        <div className="segmented" role="group" aria-label="Chart period">
          {PERIODS.map((item) => (
            <button
              key={item.key}
              className={item.key === periodKey ? "active" : ""}
              onClick={() => {
                setPeriodKey(item.key);
                setHoverIndex(null);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {model.total === 0 ? (
        <div className="chart-empty">
          <EmptyState
            title="No event activity in this period"
            text={`No events recorded in the last ${period.tickLabel}. The chart shows only events stored by the backend.`}
          />
        </div>
      ) : (
        <div
          className="chart-wrap"
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoverIndex(null)}
        >
          <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="Event activity over time">
            <defs>
              <linearGradient id="activity-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#58e0a8" stopOpacity="0.26" />
                <stop offset="100%" stopColor="#58e0a8" stopOpacity="0" />
              </linearGradient>
            </defs>

            {model.ticks.map((tick) => {
              const y = PAD_T + (1 - tick / model.maxCount) * model.plotH;
              return (
                <g key={tick}>
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={y}
                    y2={y}
                    stroke="#1f2725"
                    strokeWidth="1"
                    strokeDasharray={tick === 0 ? undefined : "3 5"}
                  />
                  <text x={PAD_L - 10} y={y + 4} textAnchor="end" className="chart-axis-text">
                    {tick}
                  </text>
                </g>
              );
            })}

            {model.labelIndexes.map((index) => {
              const point = model.points[index];
              if (!point) return null;
              return (
                <text
                  key={index}
                  x={point.x}
                  y={H - 10}
                  textAnchor={index === 0 ? "start" : index === period.bins - 1 ? "end" : "middle"}
                  className="chart-axis-text"
                >
                  {axisLabel(point.start, period)}
                </text>
              );
            })}

            <path d={area} fill="url(#activity-fill)" />
            <path
              d={line}
              fill="none"
              stroke="#dff8ee"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />

            {hovered && (
              <g>
                <line
                  x1={hovered.x}
                  x2={hovered.x}
                  y1={PAD_T}
                  y2={H - PAD_B}
                  stroke="#3a4744"
                  strokeWidth="1"
                  strokeDasharray="3 4"
                />
                <circle cx={hovered.x} cy={hovered.y} r="4.5" fill="#111414" stroke="#58e0a8" strokeWidth="2" />
              </g>
            )}
          </svg>

          {hovered && (
            <div
              className="chart-tooltip"
              style={{
                left: `${(hovered.x / W) * 100}%`,
                top: `${(hovered.y / H) * 100}%`,
              }}
            >
              <span className="tooltip-time">{binLabel(hovered.start, period, model.binMs)}</span>
              <strong>
                {hovered.count} {hovered.count === 1 ? "event" : "events"}
              </strong>
            </div>
          )}
        </div>
      )}
    </article>
  );
}
