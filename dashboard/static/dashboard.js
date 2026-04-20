/**
 * SafePath AI — Dashboard JavaScript
 * =====================================
 * Real-time telemetry and alert rendering via Socket.IO.
 * REST API polling for history and stats.
 */

"use strict";

// ── Constants ────────────────────────────────────────────────────────────────
const API_TOKEN = window.SAFEPATH_TOKEN || "";
const API_HEADERS = { "X-API-Token": API_TOKEN, "Content-Type": "application/json" };
const MAX_ALERT_ROWS = 50;
const HISTORY_POLL_MS = 15_000;
const STATS_POLL_MS   = 8_000;

// ── Socket.IO ────────────────────────────────────────────────────────────────
const socket = io({ transports: ["websocket", "polling"] });

socket.on("connect", () => {
  setConnectionStatus(true);
});

socket.on("disconnect", () => {
  setConnectionStatus(false);
});

socket.on("telemetry", (data) => {
  updateTelemetry(data);
});

socket.on("alert", (alert) => {
  prependAlert(alert);
});

// ── Clock ─────────────────────────────────────────────────────────────────────
function tickClock() {
  document.getElementById("nav-clock").textContent =
    new Date().toLocaleTimeString("en-IN", { hour12: false });
}
setInterval(tickClock, 1000);
tickClock();

// ── Connection status ─────────────────────────────────────────────────────────
function setConnectionStatus(connected) {
  const dot   = document.getElementById("conn-dot");
  const label = document.getElementById("conn-label");
  dot.className   = "status-dot " + (connected ? "connected" : "disconnected");
  label.textContent = connected ? "Live" : "Disconnected";
}

// ── Telemetry rendering ───────────────────────────────────────────────────────
function updateTelemetry(data) {
  // GPS
  const gps = data.gps || {};
  const lat = (gps.latitude  || 0).toFixed(6);
  const lon = (gps.longitude || 0).toFixed(6);
  setText("gps-coords", `${lat}°N, ${lon}°E`);
  setText("gps-speed",  `${(gps.speed_kmh || 0).toFixed(1)} km/h`);
  setText("gps-sats",   gps.satellites ?? "—");
  const gpsBadge = document.getElementById("gps-badge");
  if (gps.signal_lost) {
    setBadge(gpsBadge, "NO FIX", "");
  } else {
    setBadge(gpsBadge, "FIX OK", "badge-good");
  }

  // Reflectivity
  const ref = data.reflectivity || {};
  const refVal = (ref.value || 0);
  setText("ref-value", refVal ? `${(refVal * 100).toFixed(1)} %` : "—");
  setBar("ref-bar", refVal * 100, refColour(ref.category));
  const refBadge = document.getElementById("ref-badge");
  const cat = ref.category || "—";
  setBadge(refBadge, cat, catBadgeClass(cat));
  setText("ref-irc", ref.irc_compliant ? "✅ Yes" : "⚠️ No");

  // Lighting
  const light = data.lighting || {};
  const cond = light.condition || "—";
  setText("light-cond", cond);
  setText("light-lux",  light.lux  ? `${light.lux.toFixed(0)} lx` : "N/A");
  setText("light-lum",  light.luminance ? light.luminance.toFixed(1) : "—");
  const lbadge = document.getElementById("light-badge");
  setBadge(lbadge, cond, lightBadgeClass(cond));

  // Detection
  const det = data.detection || {};
  setText("det-object", det.object || "No object");
  setText("det-conf",   det.confidence ? `${(det.confidence * 100).toFixed(0)}%` : "—");
  setText("det-dist",   det.distance_m ? `${det.distance_m.toFixed(1)} m` : "—");
  const detBadge = document.getElementById("det-badge");
  if (det.object && det.object !== "No object" && det.object !== "None") {
    setBadge(detBadge, "ACTIVE", "badge-moderate");
  } else {
    setBadge(detBadge, "IDLE", "");
  }

  // Health
  const health = data.health || {};
  const cpu = health.cpu_pct || 0;
  const ram = health.ram_pct || 0;
  setText("health-cpu",  `${cpu.toFixed(1)}%`);
  setText("health-ram",  `${ram.toFixed(1)}%`);
  setText("health-temp", health.temperature_c ? `${health.temperature_c.toFixed(1)}°C` : "—");
  setText("health-cam",  health.camera_ok ? "✅ OK" : "❌ Fail");
  setText("health-fps",  data.fps ? `${data.fps.toFixed(1)} fps` : "—");
  setMiniBar("cpu-bar", cpu);
  setMiniBar("ram-bar", ram);
  const hbadge = document.getElementById("health-badge");
  const healthOk = health.camera_ok && cpu < 85 && ram < 80;
  setBadge(hbadge, healthOk ? "OK" : "WARN", healthOk ? "badge-good" : "badge-poor");
}

// ── Alert feed ────────────────────────────────────────────────────────────────
let alertCount = 0;

function prependAlert(alert) {
  const feed = document.getElementById("alert-feed");

  // Remove placeholder
  const ph = feed.querySelector(".alert-placeholder");
  if (ph) ph.remove();

  alertCount++;
  if (alertCount > MAX_ALERT_ROWS) {
    feed.removeChild(feed.lastChild);
  }

  const ts = alert.timestamp
    ? new Date(alert.timestamp).toLocaleTimeString("en-IN", { hour12: false })
    : "--:--:--";
  const priority = alert.priority || "INFO";
  const meta = [
    alert.category,
    alert.object_type ? `obj: ${alert.object_type}` : null,
    alert.distance_m  ? `${alert.distance_m.toFixed(1)} m` : null,
    alert.latitude    ? `(${alert.latitude.toFixed(4)}, ${alert.longitude.toFixed(4)})` : null,
  ].filter(Boolean).join(" | ");

  const el = document.createElement("div");
  el.className = `alert-item ${priority}`;
  el.innerHTML = `
    <span class="alert-priority">${escHtml(priority)}</span>
    <div class="alert-body">
      <div class="alert-msg">${escHtml(alert.message || "")}</div>
      <div class="alert-meta">${escHtml(ts)} &mdash; ${escHtml(meta)}</div>
    </div>`;
  feed.prepend(el);
}

document.getElementById("clear-alerts-btn").addEventListener("click", () => {
  document.getElementById("alert-feed").innerHTML =
    '<div class="alert-placeholder">Alert feed cleared.</div>';
  alertCount = 0;
});

// ── History table ─────────────────────────────────────────────────────────────
async function fetchHistory() {
  try {
    const res  = await fetch("/api/history?per_page=30", { headers: API_HEADERS });
    const data = await res.json();
    renderHistory(data.inspections || []);
  } catch (e) {
    console.warn("History fetch failed:", e);
  }
}

function renderHistory(rows) {
  const tbody = document.getElementById("history-body");
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="text-center muted">No inspections yet.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(r => {
    const ts  = r.timestamp ? new Date(r.timestamp).toLocaleTimeString("en-IN", { hour12: false }) : "—";
    const cat  = r.reflectivity_cat || "—";
    const irc  = r.irc_compliant ? "✅" : "❌";
    const pill = `<span class="pill pill-${catPillClass(cat)}">${escHtml(cat)}</span>`;
    const ref  = r.reflectivity_value != null ? `${(r.reflectivity_value * 100).toFixed(1)}%` : "—";
    return `<tr>
      <td>${escHtml(ts)}</td>
      <td>${escHtml(r.object_type || "—")}</td>
      <td>${ref}</td>
      <td>${pill}</td>
      <td>${irc}</td>
      <td>${escHtml(r.lighting_condition || "—")}</td>
      <td>${r.distance_m != null ? r.distance_m.toFixed(1) : "—"}</td>
      <td>${r.latitude  != null ? r.latitude.toFixed(5) : "—"}</td>
      <td>${r.longitude != null ? r.longitude.toFixed(5) : "—"}</td>
    </tr>`;
  }).join("");
}

document.getElementById("refresh-history-btn").addEventListener("click", fetchHistory);

// ── Stats update ──────────────────────────────────────────────────────────────
async function fetchStats() {
  try {
    const res  = await fetch("/api/status");
    const data = await res.json();
    const s    = data.stats || {};
    setText("stat-inspections", s.total_inspections ?? 0);
    setText("stat-compliance",  s.compliance_pct != null ? `${s.compliance_pct}%` : "—");
    setText("stat-alerts",      s.total_alerts  ?? 0);
    setText("stat-critical",    s.critical_alerts ?? 0);
    setText("stat-hazards",     s.total_hazards ?? 0);
  } catch (e) {
    // silent
  }
}

// ── Map link ──────────────────────────────────────────────────────────────────
function updateMapLink(lat, lon) {
  if (!lat || !lon) return;
  const el = document.getElementById("maps-link");
  el.href = `https://www.google.com/maps/search/?api=1&query=${lat},${lon}`;
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setBadge(el, text, cls) {
  if (!el) return;
  el.textContent = text;
  el.className = "kpi-badge " + (cls || "");
}

function setBar(id, pct, colour) {
  const el = document.getElementById(id);
  if (!el) return;
  el.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
  el.style.background = colour || "var(--accent-blue)";
}

function setMiniBar(id, pct) {
  const el = document.getElementById(id);
  if (!el) return;
  el.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
  el.className = "mini-bar" + (pct > 85 ? " crit" : pct > 65 ? " warn" : "");
}

function refColour(cat) {
  const m = { Good: "#22c55e", Moderate: "#eab308", Poor: "#f97316", Critical: "#ef4444" };
  return m[cat] || "var(--accent-blue)";
}

function catBadgeClass(cat) {
  const m = { Good: "badge-good", Moderate: "badge-moderate", Poor: "badge-poor", Critical: "badge-critical" };
  return m[cat] || "";
}

function catPillClass(cat) {
  const m = { Good: "good", Moderate: "moderate", Poor: "poor", Critical: "critical" };
  return m[cat] || "good";
}

function lightBadgeClass(cond) {
  if (cond === "Daylight") return "badge-good";
  if (cond === "Dusk")     return "badge-moderate";
  if (cond === "Shadow")   return "badge-poor";
  if (cond === "Night")    return "badge-critical";
  return "";
}

function escHtml(str) {
  return String(str).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);
}

// ── Init ──────────────────────────────────────────────────────────────────────
(function init() {
  fetchHistory();
  fetchStats();
  setInterval(fetchHistory, HISTORY_POLL_MS);
  setInterval(fetchStats,   STATS_POLL_MS);
})();
