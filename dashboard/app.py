"""
SafePath AI — Flask Dashboard + REST API
==========================================
Serves the real-time monitoring dashboard and exposes REST endpoints
for external integrations.

Endpoints
---------
GET  /                        → Dashboard HTML
GET  /api/status              → Live system telemetry (JSON)
GET  /api/alerts              → Recent alerts (JSON)
GET  /api/inspections         → Recent inspections (JSON)
GET  /api/history             → Inspection history with pagination
GET  /api/hazards             → Hazard markers (GeoJSON)
GET  /api/health              → System health snapshot (JSON)
POST /api/alert/acknowledge   → Acknowledge an alert
POST /api/inspection          → (Internal) add an inspection record
WS   /                        → SocketIO for real-time telemetry push

Security
--------
API endpoints require the X-API-Token header to match API_TOKEN.
"""

import json
import functools
from datetime import datetime, timezone
from typing import Optional

from flask import Flask, jsonify, request, render_template, abort
from flask_socketio import SocketIO

from config.logging_config import get_logger
from config.settings import (
    SECRET_KEY,
    API_TOKEN,
    DASHBOARD_HOST,
    DASHBOARD_PORT,
    DASHBOARD_DEBUG,
    SYSTEM_NAME,
    SYSTEM_VERSION,
)
import database.db_manager as db

log = get_logger("dashboard.app")

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
app.config["SECRET_KEY"] = SECRET_KEY

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
    logger=False,
    engineio_logger=False,
)

# ---------------------------------------------------------------------------
# Module-level references (set by main.py via set_state())
# ---------------------------------------------------------------------------
_state: dict = {
    "gps":        {"latitude": 0.0, "longitude": 0.0, "speed_kmh": 0.0,
                   "satellites": 0, "signal_lost": True},
    "lighting":   {"condition": "Unknown", "lux": 0.0, "luminance": 0.0},
    "reflectivity": {"value": 0.0, "category": "Unknown", "irc_compliant": True},
    "detection":  {"object": "None", "confidence": 0.0, "distance_m": 0.0},
    "health":     {"cpu_pct": 0.0, "ram_pct": 0.0, "camera_ok": True,
                   "gps_ok": False, "temperature_c": 0.0},
    "fps":        0.0,
    "uptime_s":   0.0,
    "alert_count": 0,
}


def set_state(key: str, value) -> None:
    """Update a live-state field (called from main.py pipeline)."""
    _state[key] = value


def emit_alert(alert_dict: dict) -> None:
    """Push an alert to all connected dashboard clients."""
    socketio.emit("alert", alert_dict)
    _state["alert_count"] = _state.get("alert_count", 0) + 1


def emit_telemetry(data: dict) -> None:
    """Push a telemetry update to all connected clients."""
    socketio.emit("telemetry", data)


# ---------------------------------------------------------------------------
# Auth decorator
# ---------------------------------------------------------------------------

def require_token(f):
    """Verify X-API-Token header matches API_TOKEN."""
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = request.headers.get("X-API-Token", "")
        if token != API_TOKEN:
            abort(401, description="Invalid or missing API token.")
        return f(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------

@app.route("/")
def dashboard():
    """Render the main monitoring dashboard."""
    return render_template(
        "index.html",
        system_name=SYSTEM_NAME,
        version=SYSTEM_VERSION,
        api_token=API_TOKEN,
    )


# ---------------------------------------------------------------------------
# Routes — REST API
# ---------------------------------------------------------------------------

@app.route("/api/status", methods=["GET"])
def api_status():
    """Live system telemetry snapshot."""
    return jsonify({
        "system":    SYSTEM_NAME,
        "version":   SYSTEM_VERSION,
        "timestamp": _now(),
        "state":     _state,
        "stats":     db.summary_stats(),
    })


@app.route("/api/alerts", methods=["GET"])
def api_alerts():
    """Return recent alerts (newest first)."""
    limit    = min(int(request.args.get("limit", 50)), 500)
    priority = request.args.get("priority")
    alerts   = db.get_alerts(limit=limit, priority=priority)
    return jsonify({"alerts": alerts, "count": len(alerts)})


@app.route("/api/inspections", methods=["GET"])
def api_inspections():
    """Return recent inspection records."""
    limit  = min(int(request.args.get("limit", 100)), 1000)
    offset = int(request.args.get("offset", 0))
    data   = db.get_inspections(limit=limit, offset=offset)
    return jsonify({"inspections": data, "count": len(data)})


@app.route("/api/history", methods=["GET"])
def api_history():
    """Paginated inspection history."""
    page     = max(int(request.args.get("page", 1)), 1)
    per_page = min(int(request.args.get("per_page", 25)), 100)
    offset   = (page - 1) * per_page
    data     = db.get_inspections(limit=per_page, offset=offset)
    return jsonify({"page": page, "per_page": per_page,
                    "inspections": data})


@app.route("/api/hazards", methods=["GET"])
def api_hazards():
    """Return hazard markers as GeoJSON FeatureCollection."""
    markers = db.get_hazard_markers()
    features = []
    for m in markers:
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [m.get("longitude", 0), m.get("latitude", 0)],
            },
            "properties": {k: v for k, v in m.items()
                           if k not in ("latitude", "longitude")},
        })
    return jsonify({"type": "FeatureCollection", "features": features})


@app.route("/api/health", methods=["GET"])
def api_health():
    """System health snapshot from DB + live state."""
    return jsonify({
        "timestamp": _now(),
        "live":      _state.get("health", {}),
        "latest_db": db.latest_health(),
    })


@app.route("/api/alert/acknowledge", methods=["POST"])
@require_token
def api_acknowledge():
    """Acknowledge an alert by ID."""
    data = request.get_json(force=True)
    alert_id = data.get("id")
    if not alert_id:
        return jsonify({"error": "Missing 'id' field."}), 400
    db.acknowledge_alert(int(alert_id))
    return jsonify({"acknowledged": alert_id})


@app.route("/api/inspection", methods=["POST"])
@require_token
def api_add_inspection():
    """(Internal) Insert an inspection record from an external source."""
    data = request.get_json(force=True)
    try:
        row_id = db.insert_inspection(
            latitude          = float(data["latitude"]),
            longitude         = float(data["longitude"]),
            object_type       = data.get("object_type", "unknown"),
            confidence        = float(data.get("confidence", 0)),
            distance_m        = float(data.get("distance_m", 0)),
            reflectivity_value = float(data.get("reflectivity_value", 0)),
            reflectivity_cat  = data.get("reflectivity_cat", "Unknown"),
            irc_compliant     = bool(data.get("irc_compliant", True)),
            lighting_condition = data.get("lighting_condition", "Unknown"),
            ambient_lux       = float(data.get("ambient_lux", 0)),
            frame_luminance   = float(data.get("frame_luminance", 0)),
        )
        return jsonify({"id": row_id}), 201
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------------------------------------------
# SocketIO events
# ---------------------------------------------------------------------------

@socketio.on("connect")
def on_connect():
    log.debug("Dashboard client connected: %s", request.sid)
    # Push current state immediately on connect
    socketio.emit("telemetry", _state, to=request.sid)


@socketio.on("disconnect")
def on_disconnect():
    log.debug("Dashboard client disconnected: %s", request.sid)


@socketio.on("ping_client")
def on_ping(data):
    socketio.emit("pong_server", {"ts": _now()}, to=request.sid)


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(401)
def unauthorized(e):
    return jsonify(error=str(e.description)), 401

@app.errorhandler(404)
def not_found(e):
    return jsonify(error="Endpoint not found."), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify(error="Internal server error."), 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_dashboard():
    """Start the Flask-SocketIO server (blocking)."""
    log.info("Dashboard starting on http://%s:%d", DASHBOARD_HOST, DASHBOARD_PORT)
    socketio.run(
        app,
        host=DASHBOARD_HOST,
        port=DASHBOARD_PORT,
        debug=DASHBOARD_DEBUG,
        use_reloader=False,   # Disable reloader in embedded context
        log_output=False,
    )
