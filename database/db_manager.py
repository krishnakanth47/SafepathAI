"""
SafePath AI — Database Manager
================================
Thread-safe SQLite CRUD layer with connection pooling via a per-thread
connection strategy.  All public methods accept plain Python types and
return plain dicts / lists.
"""

import sqlite3
import threading
import datetime
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.settings import DATABASE_PATH

log = get_logger("database.manager")

# ---------------------------------------------------------------------------
# Thread-local connection pool (one connection per thread)
# ---------------------------------------------------------------------------
_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    """Return (or create) a per-thread SQLite connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL;")
        _local.conn.execute("PRAGMA foreign_keys=ON;")
    return _local.conn


def _execute(sql: str, params: tuple = (), *, fetch: str = "none") -> Any:
    """
    Execute *sql* with *params* and return results.

    fetch:
      'none'  → commit and return lastrowid
      'one'   → fetchone() → dict | None
      'all'   → fetchall() → list[dict]
    """
    conn = _get_conn()
    try:
        cur = conn.execute(sql, params)
        if fetch == "none":
            conn.commit()
            return cur.lastrowid
        elif fetch == "one":
            row = cur.fetchone()
            return dict(row) if row else None
        elif fetch == "all":
            return [dict(r) for r in cur.fetchall()]
    except sqlite3.Error as exc:
        log.error("DB error: %s | SQL: %s | params: %s", exc, sql, params)
        conn.rollback()
        raise


# ---------------------------------------------------------------------------
# Schema Initialisation
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create all tables from schema.sql (idempotent)."""
    schema_path = Path(__file__).parent / "schema.sql"
    if not schema_path.exists():
        log.error("schema.sql not found at %s", schema_path)
        return

    conn = _get_conn()
    with open(schema_path, "r", encoding="utf-8") as f:
        sql_script = f.read()

    # Filter out comment-only lines and split on semicolons
    statements = [s.strip() for s in sql_script.split(";") if s.strip()]
    for stmt in statements:
        try:
            conn.execute(stmt)
        except sqlite3.Error as exc:
            log.warning("Schema stmt skipped (%s): %.80s", exc, stmt)
    conn.commit()
    log.info("Database initialised at %s", DATABASE_PATH)


# ---------------------------------------------------------------------------
# GPS Log
# ---------------------------------------------------------------------------

def insert_gps(latitude: float, longitude: float, altitude_m: float = 0.0,
               speed_kmh: float = 0.0, heading_deg: float = 0.0,
               fix_quality: int = 0, satellites: int = 0) -> int:
    """Insert a GPS record and return its row ID."""
    return _execute(
        """INSERT INTO gps_log
           (timestamp, latitude, longitude, altitude_m, speed_kmh,
            heading_deg, fix_quality, satellites)
           VALUES (?,?,?,?,?,?,?,?)""",
        (_ts(), latitude, longitude, altitude_m, speed_kmh,
         heading_deg, fix_quality, satellites),
    )


def latest_gps() -> dict | None:
    """Return the most recently logged GPS position."""
    return _execute(
        "SELECT * FROM gps_log ORDER BY id DESC LIMIT 1", fetch="one"
    )


# ---------------------------------------------------------------------------
# Inspections
# ---------------------------------------------------------------------------

def insert_inspection(
    latitude: float, longitude: float,
    object_type: str, confidence: float,
    distance_m: float,
    reflectivity_value: float, reflectivity_cat: str,
    irc_compliant: bool,
    lighting_condition: str,
    ambient_lux: float, frame_luminance: float,
    gps_id: int | None = None,
    raw_image_path: str | None = None,
) -> int:
    return _execute(
        """INSERT INTO inspections
           (timestamp, gps_id, latitude, longitude, object_type, confidence,
            distance_m, reflectivity_value, reflectivity_cat, irc_compliant,
            lighting_condition, ambient_lux, frame_luminance, raw_image_path)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_ts(), gps_id, latitude, longitude, object_type, confidence,
         distance_m, reflectivity_value, reflectivity_cat,
         int(irc_compliant), lighting_condition, ambient_lux,
         frame_luminance, raw_image_path),
    )


def get_inspections(limit: int = 100, offset: int = 0) -> list[dict]:
    return _execute(
        "SELECT * FROM inspections ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset), fetch="all",
    )


def get_non_compliant(limit: int = 50) -> list[dict]:
    return _execute(
        "SELECT * FROM inspections WHERE irc_compliant=0 ORDER BY id DESC LIMIT ?",
        (limit,), fetch="all",
    )


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

def insert_alert(priority: str, category: str, message: str,
                 latitude: float = 0.0, longitude: float = 0.0,
                 object_type: str = "", distance_m: float = 0.0) -> int:
    return _execute(
        """INSERT INTO alerts
           (timestamp, latitude, longitude, priority, category, message,
            object_type, distance_m)
           VALUES (?,?,?,?,?,?,?,?)""",
        (_ts(), latitude, longitude, priority, category, message,
         object_type, distance_m),
    )


def get_alerts(limit: int = 50, priority: str | None = None) -> list[dict]:
    if priority:
        return _execute(
            "SELECT * FROM alerts WHERE priority=? ORDER BY id DESC LIMIT ?",
            (priority, limit), fetch="all",
        )
    return _execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
        (limit,), fetch="all",
    )


def acknowledge_alert(alert_id: int) -> None:
    _execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))


# ---------------------------------------------------------------------------
# System Health
# ---------------------------------------------------------------------------

def insert_health(cpu_pct: float, ram_pct: float, disk_pct: float,
                  camera_ok: bool, gps_ok: bool, sensor_ok: bool,
                  temperature_c: float = 0.0, uptime_s: float = 0.0) -> int:
    return _execute(
        """INSERT INTO system_health
           (timestamp, cpu_pct, ram_pct, disk_pct, camera_ok, gps_ok,
            sensor_ok, temperature_c, uptime_s)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (_ts(), cpu_pct, ram_pct, disk_pct, int(camera_ok), int(gps_ok),
         int(sensor_ok), temperature_c, uptime_s),
    )


def latest_health() -> dict | None:
    return _execute(
        "SELECT * FROM system_health ORDER BY id DESC LIMIT 1", fetch="one"
    )


# ---------------------------------------------------------------------------
# Hazard Markers
# ---------------------------------------------------------------------------

def insert_hazard(latitude: float, longitude: float, hazard_type: str,
                  severity: str, description: str = "",
                  maps_url: str = "") -> int:
    return _execute(
        """INSERT INTO hazard_markers
           (timestamp, latitude, longitude, hazard_type, severity,
            description, maps_url)
           VALUES (?,?,?,?,?,?,?)""",
        (_ts(), latitude, longitude, hazard_type, severity, description, maps_url),
    )


def get_hazard_markers(limit: int = 200) -> list[dict]:
    return _execute(
        "SELECT * FROM hazard_markers ORDER BY id DESC LIMIT ?",
        (limit,), fetch="all",
    )


# ---------------------------------------------------------------------------
# Dashboard summary statistics
# ---------------------------------------------------------------------------

def summary_stats() -> dict:
    """Return aggregate counts for the dashboard."""
    total_inspections = (_execute(
        "SELECT COUNT(*) as c FROM inspections", fetch="one") or {}).get("c", 0)
    non_compliant = (_execute(
        "SELECT COUNT(*) as c FROM inspections WHERE irc_compliant=0",
        fetch="one") or {}).get("c", 0)
    total_alerts = (_execute(
        "SELECT COUNT(*) as c FROM alerts", fetch="one") or {}).get("c", 0)
    critical_alerts = (_execute(
        "SELECT COUNT(*) as c FROM alerts WHERE priority='CRITICAL'",
        fetch="one") or {}).get("c", 0)
    total_hazards = (_execute(
        "SELECT COUNT(*) as c FROM hazard_markers", fetch="one") or {}).get("c", 0)

    return {
        "total_inspections": total_inspections,
        "non_compliant": non_compliant,
        "compliance_pct": round(
            (total_inspections - non_compliant) / max(total_inspections, 1) * 100, 1
        ),
        "total_alerts": total_alerts,
        "critical_alerts": critical_alerts,
        "total_hazards": total_hazards,
    }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
