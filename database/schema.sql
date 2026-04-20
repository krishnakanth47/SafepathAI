-- SafePath AI — SQLite Database Schema
-- =========================================
-- Run once at startup via db_manager.py to initialise all tables.

PRAGMA journal_mode = WAL;          -- Write-Ahead Logging for concurrency
PRAGMA foreign_keys = ON;

-- -------------------------------------------------------------------------
-- GPS Log
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gps_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,               -- ISO-8601
    latitude    REAL    NOT NULL,
    longitude   REAL    NOT NULL,
    altitude_m  REAL,
    speed_kmh   REAL,
    heading_deg REAL,
    fix_quality INTEGER DEFAULT 0,              -- 0=no fix, 1=GPS, 2=DGPS
    satellites  INTEGER DEFAULT 0
);

-- -------------------------------------------------------------------------
-- Inspections  (one row per analysed frame segment)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS inspections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT    NOT NULL,
    gps_id              INTEGER REFERENCES gps_log(id),
    latitude            REAL,
    longitude           REAL,
    object_type         TEXT,                   -- e.g. road_sign, lane_marking
    confidence          REAL,
    distance_m          REAL,
    reflectivity_value  REAL,
    reflectivity_cat    TEXT,                   -- Good | Moderate | Poor | Critical
    irc_compliant       INTEGER DEFAULT 1,      -- 1 = compliant, 0 = non-compliant
    lighting_condition  TEXT,                   -- Daylight | Dusk | Night | Shadow
    ambient_lux         REAL,
    frame_luminance     REAL,
    raw_image_path      TEXT                    -- Optional saved frame path
);

-- -------------------------------------------------------------------------
-- Alerts
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    latitude        REAL,
    longitude       REAL,
    priority        TEXT NOT NULL,              -- CRITICAL | WARNING | INFO
    category        TEXT NOT NULL,              -- REFLECTIVITY | LIGHTING | HAZARD | SYSTEM
    message         TEXT NOT NULL,
    object_type     TEXT,
    distance_m      REAL,
    acknowledged    INTEGER DEFAULT 0
);

-- -------------------------------------------------------------------------
-- System Health Snapshots
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS system_health (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    cpu_pct         REAL,
    ram_pct         REAL,
    disk_pct        REAL,
    camera_ok       INTEGER,
    gps_ok          INTEGER,
    sensor_ok       INTEGER,
    temperature_c   REAL,                       -- SoC temperature (Pi/Jetson)
    uptime_s        REAL
);

-- -------------------------------------------------------------------------
-- Hazard Map Markers  (fed to Google Maps integration)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hazard_markers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    latitude    REAL NOT NULL,
    longitude   REAL NOT NULL,
    hazard_type TEXT NOT NULL,
    severity    TEXT NOT NULL,                  -- high | medium | low
    description TEXT,
    maps_url    TEXT                            -- Generated static-maps URL
);

-- Indices for common query patterns
CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_priority       ON alerts(priority);
CREATE INDEX IF NOT EXISTS idx_gps_log_timestamp     ON gps_log(timestamp);
