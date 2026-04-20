"""
SafePath AI — Main Orchestrator
=================================
Entry point for the SafePath AI road safety monitoring system.

Starts all subsystem threads and connects them via callbacks:
  CameraCapture → RoadDetector → ReflectivityAnalyzer
                → DistanceEstimator → AlertSystem
  GPSModule     → AlertSystem
  LightingDetector → AlertSystem
  HealthMonitor → AlertSystem + DB
  Flask Dashboard (background thread)

The main loop runs the computer-vision pipeline at up to TARGET_FPS.

Usage
-----
    python main.py                  # Full system (GPS simulation on PC)
    python main.py --demo           # Demo mode with synthetic video
    python main.py --no-dashboard   # Headless / CLI only
"""

import argparse
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Ensure project root is on the Python path ──────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.logging_config import setup_logging, get_logger
from config.settings import (
    LOG_LEVEL, DASHBOARD_HOST, DASHBOARD_PORT,
    SYSTEM_NAME, SYSTEM_VERSION,
)

# Initialise logging before any other imports
_root_log = setup_logging(log_level=LOG_LEVEL)
log = get_logger("main")

# ── Module imports (after path setup) ──────────────────────────────────────
import database.db_manager as db
from camera.capture              import CameraCapture
from ai_detection.detector       import RoadDetector
from retro_reflectivity.reflectivity import ReflectivityAnalyzer
from gps.gps_module              import GPSModule
from lighting.lighting           import LightingDetector
from distance.distance_estimator import DistanceEstimator
from alerts.alert_system         import AlertSystem
from utils.health_monitor        import HealthMonitor
from maps.maps_integration       import MapsIntegration
import dashboard.app as dash_app

# ── Graceful shutdown event ─────────────────────────────────────────────────
_shutdown = threading.Event()


def _signal_handler(sig, frame):
    log.info("Shutdown signal received (%s). Stopping…", sig)
    _shutdown.set()


signal.signal(signal.SIGINT,  _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ══════════════════════════════════════════════════════════════════════════════
# SafePathSystem  — top-level orchestrator
# ══════════════════════════════════════════════════════════════════════════════

class SafePathSystem:
    """Initialises, connects, and manages all SafePath AI subsystems."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self._start_time = time.monotonic()

        log.info("=" * 60)
        log.info("  %s  v%s  starting up", SYSTEM_NAME, SYSTEM_VERSION)
        log.info("=" * 60)

        # ── Database ────────────────────────────────────────────────────────
        db.init_db()

        # ── Alert System (start first; others depend on it) ─────────────────
        self.alert_system = AlertSystem(
            socketio_emit = dash_app.emit_alert,
            db_insert     = db.insert_alert,
            tts_enabled   = False,
        )
        self.alert_system.start()

        # ── Camera ──────────────────────────────────────────────────────────
        cam_source = args.camera if not args.demo else self._demo_video()
        self.camera = CameraCapture(source=cam_source)
        self.camera.start()

        # ── AI Detector ─────────────────────────────────────────────────────
        self.detector = RoadDetector()

        # ── Retro-Reflectivity Analyser ──────────────────────────────────────
        self.reflectivity_analyzer = ReflectivityAnalyzer()

        # ── GPS ─────────────────────────────────────────────────────────────
        self.gps = GPSModule(simulate=args.demo or args.gps_sim)
        self.gps.start()

        # ── Lighting ────────────────────────────────────────────────────────
        self.lighting = LightingDetector(
            alert_callback=lambda prio, msg: self.alert_system.trigger(
                prio, "LIGHTING", msg
            )
        )

        # ── Distance Estimator ───────────────────────────────────────────────
        self.distance_est = DistanceEstimator(
            alert_callback=lambda prio, msg: self.alert_system.trigger(
                prio, "HAZARD", msg,
                latitude=self.gps.get_position().latitude,
                longitude=self.gps.get_position().longitude,
            )
        )

        # ── Maps Integration ─────────────────────────────────────────────────
        self.maps = MapsIntegration()

        # ── Health Monitor ───────────────────────────────────────────────────
        self.health_monitor = HealthMonitor(
            alert_callback=lambda prio, msg: self.alert_system.trigger(
                prio, "HEALTH", msg
            ),
            db_callback=lambda m: db.insert_health(
                cpu_pct       = m["cpu_pct"],
                ram_pct       = m["ram_pct"],
                disk_pct      = m["disk_pct"],
                camera_ok     = m["camera_ok"],
                gps_ok        = m["gps_ok"],
                sensor_ok     = m["sensor_ok"],
                temperature_c = m["temperature_c"],
                uptime_s      = m["uptime_s"],
            ),
            socketio_emit=lambda m: dash_app.set_state("health", m),
        )
        self.health_monitor.start()

    # ------------------------------------------------------------------
    # Main pipeline loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Blocking main loop — process frames until shutdown."""
        log.info("Pipeline loop started. Access dashboard at http://%s:%d",
                 DASHBOARD_HOST, DASHBOARD_PORT)

        frame_count   = 0
        fps_timer     = time.monotonic()
        actual_fps    = 0.0
        db_throttle   = 0        # Only persist every N frames

        while not _shutdown.is_set():
            t0 = time.perf_counter()

            # ── Grab frame ────────────────────────────────────────────────
            frame = self.camera.get_frame()
            self.health_monitor.set_camera_ok(self.camera.is_alive_flag)

            if frame is None:
                time.sleep(0.05)
                continue

            # ── GPS ───────────────────────────────────────────────────────
            pos = self.gps.get_position()
            self.health_monitor.set_gps_ok(not self.gps.signal_lost)

            # ── Lighting ─────────────────────────────────────────────────
            light_result = self.lighting.analyse(frame)

            # ── Object detection ──────────────────────────────────────────
            detections = self.detector.detect(frame)

            # ── Process each detection ────────────────────────────────────
            best_detection  = None
            best_ref_result = None
            best_dist_est   = None

            for det in detections:
                if not det.is_road_safety:
                    continue      # Focus on road-safety objects

                # Distance
                dist_est = self.distance_est.estimate(det)

                # Reflectivity
                ref_result = self.reflectivity_analyzer.analyse(
                    frame, det, distance_m=dist_est.distance_m
                )

                # Alert on poor reflectivity
                if not ref_result.irc_compliant:
                    self.alert_system.trigger(
                        "WARNING" if ref_result.category.value != "Critical" else "CRITICAL",
                        "REFLECTIVITY",
                        (f"{det.label} retro-reflectivity {ref_result.category.value}"
                         f" ({ref_result.value:.0%}) — below IRC minimum."),
                        latitude    = pos.latitude,
                        longitude   = pos.longitude,
                        object_type = det.label,
                        distance_m  = dist_est.distance_m,
                    )

                    # Log hazard to maps
                    if ref_result.category.value == "Critical":
                        report = self.maps.build_report(
                            pos.latitude, pos.longitude,
                            hazard_type = "poor_reflectivity",
                            severity    = "high",
                            description = f"{det.label} — {ref_result.category.value}",
                        )
                        db.insert_hazard(
                            pos.latitude, pos.longitude,
                            hazard_type = "poor_reflectivity",
                            severity    = "high",
                            description = report.description,
                            maps_url    = report.maps_url,
                        )

                # Track best (highest confidence) for dashboard
                if best_detection is None or det.confidence > best_detection.confidence:
                    best_detection  = det
                    best_ref_result = ref_result
                    best_dist_est   = dist_est

            # ── Database (throttled) ──────────────────────────────────────
            db_throttle += 1
            if db_throttle >= 30 and best_detection is not None:
                db_throttle = 0
                gps_id = db.insert_gps(
                    pos.latitude, pos.longitude,
                    altitude_m  = pos.altitude_m,
                    speed_kmh   = pos.speed_kmh,
                    heading_deg = pos.heading_deg,
                    fix_quality = pos.fix_quality,
                    satellites  = pos.satellites,
                )
                db.insert_inspection(
                    latitude          = pos.latitude,
                    longitude         = pos.longitude,
                    object_type       = best_detection.label,
                    confidence        = best_detection.confidence,
                    distance_m        = best_dist_est.distance_m,
                    reflectivity_value = best_ref_result.value,
                    reflectivity_cat  = best_ref_result.category.value,
                    irc_compliant     = best_ref_result.irc_compliant,
                    lighting_condition = light_result.condition.value,
                    ambient_lux       = light_result.lux,
                    frame_luminance   = light_result.frame_luminance,
                    gps_id            = gps_id,
                )

            # ── FPS calculation ───────────────────────────────────────────
            frame_count += 1
            if frame_count >= 30:
                elapsed    = time.monotonic() - fps_timer
                actual_fps = frame_count / elapsed
                frame_count = 0
                fps_timer   = time.monotonic()

            # ── Dashboard state push ──────────────────────────────────────
            dash_app.set_state("gps", {
                "latitude":   pos.latitude,
                "longitude":  pos.longitude,
                "speed_kmh":  pos.speed_kmh,
                "satellites": pos.satellites,
                "signal_lost": self.gps.signal_lost,
            })
            dash_app.set_state("lighting", {
                "condition": light_result.condition.value,
                "lux":       light_result.lux,
                "luminance": light_result.frame_luminance,
            })
            if best_ref_result:
                dash_app.set_state("reflectivity", {
                    "value":        best_ref_result.value,
                    "category":     best_ref_result.category.value,
                    "irc_compliant": best_ref_result.irc_compliant,
                })
            if best_detection:
                dash_app.set_state("detection", {
                    "object":     best_detection.label,
                    "confidence": best_detection.confidence,
                    "distance_m": best_dist_est.distance_m if best_dist_est else 0.0,
                })
            dash_app.set_state("fps", actual_fps)
            dash_app.set_state("uptime_s", time.monotonic() - self._start_time)
            dash_app.emit_telemetry(dash_app._state)

            # ── Frame-rate cap (target 15+ FPS) ───────────────────────────
            elapsed_frame = time.perf_counter() - t0
            sleep_needed  = max(0, (1.0 / 15.0) - elapsed_frame)
            if sleep_needed > 0:
                time.sleep(sleep_needed)

        log.info("Pipeline loop exited.")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        log.info("Shutting down all subsystems…")
        self.camera.stop()
        self.gps.stop()
        self.alert_system.stop()
        self.health_monitor.stop()
        self.lighting.close()
        log.info("SafePath AI shutdown complete.")

    # ------------------------------------------------------------------
    # Demo helper
    # ------------------------------------------------------------------

    @staticmethod
    def _demo_video() -> int:
        """Return 0 (webcam) in demo mode; could be a video file path."""
        return 0


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{SYSTEM_NAME} — Road Safety Monitoring System"
    )
    parser.add_argument("--camera",      type=int,  default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--demo",        action="store_true",
                        help="Demo mode: GPS simulation + first webcam")
    parser.add_argument("--gps-sim",     action="store_true",
                        help="Use GPS simulation (no serial hardware)")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Disable web dashboard (CLI only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    system = SafePathSystem(args)

    # Start Flask dashboard in background thread
    if not args.no_dashboard:
        dash_thread = threading.Thread(
            target=dash_app.run_dashboard,
            name="Dashboard",
            daemon=True,
        )
        dash_thread.start()
        log.info("Dashboard thread started → http://%s:%d",
                 DASHBOARD_HOST, DASHBOARD_PORT)

    try:
        system.run()
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt — initiating shutdown.")
        _shutdown.set()
    finally:
        system.shutdown()


if __name__ == "__main__":
    main()
