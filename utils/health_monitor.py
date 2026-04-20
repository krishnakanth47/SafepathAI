"""
SafePath AI — System Health Monitor
=====================================
Polls CPU, RAM, disk, SoC temperature, camera, and GPS status.
Pushes metrics to the database every HEALTH_POLL_INTERVAL_S seconds.
Emits a CRITICAL alert if any resource exceeds thresholds.
"""

import threading
import time
import psutil
from typing import Callable

from config.logging_config import get_logger
from config.settings import (
    HEALTH_POLL_INTERVAL_S,
    CPU_ALERT_THRESHOLD_PCT,
    RAM_ALERT_THRESHOLD_PCT,
)

log = get_logger("utils.health_monitor")


class HealthMonitor(threading.Thread):
    """
    Background daemon thread that collects system health metrics.

    Parameters
    ----------
    alert_callback : callable, optional
        Called with (priority, message) when a threshold is breached.
    db_callback : callable, optional
        Called with a metrics dict to persist to the database.
    socketio_emit : callable, optional
        Called with a metrics dict to push to the dashboard via SocketIO.
    """

    daemon = True
    name = "HealthMonitor"

    def __init__(
        self,
        alert_callback: Callable[[str, str], None] | None = None,
        db_callback: Callable[[dict], None] | None = None,
        socketio_emit: Callable[[dict], None] | None = None,
    ):
        super().__init__()
        self._stop_event = threading.Event()
        self._alert_cb = alert_callback
        self._db_cb = db_callback
        self._emit_cb = socketio_emit
        self._start_time = time.monotonic()

        # Live status flags (readable by other modules)
        self.camera_ok: bool = True
        self.gps_ok: bool = True
        self.sensor_ok: bool = True
        self.latest_metrics: dict = {}

    # ------------------------------------------------------------------
    # External control
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Signal the monitor thread to exit."""
        self._stop_event.set()

    def set_camera_ok(self, status: bool) -> None:
        self.camera_ok = status

    def set_gps_ok(self, status: bool) -> None:
        self.gps_ok = status

    def set_sensor_ok(self, status: bool) -> None:
        self.sensor_ok = status

    # ------------------------------------------------------------------
    # Thread loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        log.info("HealthMonitor started (interval=%ds)", HEALTH_POLL_INTERVAL_S)
        while not self._stop_event.is_set():
            try:
                metrics = self._collect()
                self.latest_metrics = metrics
                self._evaluate(metrics)

                if self._db_cb:
                    self._db_cb(metrics)
                if self._emit_cb:
                    self._emit_cb(metrics)

            except Exception as exc:
                log.error("HealthMonitor error: %s", exc, exc_info=True)

            self._stop_event.wait(timeout=HEALTH_POLL_INTERVAL_S)

        log.info("HealthMonitor stopped.")

    # ------------------------------------------------------------------
    # Metric collection
    # ------------------------------------------------------------------

    def _collect(self) -> dict:
        cpu_pct = psutil.cpu_percent(interval=1.0)
        ram = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        uptime_s = time.monotonic() - self._start_time

        # SoC temperature (Raspberry Pi / Jetson Nano)
        temp_c = self._cpu_temp()

        return {
            "cpu_pct":   cpu_pct,
            "ram_pct":   ram.percent,
            "ram_used_mb": ram.used // (1024 * 1024),
            "ram_total_mb": ram.total // (1024 * 1024),
            "disk_pct":  disk.percent,
            "disk_free_gb": disk.free // (1024 ** 3),
            "temperature_c": temp_c,
            "uptime_s":  uptime_s,
            "camera_ok": self.camera_ok,
            "gps_ok":    self.gps_ok,
            "sensor_ok": self.sensor_ok,
        }

    @staticmethod
    def _cpu_temp() -> float:
        """Read SoC temperature; return 0.0 on unsupported platforms."""
        try:
            temps = psutil.sensors_temperatures()
            if not temps:
                return 0.0
            for sensor_name in ("cpu_thermal", "coretemp", "k10temp", "acpitz"):
                entries = temps.get(sensor_name, [])
                if entries:
                    return entries[0].current
        except (AttributeError, OSError):
            pass
        return 0.0

    # ------------------------------------------------------------------
    # Threshold evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, m: dict) -> None:
        if m["cpu_pct"] > CPU_ALERT_THRESHOLD_PCT:
            self._alert(
                "WARNING",
                f"High CPU usage: {m['cpu_pct']:.1f}% (threshold {CPU_ALERT_THRESHOLD_PCT}%)",
            )
        if m["ram_pct"] > RAM_ALERT_THRESHOLD_PCT:
            self._alert(
                "WARNING",
                f"High RAM usage: {m['ram_pct']:.1f}% ({m['ram_used_mb']} MB used)",
            )
        if not m["camera_ok"]:
            self._alert("CRITICAL", "Camera failure detected!")
        if not m["gps_ok"]:
            self._alert("WARNING", "GPS signal lost or unavailable.")
        if not m["sensor_ok"]:
            self._alert("WARNING", "Hardware sensor disconnection detected.")
        if m["temperature_c"] > 80.0:
            self._alert(
                "CRITICAL",
                f"SoC overheating: {m['temperature_c']:.1f}°C — throttling risk!",
            )

    def _alert(self, priority: str, message: str) -> None:
        log.warning("[HEALTH] %s — %s", priority, message)
        if self._alert_cb:
            self._alert_cb(priority, message)
