"""
SafePath AI — GPS Module
==========================
Reads NMEA sentences from a serial GPS receiver (NEO-6M / compatible).
Runs in a background thread; other modules call get_position() safely.

Falls back to dead-reckoning estimation when signal is lost.
Raises GPSSignalLostWarning after GPS_SIGNAL_LOST_TIMEOUT_S gap.
"""

import threading
import time
import datetime
from dataclasses import dataclass, field
from typing import Optional

try:
    import serial
    import pynmea2  # pyrefly: ignore[missing-import]
    _SERIAL_AVAILABLE = True
except ImportError:
    _SERIAL_AVAILABLE = False

from config.logging_config import get_logger
from config.settings import (
    GPS_PORT,
    GPS_BAUDRATE,
    GPS_TIMEOUT_S,
    GPS_SIGNAL_LOST_TIMEOUT_S,
    GPS_DEAD_RECKONING,
)
from utils.helpers import dead_reckon

log = get_logger("gps.module")


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class GPSPosition:
    latitude:    float = 0.0
    longitude:   float = 0.0
    altitude_m:  float = 0.0
    speed_kmh:   float = 0.0
    heading_deg: float = 0.0
    fix_quality: int   = 0      # 0 = no fix
    satellites:  int   = 0
    timestamp:   str   = field(default_factory=lambda: datetime.datetime.now(
                                    datetime.timezone.utc).isoformat())
    is_estimated: bool = False   # True when position is dead-reckoned


# ---------------------------------------------------------------------------
# GPS Module
# ---------------------------------------------------------------------------

class GPSModule(threading.Thread):
    """
    Background thread that reads GPS data from a serial port.

    Parameters
    ----------
    port     : Serial port string ("/dev/ttyAMA0", "COM3", …)
    baudrate : Default 9600 for NEO-6M
    simulate : If True, generate synthetic GPS data (for desktop testing)
    """

    daemon = True
    name = "GPSModule"

    def __init__(
        self,
        port: str = GPS_PORT,
        baudrate: int = GPS_BAUDRATE,
        simulate: bool = False,
    ):
        super().__init__()
        self._port = port
        self._baudrate = baudrate
        self._simulate = simulate or not _SERIAL_AVAILABLE

        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._position = GPSPosition()
        self._last_fix_time: float = 0.0
        self.signal_lost: bool = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_position(self) -> GPSPosition:
        """Return a copy of the most recent GPS position."""
        with self._lock:
            return GPSPosition(**self._position.__dict__)

    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Thread loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        if self._simulate:
            log.warning("GPS running in SIMULATION mode (no serial hardware).")
            self._simulate_loop()
        else:
            self._serial_loop()

    # ------------------------------------------------------------------
    # Serial reading
    # ------------------------------------------------------------------

    def _serial_loop(self) -> None:
        log.info("GPSModule starting on %s @ %d baud", self._port, self._baudrate)
        while not self._stop_event.is_set():
            try:
                with serial.Serial(self._port, self._baudrate,
                                   timeout=GPS_TIMEOUT_S) as ser:
                    log.info("Serial port %s opened.", self._port)
                    while not self._stop_event.is_set():
                        line = ser.readline().decode("ascii", errors="replace").strip()
                        self._parse_nmea(line)
                        self._check_signal_loss()
            except serial.SerialException as exc:
                log.error("Serial error (%s): %s — retrying in 5s", self._port, exc)
                self._check_signal_loss()
                self._stop_event.wait(timeout=5.0)
            except Exception as exc:
                log.error("GPS unexpected error: %s", exc, exc_info=True)
                self._stop_event.wait(timeout=5.0)
        log.info("GPSModule stopped.")

    def _parse_nmea(self, line: str) -> None:
        """Parse a single NMEA sentence and update position."""
        if not line.startswith("$"):
            return
        try:
            msg = pynmea2.parse(line)
        except pynmea2.ParseError:
            return

        with self._lock:
            if isinstance(msg, pynmea2.types.talker.GGA):
                # Fix quality + satellite count
                self._position.fix_quality = int(msg.gps_qual or 0)
                self._position.satellites  = int(msg.num_sats or 0)
                if msg.latitude and msg.longitude:
                    self._position.latitude  = msg.latitude
                    self._position.longitude = msg.longitude
                    self._position.altitude_m = float(msg.altitude or 0.0)
                    self._position.is_estimated = False
                    self._last_fix_time = time.monotonic()
                    self.signal_lost = False

            elif isinstance(msg, pynmea2.types.talker.RMC):
                # Speed and heading
                if msg.status == "A":  # Active fix
                    self._position.speed_kmh   = (float(msg.spd_over_grnd or 0) * 1.852)
                    self._position.heading_deg = float(msg.true_course or 0.0)
                    self._position.timestamp   = datetime.datetime.now(
                        datetime.timezone.utc).isoformat()

            elif isinstance(msg, pynmea2.types.talker.VTG):
                self._position.speed_kmh = float(msg.spd_over_grnd_kmph or 0.0)

    def _check_signal_loss(self) -> None:
        """Dead-reckon or flag signal loss if fix is stale."""
        gap = time.monotonic() - self._last_fix_time
        if gap > GPS_SIGNAL_LOST_TIMEOUT_S:
            if not self.signal_lost:
                log.warning("GPS signal lost (last fix %.1fs ago).", gap)
                self.signal_lost = True

            if GPS_DEAD_RECKONING:
                self._dead_reckon(gap)

    def _dead_reckon(self, dt_s: float) -> None:
        """Estimate position using last known speed and heading."""
        with self._lock:
            lat, lon = dead_reckon(
                self._position.latitude,
                self._position.longitude,
                self._position.speed_kmh,
                self._position.heading_deg,
                min(dt_s, 30.0),   # Cap at 30 s to avoid wild estimates
            )
            self._position.latitude     = lat
            self._position.longitude    = lon
            self._position.is_estimated = True
            self._position.timestamp    = datetime.datetime.now(
                datetime.timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Simulation mode (desktop testing)
    # ------------------------------------------------------------------

    def _simulate_loop(self) -> None:
        """Generate synthetic GPS data following a simple circular route."""
        import math
        base_lat, base_lon = 28.6139, 77.2090   # New Delhi
        radius_deg = 0.005
        angle = 0.0
        speed_kmh = 60.0

        while not self._stop_event.is_set():
            angle = (angle + 2.0) % 360.0
            rad = math.radians(angle)
            lat = base_lat + radius_deg * math.sin(rad)
            lon = base_lon + radius_deg * math.cos(rad)

            with self._lock:
                self._position = GPSPosition(
                    latitude    = round(lat, 6),
                    longitude   = round(lon, 6),
                    altitude_m  = 216.0,
                    speed_kmh   = speed_kmh,
                    heading_deg = angle,
                    fix_quality = 1,
                    satellites  = 8,
                    timestamp   = datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    is_estimated = False,
                )
            self.signal_lost = False
            self._last_fix_time = time.monotonic()
            self._stop_event.wait(timeout=0.5)

        log.info("GPS simulation stopped.")
