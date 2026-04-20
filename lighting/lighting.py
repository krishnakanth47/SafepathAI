"""
SafePath AI — Lighting Detection Module
=========================================
Measures ambient lighting conditions using:
  1. BH1750 lux sensor (I2C) — hardware path
  2. Frame luminance (mean pixel intensity) — software fallback

Classifies ambient light into:
  Daylight | Dusk | Night | Shadow

Triggers lighting alerts when conditions fall below thresholds.
"""

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

try:
    import smbus2
    _I2C_AVAILABLE = True
except ImportError:
    _I2C_AVAILABLE = False

from config.logging_config import get_logger
from config.settings import (
    DAYLIGHT_LUX_MIN, DUSK_LUX_MIN,
    LUMINANCE_DAYLIGHT, LUMINANCE_DUSK, LUMINANCE_NIGHT,
    SHADOW_LUMINANCE,
)

log = get_logger("lighting.detector")

# BH1750 I2C constants
BH1750_I2C_ADDR    = 0x23       # Default address (ADDR pin LOW)
BH1750_POWER_ON    = 0x01
BH1750_RESET       = 0x07
BH1750_CONT_HMODE  = 0x10       # Continuously H-resolution mode (1 lx)


# ---------------------------------------------------------------------------
# Enums & Dataclasses
# ---------------------------------------------------------------------------

class LightCondition(str, Enum):
    DAYLIGHT = "Daylight"
    DUSK     = "Dusk"
    NIGHT    = "Night"
    SHADOW   = "Shadow"


@dataclass
class LightingResult:
    condition:       LightCondition
    lux:             float          # Hardware lux (or 0 if unavailable)
    frame_luminance: float          # Software luminance (0–255)
    alert_triggered: bool = False
    alert_message:   str  = ""


# ---------------------------------------------------------------------------
# BH1750 Driver
# ---------------------------------------------------------------------------

class BH1750:
    """Minimal BH1750 I2C driver using smbus2."""

    def __init__(self, bus_number: int = 1, address: int = BH1750_I2C_ADDR):
        self._addr = address
        self._bus: Optional[smbus2.SMBus] = None
        if _I2C_AVAILABLE:
            try:
                self._bus = smbus2.SMBus(bus_number)
                self._bus.write_byte(self._addr, BH1750_POWER_ON)
                self._bus.write_byte(self._addr, BH1750_CONT_HMODE)
                time.sleep(0.18)   # Sensor needs 180 ms for first measurement
                log.info("BH1750 initialised on I2C bus %d, addr 0x%02X",
                         bus_number, address)
            except OSError as exc:
                log.warning("BH1750 not found (%s). Falling back to software.", exc)
                self._bus = None

    def read_lux(self) -> float:
        """Return lux reading, or 0.0 if sensor unavailable."""
        if self._bus is None:
            return 0.0
        try:
            data = self._bus.read_i2c_block_data(self._addr, BH1750_CONT_HMODE, 2)
            raw = (data[0] << 8) | data[1]
            return raw / 1.2     # Conversion factor per BH1750 datasheet
        except OSError as exc:
            log.debug("BH1750 read error: %s", exc)
            return 0.0

    def close(self) -> None:
        if self._bus:
            self._bus.close()


# ---------------------------------------------------------------------------
# Lighting Detector
# ---------------------------------------------------------------------------

class LightingDetector:
    """
    Detects lighting conditions from BH1750 (primary) or camera frame
    luminance (fallback).

    Parameters
    ----------
    i2c_bus : int
        I2C bus number (1 on Raspberry Pi).
    alert_callback : callable, optional
        Called with (priority, message) when lighting alert triggers.
    """

    def __init__(
        self,
        i2c_bus: int = 1,
        alert_callback=None,
    ):
        self._bh1750 = BH1750(bus_number=i2c_bus)
        self._alert_cb = alert_callback
        self._lock = threading.Lock()
        self._last_result: Optional[LightingResult] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse(self, frame: Optional[np.ndarray] = None) -> LightingResult:
        """
        Analyse current lighting conditions.

        Parameters
        ----------
        frame : ndarray, optional
            BGR camera frame for software luminance fallback.

        Returns
        -------
        LightingResult
        """
        lux = self._bh1750.read_lux()
        frame_luminance = self._frame_luminance(frame) if frame is not None else 0.0

        condition = self._classify(lux, frame_luminance)
        alert, msg = self._check_alert(condition, lux, frame_luminance)

        result = LightingResult(
            condition       = condition,
            lux             = lux,
            frame_luminance = frame_luminance,
            alert_triggered = alert,
            alert_message   = msg,
        )

        with self._lock:
            self._last_result = result

        if alert and self._alert_cb:
            self._alert_cb("WARNING", msg)

        return result

    def last_result(self) -> Optional[LightingResult]:
        """Return the most recent result (thread-safe)."""
        with self._lock:
            return self._last_result

    def close(self) -> None:
        self._bh1750.close()

    # ------------------------------------------------------------------
    # Classification logic
    # ------------------------------------------------------------------

    @staticmethod
    def _frame_luminance(frame: np.ndarray) -> float:
        """Mean luminance (Y channel) of a BGR frame (0–255)."""
        gray = frame if frame.ndim == 2 else (
            np.dot(frame[..., :3], [0.114, 0.587, 0.299])
        )
        return float(np.mean(gray))

    @staticmethod
    def _classify(lux: float, luminance: float) -> LightCondition:
        """
        Classify lighting condition.
        Hardware lux takes priority; luminance is used as fallback.
        """
        if lux > 0:
            # Hardware sensor path
            if lux >= DAYLIGHT_LUX_MIN:
                return LightCondition.DAYLIGHT
            elif lux >= DUSK_LUX_MIN:
                return LightCondition.DUSK
            else:
                return LightCondition.NIGHT
        else:
            # Software fallback
            if luminance >= LUMINANCE_DAYLIGHT:
                return LightCondition.DAYLIGHT
            elif luminance >= LUMINANCE_DUSK:
                if luminance < SHADOW_LUMINANCE:
                    return LightCondition.SHADOW
                return LightCondition.DUSK
            elif luminance >= LUMINANCE_NIGHT:
                return LightCondition.DUSK
            else:
                return LightCondition.NIGHT

    @staticmethod
    def _check_alert(
        condition: LightCondition, lux: float, luminance: float
    ) -> tuple[bool, str]:
        """Return (trigger, message) for lighting alerts."""
        if condition == LightCondition.NIGHT:
            return True, (
                f"Night driving detected — poor visibility "
                f"(lux={lux:.1f}, luminance={luminance:.1f}). "
                "Activate headlights and reduce speed."
            )
        if condition == LightCondition.SHADOW:
            return True, (
                "Shadow zone detected — sudden visibility drop. "
                "Low reflectivity risk."
            )
        return False, ""
