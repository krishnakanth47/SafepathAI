"""
SafePath AI — Distance Estimation & Progressive Alert Module
==============================================================
Estimates the distance to detected objects using bounding-box width
and a calibrated focal-length model.

Generates progressive audio/visual alerts as the vehicle approaches:
    "Right sharp turn in 80 metres"
    "Right sharp turn in 70 metres"
    ...
    "Right sharp turn in 10 metres — CAUTION"

Focal-length calibration
------------------------
focal_length = (known_width_px * distance_m) / known_object_width_m

Run the calibrate() method once with a known reference measurement.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.logging_config import get_logger
from config.settings import (
    FOCAL_LENGTH_PX,
    KNOWN_OBJECT_WIDTH_M,
    ALERT_DISTANCES_M,
)
from ai_detection.detector import Detection

log = get_logger("distance.estimator")

# Approximate real-world widths for known object types (metres)
_OBJECT_WIDTHS_M: dict[str, float] = {
    "road_sign":    0.60,
    "stop sign":    0.75,
    "speed_breaker": 3.00,
    "lane_marking": 0.20,
    "sharp_turn":   2.00,
    "pothole":      0.50,
    "car":          1.80,
    "truck":        2.50,
    "person":       0.45,
    "default":      KNOWN_OBJECT_WIDTH_M,
}


@dataclass
class DistanceEstimate:
    distance_m:    float
    detection:     Detection
    alert_zone_m:  Optional[int]   = None   # Nearest alert threshold triggered
    alert_message: str             = ""
    confidence:    float           = 1.0


class DistanceEstimator:
    """
    Estimates distance to detected objects and generates progressive alerts.

    Parameters
    ----------
    focal_length_px : float
        Calibrated focal length in pixels.
    alert_distances : list[int]
        Decreasing distance thresholds (metres) at which to trigger alerts.
    alert_callback : callable, optional
        Called with (priority, message) when an alert is triggered.
    """

    def __init__(
        self,
        focal_length_px: float = FOCAL_LENGTH_PX,
        alert_distances: list[int] = ALERT_DISTANCES_M,
        alert_callback=None,
    ):
        self._fl = focal_length_px
        self._alert_dists = sorted(alert_distances, reverse=True)
        self._alert_cb = alert_callback

        # Track last-triggered alert zone per object label
        # to avoid re-firing the same zone
        self._triggered: dict[str, set[int]] = {}
        self._last_reset: dict[str, float]    = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate(self, detection: Detection) -> DistanceEstimate:
        """
        Estimate distance to a single *detection* and generate alerts.

        Returns DistanceEstimate with .distance_m and .alert_message set.
        """
        _, _, bbox_w, _ = detection.bbox
        if bbox_w <= 0:
            return DistanceEstimate(
                distance_m=999.0, detection=detection, confidence=0.0
            )

        real_width = _OBJECT_WIDTHS_M.get(detection.label,
                                          _OBJECT_WIDTHS_M["default"])
        distance_m = (real_width * self._fl) / bbox_w

        alert_zone, alert_msg = self._check_progressive_alert(detection, distance_m)

        est = DistanceEstimate(
            distance_m    = round(distance_m, 1),
            detection     = detection,
            alert_zone_m  = alert_zone,
            alert_message = alert_msg,
            confidence    = detection.confidence,
        )

        if alert_msg and self._alert_cb:
            priority = "CRITICAL" if distance_m <= 20 else "WARNING"
            self._alert_cb(priority, alert_msg)

        return est

    def estimate_batch(self, detections: list[Detection]) -> list[DistanceEstimate]:
        """Estimate distances for all detections in a single frame."""
        return [self.estimate(d) for d in detections]

    def calibrate(self, known_distance_m: float, bbox_w_px: int,
                  object_label: str = "default") -> float:
        """
        Update focal-length from a known real-world measurement.

        Parameters
        ----------
        known_distance_m : float
            Actual measured distance to object (metres).
        bbox_w_px : int
            Pixel width of the object bounding box at that distance.
        object_label : str
            Object type (for width lookup).

        Returns
        -------
        Updated focal length (px).
        """
        real_width = _OBJECT_WIDTHS_M.get(object_label, _OBJECT_WIDTHS_M["default"])
        self._fl = (bbox_w_px * known_distance_m) / real_width
        log.info("Focal length updated: %.1f px (from calibration at %.1f m)",
                 self._fl, known_distance_m)
        return self._fl

    # ------------------------------------------------------------------
    # Progressive alert logic
    # ------------------------------------------------------------------

    def _check_progressive_alert(
        self, detection: Detection, distance_m: float
    ) -> tuple[Optional[int], str]:
        """
        Generate progressive approach alert.

        Returns (nearest_zone_m, message_string).
        Deduplicates—each zone triggers only once per approach.
        """
        label = detection.label
        now   = time.monotonic()

        # Reset triggered zones if vehicle has moved far away (> 120 m)
        if distance_m > 120 and label in self._triggered:
            self._triggered.pop(label, None)

        if label not in self._triggered:
            self._triggered[label] = set()

        for zone_m in self._alert_dists:
            if distance_m <= zone_m and zone_m not in self._triggered[label]:
                self._triggered[label].add(zone_m)
                msg = self._format_message(label, zone_m)
                log.info("ALERT: %s", msg)
                return zone_m, msg

        return None, ""

    @staticmethod
    def _format_message(label: str, distance_m: int) -> str:
        """Build a natural-language alert string."""
        label_readable = label.replace("_", " ").title()
        urgency = "— CAUTION!" if distance_m <= 20 else ""
        return f"{label_readable} in {distance_m} metres {urgency}".strip()
