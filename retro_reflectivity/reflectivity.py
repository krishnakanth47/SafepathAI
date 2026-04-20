"""
SafePath AI — Retro-Reflectivity Measurement Module
======================================================
Computes retro-reflectivity from camera frames using pixel intensity
analysis.  Complies with IRC 67 (traffic signs) and IRC 35 (lane markings).

Algorithm
---------
1. Extract the ROI corresponding to the detected object bounding box.
2. Convert to grayscale and apply Gaussian blur to suppress noise.
3. Compute the mean pixel intensity of the ROI — treated as the
   "reflected light" from the object surface.
4. Compute the ambient brightness from the surrounding area — treated as
   the "incident light" reference.
5. Reflectivity = reflected_mean / (ambient_mean + ε)
6. Apply calibration corrections for distance, angle offset, and sensor
   characteristics.
7. Classify the normalised reflectivity value against IRC thresholds.

Limitations
-----------
This software-only approach is an approximation.  For ground-truth
measurements, integrate a calibrated retroreflectometer hardware sensor
(e.g. LTL-X by Delta Instruments).  The module provides a relative estimate
suitable for maintenance-flagging and trend analysis.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from config.logging_config import get_logger
from config.settings import (
    REFLECTIVITY_THRESHOLDS,
    IRC_MINIMUM_REFLECTIVITY,
)
from ai_detection.detector import Detection

log = get_logger("retro_reflectivity.analyzer")

# Calibration constants (tune per camera/environment)
_DISTANCE_CORRECTION_FACTOR = 0.95     # Attenuation at typical road distance
_AMBIENT_EPSILON             = 1e-3    # Prevent division by zero


# ---------------------------------------------------------------------------
# Enums & Data classes
# ---------------------------------------------------------------------------

class ReflectivityCategory(str, Enum):
    GOOD     = "Good"
    MODERATE = "Moderate"
    POOR     = "Poor"
    CRITICAL = "Critical"


@dataclass
class ReflectivityResult:
    value:       float                   # Normalised reflectivity [0, 1]
    category:    ReflectivityCategory
    irc_compliant: bool
    roi_mean:    float                   # Raw ROI mean intensity
    ambient_mean: float                  # Ambient reference intensity
    object_type: str = ""
    notes:       str = ""


# ---------------------------------------------------------------------------
# Analyser
# ---------------------------------------------------------------------------

class ReflectivityAnalyzer:
    """
    Computes retro-reflectivity for detected objects in a camera frame.

    Usage
    -----
        analyzer = ReflectivityAnalyzer()
        result = analyzer.analyse(frame, detection)
    """

    def __init__(self):
        self._calibration = _DISTANCE_CORRECTION_FACTOR

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse(
        self,
        frame: np.ndarray,
        detection: Detection,
        distance_m: float = 10.0,
    ) -> ReflectivityResult:
        """
        Compute reflectivity for a single *detection* in *frame*.

        Parameters
        ----------
        frame : ndarray
            Full BGR camera frame.
        detection : Detection
            Detected object with bounding box.
        distance_m : float
            Estimated distance to object [metres] — used for correction.

        Returns
        -------
        ReflectivityResult
        """
        if frame is None or frame.size == 0:
            return self._empty_result(detection.label)

        roi_mean    = self._extract_roi_intensity(frame, detection.bbox)
        ambient_mean = self._ambient_intensity(frame, detection.bbox)

        # Normalised reflectivity ratio
        raw_ratio = roi_mean / (ambient_mean + _AMBIENT_EPSILON)

        # Distance-based correction (closer objects appear brighter)
        # Simple 1/d² normalisation; reference distance = 10 m
        distance_factor = (10.0 / max(distance_m, 1.0)) ** 0.4
        corrected = raw_ratio * self._calibration * distance_factor

        # Clamp to [0, 1]
        value = float(np.clip(corrected, 0.0, 1.0))
        category = self._categorise(value)
        compliant = value >= IRC_MINIMUM_REFLECTIVITY

        return ReflectivityResult(
            value         = round(value, 4),
            category      = category,
            irc_compliant = compliant,
            roi_mean      = round(roi_mean, 2),
            ambient_mean  = round(ambient_mean, 2),
            object_type   = detection.label,
            notes = (
                f"Non-compliant with IRC minimum ({IRC_MINIMUM_REFLECTIVITY:.0%})"
                if not compliant else "IRC compliant"
            ),
        )

    def analyse_zone(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int],
        object_type: str = "unknown", distance_m: float = 10.0,
    ) -> ReflectivityResult:
        """Analyse any arbitrary frame zone (without a Detection object)."""
        dummy = Detection(label=object_type, confidence=1.0, bbox=bbox)
        return self.analyse(frame, dummy, distance_m)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_roi_intensity(frame: np.ndarray,
                                bbox: tuple[int, int, int, int]) -> float:
        """Mean grayscale intensity of the bounding‑box ROI."""
        ih, iw = frame.shape[:2]
        x, y, w, h = bbox
        # Clamp to frame bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(iw, x + w)
        y2 = min(ih, y + h)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = frame[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        # Gaussian blur to suppress sensor noise
        blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        return float(np.mean(blurred))

    @staticmethod
    def _ambient_intensity(frame: np.ndarray,
                            bbox: tuple[int, int, int, int],
                            margin: int = 30) -> float:
        """
        Mean intensity of the frame region immediately surrounding the ROI
        (annular background sample) — used as the incident light reference.
        """
        ih, iw = frame.shape[:2]
        x, y, w, h = bbox
        # Expanded bounding box
        ex1 = max(0, x - margin)
        ey1 = max(0, y - margin)
        ex2 = min(iw, x + w + margin)
        ey2 = min(ih, y + h + margin)

        # Create mask: surrounding area minus the inner ROI
        outer = frame[ey1:ey2, ex1:ex2]
        outer_gray = cv2.cvtColor(outer, cv2.COLOR_BGR2GRAY) if outer.ndim == 3 else outer

        # Mask out the inner ROI pixels
        mask = np.ones(outer_gray.shape, dtype=np.uint8) * 255
        inner_x1 = x - ex1
        inner_y1 = y - ey1
        inner_x2 = inner_x1 + w
        inner_y2 = inner_y1 + h
        mask[max(0, inner_y1):inner_y2, max(0, inner_x1):inner_x2] = 0

        pixels = outer_gray[mask == 255]
        if len(pixels) == 0:
            return float(np.mean(outer_gray)) + _AMBIENT_EPSILON
        return float(np.mean(pixels))

    @staticmethod
    def _categorise(value: float) -> ReflectivityCategory:
        """Map normalised reflectivity to IRC category."""
        if value >= REFLECTIVITY_THRESHOLDS["GOOD"]:
            return ReflectivityCategory.GOOD
        elif value >= REFLECTIVITY_THRESHOLDS["MODERATE"]:
            return ReflectivityCategory.MODERATE
        elif value >= REFLECTIVITY_THRESHOLDS["POOR"]:
            return ReflectivityCategory.POOR
        else:
            return ReflectivityCategory.CRITICAL

    @staticmethod
    def _empty_result(object_type: str) -> ReflectivityResult:
        return ReflectivityResult(
            value=0.0,
            category=ReflectivityCategory.CRITICAL,
            irc_compliant=False,
            roi_mean=0.0,
            ambient_mean=0.0,
            object_type=object_type,
            notes="No frame data available",
        )
