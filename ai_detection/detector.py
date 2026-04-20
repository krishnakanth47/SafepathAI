"""
SafePath AI — AI Detection Module
====================================
Detects road-safety-relevant objects in camera frames using:
  Primary:  YOLOv8 ONNX model (via OpenCV DNN backend)
  Fallback: Classical computer vision (edge + contour analysis)

Detected classes include road signs, speed breakers, lane markings,
sharp-turn indicators, and general hazard zones.

Usage
-----
    detector = RoadDetector()
    results = detector.detect(frame)
    for det in results:
        print(det.label, det.confidence, det.bbox)
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.logging_config import get_logger
from config.settings import (
    MODEL_PATH,
    DETECTION_CONFIDENCE_THRESHOLD,
    DETECTION_NMS_THRESHOLD,
    DETECTION_INPUT_SIZE,
    COCO_CLASSES,
    ROAD_SAFETY_CLASSES,
)

log = get_logger("ai_detection.detector")


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    label:      str
    confidence: float
    bbox:       tuple[int, int, int, int]   # (x, y, w, h)
    center:     tuple[int, int] = field(init=False)
    is_road_safety: bool = False

    def __post_init__(self):
        x, y, w, h = self.bbox
        self.center = (x + w // 2, y + h // 2)
        self.is_road_safety = self.label in ROAD_SAFETY_CLASSES


# ---------------------------------------------------------------------------
# Main Detector
# ---------------------------------------------------------------------------

class RoadDetector:
    """
    Encapsulates the full detection pipeline.

    Parameters
    ----------
    model_path : str | None
        Path to ONNX model weights.  Loads classical CV fallback if omitted
        or if the file is missing.
    conf_threshold : float
        Minimum confidence for a detection to be retained.
    nms_threshold : float
        IOU threshold for Non-Maximum Suppression.
    """

    def __init__(
        self,
        model_path: str | None = MODEL_PATH,
        conf_threshold: float = DETECTION_CONFIDENCE_THRESHOLD,
        nms_threshold: float  = DETECTION_NMS_THRESHOLD,
    ):
        self._conf_th  = conf_threshold
        self._nms_th   = nms_threshold
        self._classes  = COCO_CLASSES
        self._net: Optional[cv2.dnn.Net] = None
        self._use_dnn  = False

        self._load_model(model_path)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, model_path: str | None) -> None:
        if model_path and Path(model_path).exists():
            try:
                self._net = cv2.dnn.readNetFromONNX(model_path)
                self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self._use_dnn = True
                log.info("ONNX model loaded: %s", model_path)
            except Exception as exc:
                log.warning("Model load failed (%s) — using CV fallback.", exc)
        else:
            log.warning(
                "Model not found at '%s' — using classical CV fallback.", model_path
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run detection on *frame* (BGR ndarray).
        Returns a list of Detection objects sorted by confidence (desc).
        """
        if frame is None or frame.size == 0:
            return []

        t0 = time.perf_counter()
        if self._use_dnn:
            detections = self._dnn_detect(frame)
        else:
            detections = self._classical_detect(frame)

        elapsed = (time.perf_counter() - t0) * 1000
        log.debug("Detection: %d objects in %.1f ms", len(detections), elapsed)
        return sorted(detections, key=lambda d: d.confidence, reverse=True)

    # ------------------------------------------------------------------
    # DNN path (YOLOv8 ONNX)
    # ------------------------------------------------------------------

    def _dnn_detect(self, frame: np.ndarray) -> list[Detection]:
        ih, iw = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, scalefactor=1/255.0,
            size=DETECTION_INPUT_SIZE,
            swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        outputs = self._net.forward()
        # YOLOv8 output shape: [1, 84, 8400]
        outputs = np.squeeze(outputs).T             # → [8400, 84]

        boxes, scores, class_ids = [], [], []
        x_factor = iw / DETECTION_INPUT_SIZE[0]
        y_factor = ih / DETECTION_INPUT_SIZE[1]

        for row in outputs:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < self._conf_th:
                continue
            cx, cy, w, h = row[:4]
            x = int((cx - w / 2) * x_factor)
            y = int((cy - h / 2) * y_factor)
            w = int(w * x_factor)
            h = int(h * y_factor)
            boxes.append([x, y, w, h])
            scores.append(confidence)
            class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, scores, self._conf_th, self._nms_th)
        results = []
        for i in (indices.flatten() if len(indices) else []):
            label = (self._classes[class_ids[i]]
                     if class_ids[i] < len(self._classes) else "unknown")
            results.append(Detection(
                label      = label,
                confidence = scores[i],
                bbox       = tuple(boxes[i]),     # type: ignore[arg-type]
            ))
        return results

    # ------------------------------------------------------------------
    # Classical CV fallback
    # ------------------------------------------------------------------

    def _classical_detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Heuristic detections when no DNN model is available:
          - Lane markings  : white/yellow horizontal lines (Canny + HoughLines)
          - Road signs     : red/blue contour detection
          - Speed breakers : wide rectangular shadows across lower frame
          - Dark regions   : low-luminance zones → poor lighting flag
        """
        detections: list[Detection] = []
        ih, iw = frame.shape[:2]

        # ---- Lane marking detection (Canny + HoughLinesP) ----
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        roi   = edges[ih // 2:, :]                  # Lower half of frame

        lines = cv2.HoughLinesP(
            roi, rho=1, theta=np.pi / 180,
            threshold=80, minLineLength=80, maxLineGap=20,
        )
        if lines is not None:
            detections.append(Detection(
                label="lane_marking",
                confidence=0.75,
                bbox=(0, ih // 2, iw, ih // 2),
            ))

        # ---- Road sign detection (red/blue HSV blobs) ----
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red (two ranges in HSV)
        red_mask = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255])) | \
                   cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        blue_mask = cv2.inRange(hsv, np.array([100, 100, 50]), np.array([130, 255, 255]))

        for mask, label in [(red_mask, "road_sign"), (blue_mask, "road_sign")]:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 1000:    # Filter noise
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append(Detection(
                    label=label, confidence=0.60, bbox=(x, y, w, h)
                ))
                break              # One sign detection per colour per frame

        # ---- Speed breaker (wide horizontal shadow in bottom third) ----
        bottom_gray = gray[int(ih * 0.6):, :]
        col_means   = np.mean(bottom_gray, axis=0)
        dark_ratio  = np.sum(col_means < 60) / len(col_means)
        if dark_ratio > 0.6:
            detections.append(Detection(
                label="speed_breaker",
                confidence=0.55,
                bbox=(0, int(ih * 0.6), iw, int(ih * 0.4)),
            ))

        # ---- Luminance alert ----
        mean_lum = float(np.mean(gray))
        if mean_lum < 40:
            detections.append(Detection(
                label="poor_lighting",
                confidence=0.90,
                bbox=(0, 0, iw, ih),
            ))

        return detections

    # ------------------------------------------------------------------
    # Annotation helper
    # ------------------------------------------------------------------

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draw bounding boxes and labels onto a copy of *frame*."""
        annotated = frame.copy()
        for det in detections:
            x, y, w, h = det.bbox
            colour = (0, 255, 0) if not det.is_road_safety else (0, 50, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, 2)
            label_text = f"{det.label} {det.confidence:.2f}"
            cv2.putText(annotated, label_text, (x, max(y - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        return annotated
