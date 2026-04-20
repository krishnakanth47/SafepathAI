"""
SafePath AI — Camera Capture Module
======================================
Provides a threaded, fault-tolerant camera capture loop with a circular
frame buffer.  Supports USB webcams, CSI cameras (Pi), or RTSP streams.

Usage
-----
    cam = CameraCapture()
    cam.start()
    frame = cam.get_frame()   # → numpy ndarray | None
    cam.stop()
"""

import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

from config.logging_config import get_logger
from config.settings import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS_TARGET,
    FRAME_BUFFER_SIZE,
    CAMERA_RECONNECT_DELAY_S,
)

log = get_logger("camera.capture")


class CameraCapture(threading.Thread):
    """
    Background thread that continuously captures frames from the camera
    and stores them in a circular (FIFO) buffer.

    Parameters
    ----------
    source : int | str
        Camera index (0, 1 …) or RTSP/video-file URL.
    width, height : int
        Desired capture resolution.
    fps_target : int
        Desired frame rate; actual rate depends on hardware.
    buffer_size : int
        Maximum frames retained in the ring buffer.
    """

    daemon = True
    name = "CameraCapture"

    def __init__(
        self,
        source: int | str = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        fps_target: int = CAMERA_FPS_TARGET,
        buffer_size: int = FRAME_BUFFER_SIZE,
    ):
        super().__init__()
        self._source = source
        self._width = width
        self._height = height
        self._fps_target = fps_target
        self._interval = 1.0 / fps_target

        self._buffer: deque[np.ndarray] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        # Public status flags
        self.is_alive_flag: bool = False
        self.actual_fps: float = 0.0
        self.error_count: int = 0

        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_frame(self) -> Optional[np.ndarray]:
        """Return the most recent frame, or None if buffer is empty."""
        with self._lock:
            return self._buffer[-1].copy() if self._buffer else None

    def get_all_frames(self) -> list[np.ndarray]:
        """Return a shallow copy of all buffered frames (oldest → newest)."""
        with self._lock:
            return list(self._buffer)

    def stop(self) -> None:
        """Signal the capture thread to exit cleanly."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Thread loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        log.info("CameraCapture starting (source=%s, %dx%d @ %dfps)",
                 self._source, self._width, self._height, self._fps_target)
        while not self._stop_event.is_set():
            self._open_camera()
            self._capture_loop()
            if not self._stop_event.is_set():
                log.warning("Camera disconnected — retrying in %.1fs",
                            CAMERA_RECONNECT_DELAY_S)
                self.is_alive_flag = False
                time.sleep(CAMERA_RECONNECT_DELAY_S)
        self._release()
        log.info("CameraCapture stopped.")

    def _open_camera(self) -> None:
        """Open (or reopen) the VideoCapture with desired properties."""
        self._release()
        self._cap = cv2.VideoCapture(self._source)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._cap.set(cv2.CAP_PROP_FPS, self._fps_target)
            log.info("Camera opened successfully.")
        else:
            log.error("Failed to open camera source: %s", self._source)

    def _capture_loop(self) -> None:
        """Inner frame-grab loop; exits when camera fails or stop is requested."""
        fps_counter = 0
        fps_timer = time.monotonic()

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                break

            tick = time.monotonic()
            ret, frame = self._cap.read()

            if not ret or frame is None:
                self.error_count += 1
                log.warning("Frame grab failed (error #%d)", self.error_count)
                if self.error_count > 10:
                    break
                # Small sleep to avoid busy-spinning on persistent error
                time.sleep(0.1)
                continue

            self.error_count = 0
            self.is_alive_flag = True

            with self._lock:
                self._buffer.append(frame)

            # FPS tracking (update every 30 frames)
            fps_counter += 1
            if fps_counter >= 30:
                elapsed = time.monotonic() - fps_timer
                self.actual_fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.monotonic()

            # Pace to target FPS
            processing = time.monotonic() - tick
            sleep_needed = self._interval - processing
            if sleep_needed > 0:
                time.sleep(sleep_needed)

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
