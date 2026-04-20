"""
SafePath AI — Alert System Module
====================================
Centralised, priority-ordered alert bus.

Features
--------
- Three priority levels: CRITICAL, WARNING, INFO
- Deduplication window (no repeated alerts within N seconds)
- Console output with ANSI colour
- Optional TTS via pyttsx3 (disabled by default for headless builds)
- SocketIO push for real-time dashboard delivery
- Persistent storage via db_manager

Usage
-----
    alert_system = AlertSystem(socketio_emit=sio_emit_fn,
                                db_persist=True)
    alert_system.trigger("WARNING", "REFLECTIVITY",
                          "Lane marking below IRC threshold",
                          lat=28.61, lon=77.20)
"""

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional
from datetime import datetime, timezone

from config.logging_config import get_logger
from config.settings import ALERT_DEDUP_WINDOW_S, AUDIO_ALERTS_ENABLED
from utils.helpers import RateLimiter, severity_color, ANSI_RESET

log = get_logger("alerts.system")

# Priority ordering (lower number = higher priority)
_PRIORITY_RANK = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}


@dataclass(order=True)
class AlertEvent:
    """Priority-queue item; sorted by priority rank then timestamp."""
    rank:      int = field(compare=True)
    timestamp: float = field(compare=True, default_factory=time.monotonic)
    priority:  str   = field(compare=False, default="INFO")
    category:  str   = field(compare=False, default="")
    message:   str   = field(compare=False, default="")
    latitude:  float = field(compare=False, default=0.0)
    longitude: float = field(compare=False, default=0.0)
    object_type: str = field(compare=False, default="")
    distance_m:  float = field(compare=False, default=0.0)


class AlertSystem(threading.Thread):
    """
    Background thread that drains a priority queue of AlertEvent objects
    and dispatches them to configured outputs.

    Parameters
    ----------
    socketio_emit : callable, optional
        Receives an alert dict for WebSocket push.
    db_insert : callable, optional
        Receives alert fields for database persistence.
    tts_enabled : bool
        Enable text-to-speech (requires pyttsx3).
    """

    daemon = True
    name = "AlertSystem"

    def __init__(
        self,
        socketio_emit: Optional[Callable[[dict], None]] = None,
        db_insert: Optional[Callable[..., None]] = None,
        tts_enabled: bool = AUDIO_ALERTS_ENABLED,
    ):
        super().__init__()
        self._queue: queue.PriorityQueue[AlertEvent] = queue.PriorityQueue()
        self._stop_event = threading.Event()
        self._socketio_emit = socketio_emit
        self._db_insert = db_insert
        self._tts_enabled = tts_enabled

        self._rate_limiter = RateLimiter(window_s=ALERT_DEDUP_WINDOW_S)
        self._recent_alerts: list[dict] = []
        self._lock = threading.Lock()

        # TTS engine
        self._tts_engine = None
        if tts_enabled:
            self._init_tts()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def trigger(
        self,
        priority: str,
        category: str,
        message: str,
        latitude: float = 0.0,
        longitude: float = 0.0,
        object_type: str = "",
        distance_m: float = 0.0,
    ) -> None:
        """
        Enqueue an alert.

        Parameters
        ----------
        priority    : CRITICAL | WARNING | INFO
        category    : REFLECTIVITY | LIGHTING | HAZARD | SYSTEM | HEALTH
        message     : Human-readable alert text
        latitude    : GPS latitude of incident
        longitude   : GPS longitude of incident
        object_type : Detected object label
        distance_m  : Distance to object
        """
        dedup_key = f"{priority}:{category}:{message[:40]}"
        if not self._rate_limiter.allow(dedup_key):
            return   # Suppress duplicate within dedup window

        event = AlertEvent(
            rank       = _PRIORITY_RANK.get(priority.upper(), 2),
            priority   = priority.upper(),
            category   = category,
            message    = message,
            latitude   = latitude,
            longitude  = longitude,
            object_type = object_type,
            distance_m  = distance_m,
        )
        self._queue.put(event)

    def get_recent(self, n: int = 20) -> list[dict]:
        """Return last *n* alerts as dicts (thread-safe)."""
        with self._lock:
            return list(self._recent_alerts[-n:])

    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def run(self) -> None:
        log.info("AlertSystem started.")
        while not self._stop_event.is_set():
            try:
                event = self._queue.get(timeout=0.5)
                self._dispatch(event)
                self._queue.task_done()
            except queue.Empty:
                pass
            except Exception as exc:
                log.error("AlertSystem dispatch error: %s", exc, exc_info=True)
        log.info("AlertSystem stopped.")

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, event: AlertEvent) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        alert_dict = {
            "timestamp":   ts,
            "priority":    event.priority,
            "category":    event.category,
            "message":     event.message,
            "latitude":    event.latitude,
            "longitude":   event.longitude,
            "object_type": event.object_type,
            "distance_m":  event.distance_m,
        }

        # Console
        colour = severity_color(event.priority)
        log.info("%s[%s] %s — %s%s",
                 colour, event.priority, event.category,
                 event.message, ANSI_RESET)

        # In-memory history
        with self._lock:
            self._recent_alerts.append(alert_dict)
            if len(self._recent_alerts) > 200:
                self._recent_alerts.pop(0)

        # SocketIO push
        if self._socketio_emit:
            try:
                self._socketio_emit(alert_dict)
            except Exception as exc:
                log.debug("SocketIO emit failed: %s", exc)

        # Database
        if self._db_insert:
            try:
                self._db_insert(
                    priority    = event.priority,
                    category    = event.category,
                    message     = event.message,
                    latitude    = event.latitude,
                    longitude   = event.longitude,
                    object_type = event.object_type,
                    distance_m  = event.distance_m,
                )
            except Exception as exc:
                log.warning("Alert DB insert failed: %s", exc)

        # TTS
        if self._tts_enabled and self._tts_engine:
            self._speak(event.message)

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------

    def _init_tts(self) -> None:
        try:
            import pyttsx3
            self._tts_engine = pyttsx3.init()
            self._tts_engine.setProperty("rate", 160)
            log.info("TTS engine initialised.")
        except Exception as exc:
            log.warning("TTS unavailable: %s", exc)
            self._tts_enabled = False

    def _speak(self, text: str) -> None:
        try:
            self._tts_engine.say(text)
            self._tts_engine.runAndWait()
        except Exception as exc:
            log.debug("TTS speak error: %s", exc)
