"""
SafePath AI — Shared Utility Helpers
======================================
Reusable, module-agnostic utility functions used across the system.
"""

import math
import time
import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def utc_iso() -> str:
    """Current UTC time as ISO-8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def elapsed_ms(start: float) -> float:
    """Milliseconds elapsed since *start* (from time.perf_counter())."""
    return (time.perf_counter() - start) * 1_000


# ---------------------------------------------------------------------------
# Geo / Math helpers
# ---------------------------------------------------------------------------

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Return great-circle distance in metres between two GPS coordinates.
    Uses the Haversine formula.
    """
    R = 6_371_000  # Earth radius in metres
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Forward azimuth (bearing) in degrees [0, 360) from point 1 to point 2.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.cos(phi2) * math.sin(dlam)
    y = (math.cos(phi1) * math.sin(phi2)
         - math.sin(phi1) * math.cos(phi2) * math.cos(dlam))
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def dead_reckon(lat: float, lon: float, speed_kmh: float,
                heading_deg: float, dt_s: float) -> tuple[float, float]:
    """
    Estimate new (lat, lon) after *dt_s* seconds of movement at *speed_kmh*
    on bearing *heading_deg* using equirectangular approximation.
    """
    distance_m = (speed_kmh / 3.6) * dt_s
    R = 6_371_000
    lat_new = lat + math.degrees(distance_m / R * math.cos(math.radians(heading_deg)))
    lon_new = lon + math.degrees(
        distance_m / R * math.sin(math.radians(heading_deg)) / math.cos(math.radians(lat))
    )
    return lat_new, lon_new


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def bbox_area(bbox: tuple[int, int, int, int]) -> int:
    """Return pixel area of a bounding box (x, y, w, h)."""
    return bbox[2] * bbox[3]


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* to [lo, hi]."""
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Rate limiter / deduplication
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Simple key-based rate limiter.
    Returns True if an action for *key* is allowed (i.e. not throttled).
    """

    def __init__(self, window_s: float = 5.0):
        self._window = window_s
        self._last: dict[str, float] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        if now - self._last.get(key, 0.0) >= self._window:
            self._last[key] = now
            return True
        return False

    def reset(self, key: str) -> None:
        self._last.pop(key, None)


# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------

def retry(max_attempts: int = 3, delay_s: float = 1.0):
    """
    Decorator: retry a function up to *max_attempts* times with *delay_s*
    seconds between attempts.  Raises the last exception on final failure.
    """
    import functools

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        time.sleep(delay_s)
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def format_lat_lon(lat: float, lon: float, decimals: int = 6) -> str:
    """Nicely format a lat/lon pair."""
    return f"{lat:.{decimals}f}°N, {lon:.{decimals}f}°E"


def severity_color(severity: str) -> str:
    """Return ANSI colour prefix for console output."""
    return {
        "CRITICAL": "\033[91m",   # Red
        "WARNING":  "\033[93m",   # Yellow
        "INFO":     "\033[94m",   # Blue
    }.get(severity.upper(), "\033[0m")


ANSI_RESET = "\033[0m"
