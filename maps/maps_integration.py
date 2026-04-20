"""
SafePath AI — Google Maps Integration Module
=============================================
Posts hazard markers to Google Maps and generates:
  - Static map image URLs for inline dashboard display
  - Navigation links for field teams
  - Hazard report packets for the central DB

Requires a valid GOOGLE_MAPS_API_KEY in config/settings.py or the
GOOGLE_MAPS_KEY environment variable.
"""

import urllib.parse
from dataclasses import dataclass
from typing import Optional

import requests

from config.logging_config import get_logger
from config.settings import GOOGLE_MAPS_API_KEY, MAPS_HAZARD_ENDPOINT

log = get_logger("maps.integration")

# Static Maps API base URL
_STATIC_MAPS_BASE = "https://maps.googleapis.com/maps/api/staticmap"

# Marker colours per severity
_SEVERITY_COLOURS = {
    "high":   "red",
    "medium": "orange",
    "low":    "yellow",
}

# Hazard icon labels
_HAZARD_LABELS = {
    "poor_reflectivity": "R",
    "speed_breaker":     "S",
    "sharp_turn":        "T",
    "pothole":           "P",
    "poor_lighting":     "L",
    "road_sign":         "G",
    "default":           "H",
}


@dataclass
class HazardReport:
    latitude:    float
    longitude:   float
    hazard_type: str
    severity:    str         # high | medium | low
    description: str = ""
    maps_url:    str = ""    # Populated by MapsIntegration.build_static_map_url()
    nav_url:     str = ""    # Google Maps navigation link


class MapsIntegration:
    """
    Generates Google Maps URLs and optionally pushes hazard data to a
    remote endpoint.

    Parameters
    ----------
    api_key : str
        Google Maps API key.  Set to empty string to disable API calls
        (static map links will still reference a placeholder).
    """

    def __init__(self, api_key: str = GOOGLE_MAPS_API_KEY):
        self._api_key = api_key
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "SafePath-AI/1.0"})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_report(
        self,
        latitude:    float,
        longitude:   float,
        hazard_type: str,
        severity:    str   = "medium",
        description: str   = "",
        nearby_markers: list[HazardReport] | None = None,
    ) -> HazardReport:
        """
        Build a HazardReport with all URL fields populated.

        Parameters
        ----------
        nearby_markers : list[HazardReport], optional
            Additional markers to include on the static map.
        """
        report = HazardReport(
            latitude    = latitude,
            longitude   = longitude,
            hazard_type = hazard_type,
            severity    = severity,
            description = description,
        )
        report.maps_url = self.build_static_map_url(
            report, nearby_markers=nearby_markers or []
        )
        report.nav_url = self.navigation_url(latitude, longitude)

        log.info(
            "Hazard report built: %s @ (%.5f, %.5f) [%s]",
            hazard_type, latitude, longitude, severity,
        )
        return report

    def build_static_map_url(
        self,
        primary: HazardReport,
        nearby_markers: list[HazardReport] | None = None,
        zoom: int = 16,
        size: str = "600x400",
    ) -> str:
        """
        Build a Google Static Maps API URL with hazard marker(s).

        Returns the full URL string (no network request made).
        """
        if not self._api_key or self._api_key.startswith("YOUR_"):
            return self._placeholder_url(primary.latitude, primary.longitude)

        colour = _SEVERITY_COLOURS.get(primary.severity, "red")
        label = _HAZARD_LABELS.get(primary.hazard_type, _HAZARD_LABELS["default"])

        params: dict[str, str] = {
            "center": f"{primary.latitude},{primary.longitude}",
            "zoom":   str(zoom),
            "size":   size,
            "maptype": "roadmap",
            "key":    self._api_key,
        }

        # Primary marker
        markers = [f"color:{colour}|label:{label}|{primary.latitude},{primary.longitude}"]

        # Additional markers
        for m in (nearby_markers or []):
            mc = _SEVERITY_COLOURS.get(m.severity, "yellow")
            ml = _HAZARD_LABELS.get(m.hazard_type, "H")
            markers.append(f"color:{mc}|label:{ml}|{m.latitude},{m.longitude}")

        # Build query string (markers need multiple values)
        qs = urllib.parse.urlencode(params)
        for marker in markers:
            qs += f"&markers={urllib.parse.quote(marker)}"

        return f"{_STATIC_MAPS_BASE}?{qs}"

    @staticmethod
    def navigation_url(lat: float, lon: float) -> str:
        """Google Maps navigation link that opens in any browser / Maps app."""
        return f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"

    def fetch_static_map_bytes(
        self, url: str, timeout: int = 10
    ) -> Optional[bytes]:
        """
        Download the static map image as raw bytes (JPEG/PNG).
        Returns None on failure.
        """
        if "placeholder" in url or not self._api_key:
            return None
        try:
            resp = self._session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            log.warning("Static map fetch failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Batch helper
    # ------------------------------------------------------------------

    def build_hazard_geojson(self, markers: list[HazardReport]) -> dict:
        """
        Convert a list of HazardReports to a GeoJSON FeatureCollection
        for dashboard map rendering.
        """
        features = []
        for m in markers:
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [m.longitude, m.latitude],
                },
                "properties": {
                    "hazard_type": m.hazard_type,
                    "severity":    m.severity,
                    "description": m.description,
                    "nav_url":     m.nav_url,
                    "maps_url":    m.maps_url,
                },
            })
        return {"type": "FeatureCollection", "features": features}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _placeholder_url(lat: float, lon: float) -> str:
        """Return an OpenStreetMap tile URL as a free placeholder."""
        return (
            f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}"
            f"&zoom=16#map=16/{lat}/{lon}"
        )
