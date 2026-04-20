"""
SafePath AI — Central Configuration
====================================
All system-wide constants, thresholds, and configurable parameters.
Edit this file to tune the system for different deployment environments.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Base Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
LOG_DIR = BASE_DIR / "logs"
MODEL_DIR = BASE_DIR / "ai_detection" / "models"
STATIC_DIR = BASE_DIR / "dashboard" / "static"

# Ensure required directories exist
for _d in [DATABASE_DIR, LOG_DIR, MODEL_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DATABASE_PATH = str(DATABASE_DIR / "safepath.db")

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0                      # USB camera index (0 = default)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS_TARGET = 30
FRAME_BUFFER_SIZE = 5                  # Circular frame buffer depth
CAMERA_RECONNECT_DELAY_S = 3.0        # Seconds between reconnect attempts

# ---------------------------------------------------------------------------
# AI Detection
# ---------------------------------------------------------------------------
MODEL_PATH = str(MODEL_DIR / "yolov8n.onnx")
DETECTION_CONFIDENCE_THRESHOLD = 0.45
DETECTION_NMS_THRESHOLD = 0.40
DETECTION_INPUT_SIZE = (640, 640)

# Known class labels (COCO + custom road classes appended)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
    # Custom road safety classes
    "speed_breaker", "sharp_turn", "lane_marking", "road_sign",
    "pothole", "hazard_zone",
]

ROAD_SAFETY_CLASSES = {
    "speed_breaker", "sharp_turn", "lane_marking", "road_sign",
    "pothole", "hazard_zone", "stop sign", "traffic light",
}

# ---------------------------------------------------------------------------
# Retro-Reflectivity Thresholds (per IRC 67 / IRC 35)
# ---------------------------------------------------------------------------
# Values expressed as normalised pixel intensity ratio (0–1)
REFLECTIVITY_THRESHOLDS = {
    "GOOD":     0.70,    # >= 70 % → Good
    "MODERATE": 0.45,    # 45–70 % → Moderate
    "POOR":     0.25,    # 25–45 % → Poor
    # < 25 % → Critical
}

# Minimum compliant retro-reflectivity (IRC standard approximation)
IRC_MINIMUM_REFLECTIVITY = 0.35

# ---------------------------------------------------------------------------
# Lighting Detection
# ---------------------------------------------------------------------------
# Lux thresholds (BH1750 hardware) or frame-luminance proxy (0–255 px scale)
DAYLIGHT_LUX_MIN    = 1000     # BH1750 lux
DUSK_LUX_MIN        = 100
NIGHT_LUX_MAX       = 100
SHADOW_LUMINANCE    = 60       # Frame mean pixel value

# Frame-luminance thresholds (used when hardware sensor absent)
LUMINANCE_DAYLIGHT  = 150
LUMINANCE_DUSK      = 80
LUMINANCE_NIGHT     = 40

# ---------------------------------------------------------------------------
# Distance Estimation
# ---------------------------------------------------------------------------
FOCAL_LENGTH_PX     = 800           # Calibrated focal length in pixels
KNOWN_OBJECT_WIDTH_M = 0.6          # Reference object width (standard sign)

# Progressive alert distances (metres)
ALERT_DISTANCES_M = [100, 80, 70, 60, 50, 40, 30, 20, 10]

# ---------------------------------------------------------------------------
# GPS
# ---------------------------------------------------------------------------
GPS_PORT              = "/dev/ttyAMA0"    # Serial port (Raspberry Pi)
GPS_BAUDRATE          = 9600
GPS_TIMEOUT_S         = 2.0
GPS_SIGNAL_LOST_TIMEOUT_S = 10.0          # Raise warning after this gap
GPS_DEAD_RECKONING    = True              # Estimate position when signal lost

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
ALERT_DEDUP_WINDOW_S  = 5.0       # Skip repeated identical alerts within N s
AUDIO_ALERTS_ENABLED  = False     # TTS via pyttsx3 (disable on headless build)
CRITICAL_ALERT_SOUND  = "critical.wav"

# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HOST        = "0.0.0.0"
DASHBOARD_PORT        = 5000
DASHBOARD_DEBUG       = False
SECRET_KEY            = os.environ.get("SAFEPATH_SECRET", "changeme-in-production-abc123!")
API_TOKEN             = os.environ.get("SAFEPATH_API_TOKEN", "safepath-token-dev-2024")

# ---------------------------------------------------------------------------
# Google Maps
# ---------------------------------------------------------------------------
GOOGLE_MAPS_API_KEY   = os.environ.get("GOOGLE_MAPS_KEY", "YOUR_GOOGLE_MAPS_API_KEY")
MAPS_HAZARD_ENDPOINT  = "https://maps.googleapis.com/maps/api/staticmap"

# ---------------------------------------------------------------------------
# Health Monitoring
# ---------------------------------------------------------------------------
HEALTH_POLL_INTERVAL_S  = 5
CPU_ALERT_THRESHOLD_PCT = 85.0
RAM_ALERT_THRESHOLD_PCT = 80.0

# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------
SYSTEM_NAME    = "SafePath AI"
SYSTEM_VERSION = "1.0.0"
LOG_LEVEL      = "INFO"          # DEBUG | INFO | WARNING | ERROR
MAX_LOG_BYTES  = 5 * 1024 * 1024  # 5 MB per log file
LOG_BACKUP_COUNT = 5
