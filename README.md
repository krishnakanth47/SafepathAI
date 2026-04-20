# SafePath AI 🛣️
### AI-Powered Retro-Reflectivity Measurement & Road Safety System

> Designed for deployment on NHAI highways · Runs on Raspberry Pi 4 / NVIDIA Jetson Nano  
> Python 3.10+ · OpenCV · Flask · SocketIO · SQLite

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Folder Structure](#folder-structure)
4. [Hardware Requirements](#hardware-requirements)
5. [Software Installation](#software-installation)
6. [Configuration](#configuration)
7. [Running the System](#running-the-system)
8. [Dashboard](#dashboard)
9. [API Reference](#api-reference)
10. [Hardware Wiring](#hardware-wiring)
11. [Deployment Guide](#deployment-guide)
12. [Module Documentation](#module-documentation)

---

## Overview

SafePath AI is a vehicle-mounted intelligent road safety monitoring platform that:

- 📷 **Captures** continuous road video at 15–30 FPS
- 🎯 **Detects** road signs, lane markings, speed breakers, sharp turns, and potholes
- 🔆 **Measures** retro-reflectivity of road markings and signboards (IRC 67 / IRC 35)
- 🌙 **Assesses** ambient lighting conditions (BH1750 sensor + frame analysis)
- 📍 **Tracks** GPS position with signal-loss dead-reckoning
- 🚨 **Alerts** drivers with progressive hazard warnings ("Sharp turn in 80m → 70m → …")
- 📊 **Streams** real-time telemetry to a web dashboard
- 🗺️ **Integrates** with Google Maps for hazard reporting
- 💾 **Logs** all data to SQLite with full inspection history

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      SafePath AI System                         │
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────────┐   │
│  │  Camera  │───▶│ AI Detector  │───▶│ Reflectivity Anal.  │   │
│  │ Capture  │    │ (YOLO/CV)    │    │ (IRC 67/35)         │   │
│  └──────────┘    └──────────────┘    └─────────────────────┘   │
│                         │                       │               │
│  ┌──────────┐    ┌──────▼───────┐    ┌──────────▼──────────┐   │
│  │   GPS    │    │  Distance    │    │   Alert System      │   │
│  │ Module   │    │  Estimator   │    │  (Critical/Warn/Info│   │
│  └────┬─────┘    └──────────────┘    └──────────┬──────────┘   │
│       │                                         │               │
│  ┌────▼─────┐    ┌──────────────┐    ┌──────────▼──────────┐   │
│  │ Lighting │    │ Health Mon.  │    │  Flask Dashboard    │   │
│  │ Detector │    │ (CPU/RAM/Tmp)│    │  + REST API         │   │
│  └──────────┘    └──────────────┘    └─────────────────────┘   │
│                                                                 │
│  ┌──────────────────────────┐    ┌───────────────────────────┐  │
│  │     SQLite Database      │    │   Google Maps Integration  │  │
│  │ (inspections/alerts/gps) │    │   (Hazard GeoJSON)        │  │
│  └──────────────────────────┘    └───────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
SafepathAI/
├── main.py                         ← System entry point
├── requirements.txt
├── .env.example                    ← Copy to .env and fill API keys
│
├── config/
│   ├── settings.py                 ← All constants and thresholds
│   └── logging_config.py           ← Rotating-file + console logging
│
├── camera/
│   └── capture.py                  ← Threaded camera capture + circular buffer
│
├── ai_detection/
│   ├── detector.py                 ← YOLOv8 ONNX + classical CV fallback
│   └── models/                     ← Place ONNX model weights here
│
├── retro_reflectivity/
│   └── reflectivity.py             ← IRC 67/35 reflectivity measurement
│
├── gps/
│   └── gps_module.py               ← NEO-6M serial reader + simulation
│
├── lighting/
│   └── lighting.py                 ← BH1750 I2C + frame luminance fallback
│
├── distance/
│   └── distance_estimator.py       ← Focal-length distance + progressive alerts
│
├── alerts/
│   └── alert_system.py             ← Priority queue + SocketIO + TTS + DB
│
├── dashboard/
│   ├── app.py                      ← Flask + SocketIO server + REST API
│   ├── templates/index.html        ← Real-time dark-mode dashboard
│   └── static/
│       ├── style.css
│       └── dashboard.js
│
├── database/
│   ├── db_manager.py               ← Thread-safe SQLite CRUD
│   └── schema.sql                  ← Database schema (auto-applied)
│
├── maps/
│   └── maps_integration.py         ← Google Maps / OpenStreetMap hazard URLs
│
└── utils/
    ├── health_monitor.py           ← CPU/RAM/temperature/device monitoring
    └── helpers.py                  ← Geo math, rate limiter, retry decorator
```

---

## Hardware Requirements

### Vehicle-Mounted System (Primary)

| Component | Specification | Purpose |
|-----------|--------------|---------|
| Processor | Raspberry Pi 4 (4 GB) or NVIDIA Jetson Nano | Main compute |
| Camera | USB 1080p or CSI Ribbon (Pi Camera v2) | Road imaging |
| GPS | NEO-6M GNSS Module | Location tracking |
| Light Sensor | BH1750 (I2C) | Ambient lux measurement |
| IR LED Array | 850 nm, 5 W | Night illumination |
| LTE Module | 4G USB Dongle / HAT | Cloud sync |
| Storage | 64 GB+ microSD or SSD | Local data logging |
| Power | 12 V vehicle supply → 5 V/3 A buck converter | Always-on |

### Optional Drone Platform

| Component | Purpose |
|-----------|---------|
| Flight Controller (Pixhawk) | Autonomous navigation |
| Gimbal Camera | Stabilised road survey |
| GPS Module | Flight position |
| Telemetry Radio | Ground-station link |

---

## Software Installation

```bash
# 1. Clone / copy SafepathAI folder to device
cd SafepathAI

# 2. Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Linux / Pi
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
nano .env                       # Fill in your API keys
```

### Raspberry Pi — Additional Setup

```bash
# Enable camera
sudo raspi-config
# → Interface Options → Camera → Enable

# Enable I2C (for BH1750)
sudo raspi-config
# → Interface Options → I2C → Enable

# Enable serial (for GPS NEO-6M)
sudo raspi-config
# → Interface Options → Serial Port
#   Shell over serial → No
#   Serial port hardware → Yes

# Install system packages
sudo apt-get update
sudo apt-get install -y python3-smbus i2c-tools

# Verify BH1750 visible on I2C
sudo i2cdetect -y 1
# Should show 0x23 or 0x5C
```

---

## Configuration

All settings are in `config/settings.py`.  Key parameters:

| Setting | Default | Description |
|---------|---------|-------------|
| `CAMERA_INDEX` | 0 | USB camera index |
| `CAMERA_WIDTH/HEIGHT` | 1280×720 | Capture resolution |
| `GPS_PORT` | /dev/ttyAMA0 | Serial port for NEO-6M |
| `REFLECTIVITY_THRESHOLDS` | 0.70/0.45/0.25 | Good/Moderate/Poor cutoffs |
| `IRC_MINIMUM_REFLECTIVITY` | 0.35 | Minimum IRC-compliant value |
| `ALERT_DISTANCES_M` | [100,80,…,10] | Progressive alert distances |
| `DASHBOARD_PORT` | 5000 | Flask server port |
| `GOOGLE_MAPS_API_KEY` | — | Set via `.env` |

---

## Running the System

```bash
# Full system (GPS simulation on PC, webcam):
python main.py --demo

# On vehicle with real GPS and camera:
python main.py

# GPS simulation only (no serial hardware):
python main.py --gps-sim

# Headless (no dashboard):
python main.py --demo --no-dashboard

# Custom camera index:
python main.py --camera 1
```

### Auto-start on Boot (Linux / Raspberry Pi)

```bash
# Create systemd service
sudo nano /etc/systemd/system/safepath.service
```

```ini
[Unit]
Description=SafePath AI Road Safety System
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/SafepathAI
ExecStart=/home/pi/SafepathAI/venv/bin/python main.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable safepath
sudo systemctl start safepath
sudo journalctl -u safepath -f   # View logs
```

---

## Dashboard

Access the real-time monitoring dashboard at:

```
http://localhost:5000
```

#### Features:
- 📍 Live GPS coordinates, speed, and satellite count
- 🔆 Retro-reflectivity value bar with IRC compliance indicator
- 🌙 Lighting condition (Daylight / Dusk / Night / Shadow)
- 🎯 Detected object, confidence, and distance
- 💻 CPU%, RAM%, temperature, camera status, FPS
- 🚨 Live alert feed with colour-coded priorities
- 📋 Inspection history table (paginated, sortable)
- 🗺️ OpenStreetMap hazard overlay

---

## API Reference

All endpoints return JSON.  Protected endpoints require:

```
X-API-Token: safepath-token-dev-2024   (set in .env)
```

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/api/status` | ✗ | Live system telemetry |
| GET | `/api/alerts?limit=50&priority=CRITICAL` | ✗ | Alert history |
| GET | `/api/inspections?limit=100&offset=0` | ✗ | Inspection log |
| GET | `/api/history?page=1&per_page=25` | ✗ | Paginated history |
| GET | `/api/hazards` | ✗ | GeoJSON hazard markers |
| GET | `/api/health` | ✗ | System health snapshot |
| POST | `/api/alert/acknowledge` | ✓ | Acknowledge alert by ID |
| POST | `/api/inspection` | ✓ | Add external inspection record |

Example:
```bash
curl http://localhost:5000/api/status
curl http://localhost:5000/api/alerts?priority=CRITICAL
curl -X POST http://localhost:5000/api/alert/acknowledge \
     -H "X-API-Token: safepath-token-dev-2024" \
     -H "Content-Type: application/json" \
     -d '{"id": 42}'
```

---

## Hardware Wiring

### GPS NEO-6M → Raspberry Pi 4

| NEO-6M Pin | Pi GPIO Pin | Function |
|-----------|------------|---------|
| VCC | Pin 1 (3.3 V) | Power |
| GND | Pin 6 (GND) | Ground |
| TX | Pin 10 (GPIO 15 / UART RX) | Data → Pi |
| RX | Pin 8 (GPIO 14 / UART TX) | Pi → GPS |

### BH1750 (I2C) → Raspberry Pi 4

| BH1750 Pin | Pi GPIO Pin | Function |
|-----------|------------|---------|
| VCC | Pin 1 (3.3 V) | Power |
| GND | Pin 9 (GND) | Ground |
| SDA | Pin 3 (GPIO 2 / SDA1) | I2C Data |
| SCL | Pin 5 (GPIO 3 / SCL1) | I2C Clock |
| ADD | GND | Address 0x23 |

### USB Camera

Connect to any USB 3.0 port. Verify with:
```bash
ls /dev/video*     # Should show /dev/video0
```

### IR LED Array (Night Mode)

> Connect via MOSFET transistor (e.g. IRF540N) controlled by GPIO pin 18.
> Add a 120Ω resistor in series.  Drive with 12 V vehicle supply through MOSFET.

---

## Deployment Guide

### Phase 1: Lab Testing
1. Run `python main.py --demo` on development PC
2. Verify dashboard at `localhost:5000`
3. Check SQLite database at `database/safepath.db`
4. Validate alert generation in console output

### Phase 2: Vehicle Integration
1. Mount Raspberry Pi in weatherproof enclosure
2. Wire camera, GPS, and BH1750 per wiring diagram above
3. Connect to vehicle 12 V supply via 5 V/4 A buck converter
4. Run `python main.py` (with real hardware)
5. Verify GPS fix acquisition (< 5 minutes outdoors)

### Phase 3: ONNX Model Deployment
1. Export YOLOv8n model: `yolo export model=yolov8n.pt format=onnx`
2. Copy `yolov8n.onnx` to `ai_detection/models/`
3. Restart system — AI path activates automatically

### Phase 4: Cloud Integration
1. Set `MQTT_BROKER` in `.env`
2. Implement MQTT publisher in `utils/mqtt_client.py`
3. Subscribe to `safepath/telemetry` on central server

---

## Module Documentation

| Module | Class | Key Methods |
|--------|-------|-------------|
| `camera/capture.py` | `CameraCapture` | `start()`, `get_frame()`, `stop()` |
| `ai_detection/detector.py` | `RoadDetector` | `detect(frame)` → `list[Detection]` |
| `retro_reflectivity/reflectivity.py` | `ReflectivityAnalyzer` | `analyse(frame, detection, dist)` |
| `gps/gps_module.py` | `GPSModule` | `start()`, `get_position()`, `stop()` |
| `lighting/lighting.py` | `LightingDetector` | `analyse(frame)` → `LightingResult` |
| `distance/distance_estimator.py` | `DistanceEstimator` | `estimate(detection)` → `DistanceEstimate` |
| `alerts/alert_system.py` | `AlertSystem` | `trigger(priority, category, message, …)` |
| `dashboard/app.py` | Flask app | `set_state(key, val)`, `emit_alert(dict)` |
| `database/db_manager.py` | Functions | `insert_inspection()`, `get_alerts()`, … |
| `maps/maps_integration.py` | `MapsIntegration` | `build_report(lat, lon, type, severity)` |
| `utils/health_monitor.py` | `HealthMonitor` | `start()`, `latest_metrics`, `stop()` |
| `utils/helpers.py` | Functions | `haversine_m()`, `dead_reckon()`, `retry()` |

---

## Author

**Krishnakanth J**  
AI Engineer & Embedded Systems Architect  
SafePath AI — AI-Powered Retro-Reflectivity Measurement & Road Safety System

---

## License

SafePath AI is developed for NHAI highway safety research and operations.  
All rights reserved © 2024 Krishnakanth J.
