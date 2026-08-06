# Edge Based Intelligent Monitoring System with Blockchain Security

An AI-powered intelligent video monitoring system that performs real-time weapon
detection at the edge using a YOLO deep-learning model, with a Flask-based web
dashboard, alerting, and a blockchain-inspired tamper-proof log for security.

---

## Overview

The **Edge Based Intelligent Monitoring System with Blockchain Security** is a
real-time surveillance application that captures live camera feeds, runs YOLO-based
weapon detection locally on the edge, and streams annotated frames to a web
dashboard. Detected threats trigger alerts, screenshots, and recording, while a
blockchain-inspired ledger ensures that detection events and logs are tamper-evident.

This repository is the **Phase 1 stable backup** of the project and contains the
application code, web UI, model-training scripts, and documentation.

---

## Features Currently Completed

- **Real-time camera streaming** (MJPEG) via a Flask `/video` endpoint.
- **YOLO weapon detection** running on the edge (`camera_service.py` / `camera.py`).
- **User authentication** (login / register / logout) with session-based auth.
- **Web dashboard** with a dark glassmorphism UI showing live detection, statistics,
  recent detections, screenshots, and recordings.
- **Screenshot capture** of detected events.
- **Recording** of monitored video clips.
- **Alert notifications** (on-screen pop-ups) for detected events.
- **WhatsApp alert integration** (`whatsapp_sender_phase2.py`).
- **Model training & validation scripts** for the weapon-detection YOLO model.
- **Dataset merge & conversion utilities** for YOLO-format training data.

---

## Project Architecture

```
                 +------------------+        +--------------------------+
  Camera (edge)  |  camera_service  |  --->  |  YOLO Weapon Detector     |
  -------------->|  (capture +      |        |  (ultralytics / ONNX)     |
                 |   inference)     |        +--------------------------+
                 +------------------+                  |
                                          annotated frames + detections
                                                       |
                                                       v
                 +------------------+        +--------------------------+
   User / Admin  |  Flask Web App   |  <--  |  Dashboard / Streaming    |
  <--------------|  (app.py +       |       |  Alerts / Screenshots     |
                 |   phase2_routes) |       |  Recordings / Logs        |
                 +------------------+        +--------------------------+
                                                       |
                                                       v
                 +------------------+        +--------------------------+
   Security      |  Blockchain      |  <--- |  Tamper-proof event log   |
                 |  Ledger (Phase2) |       |  (hash-chained records)   |
                 +------------------+        +--------------------------+
```

The system is designed to run at the **edge**, keeping inference local to reduce
latency and bandwidth usage, while the web dashboard provides a remote monitoring
interface.

---

## Technologies Used

- **Python 3** – core programming language.
- **Flask** – web framework for the dashboard, authentication, and streaming.
- **Ultralytics YOLO** – deep-learning model for weapon detection.
- **OpenCV (cv2)** – image capture, processing, and annotation.
- **NumPy** – numerical operations for frame processing.
- **Werkzeug** – secure password hashing for authentication.
- **HTML / CSS / JavaScript** – user interface (templates + static assets).
- **PyWhatKit** – optional WhatsApp alerting.
- **Git / GitHub** – version control and repository hosting.

---

## Folder Structure

```
Major_project-main/
├── app.py                        # Flask application entry point
├── camera.py                     # Camera service wrapper (YOLO detection)
├── camera_service.py             # Core capture + inference + recording logic
├── phase2_routes.py              # Phase 2 web routes (dashboard interactions)
├── alerts_phase2.py              # Alert notification logic
├── database_phase2.py            # Database / logging helpers
├── whatsapp_sender_phase2.py     # WhatsApp alert sender
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── templates/                    # HTML templates (login, register, index, dashboard)
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   └── dashboard.html
├── static/                       # Static assets (CSS, JS, images)
│   └── css/
│       └── style.css
├── models/                       # Model placement guide (README)
├── runs/                         # Training metrics, plots, confusion matrices
│   └── detect/                   #   (weight *.pt files excluded)
├── train_yolo_weapon_v2.py       # Model training script
├── train_yolo_weapon_yolov8.py   # YOLOv8 training script
├── merge_weapon_datasets_continue_v2.py  # Dataset merge utility
├── convert_voc_to_yolo_weapon.py # VOC to YOLO dataset converter
├── validate_data_yaml_ultralytics.py    # Dataset YAML validator
└── ... (additional test/debug scripts)
```

> **Note:** Large trained model weights (`.pt`), virtual environments, recordings,
> screenshots, and other large media are excluded via `.gitignore` and are **not**
> part of this repository.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mr-sanjay18/major_project_phase_1.git
cd major_project_phase_1
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Place the trained model

Download or copy your trained YOLO model to:

```
runs/detect/final_project_model.pt
```

See [`models/README.md`](models/README.md) for details.

### 5. Run the application

```bash
python app.py
```

Then open your browser at `http://127.0.0.1:5000`.

---

## Requirements

- Python 3.8 or newer.
- A working webcam or camera device (or an MJPEG/RTSP source).
- A YOLO model trained for weapon detection (e.g., `final_project_model.pt`).
- Optional: GPU with CUDA for faster inference (CPU-only also supported by YOLO).
- A GitHub account for cloning / contributing.

---

## Future Work

- **Blockchain log integration** – full tamper-proof chain for all detection events.
- **Multi-camera support** – monitor several camera feeds simultaneously.
- **Cloud alerting** – email / SMS / push notifications in addition to WhatsApp.
- **Advanced analytics** – time-series dashboards and threat-pattern insights.
- **Model retraining pipeline** – automated retraining on new threat data.
- **Role-based access control** – admin / operator / viewer permissions.
- **Deployment** – Docker packaging and cloud / edge deployment.

---

## License

This project is provided for educational and research purposes. Please contact the
author for commercial use or redistribution terms.

---

© 2026 Major Project – Edge Based Intelligent Monitoring System with Blockchain Security
