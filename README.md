<div align="center">

# Hybrid Crowd Analysis Framework

**Real-Time Crowd Counting, Density Estimation & Stampede Risk Detection**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red?logo=pytorch)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://ultralytics.com/)
[![Flask](https://img.shields.io/badge/Flask-MJPEG%20Dashboard-black?logo=flask)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

*An end-to-end 7-module AI pipeline combining YOLOv8, CSRNet, Lucas-Kanade Optical Flow, and a 3×3 Grid EMA Risk Engine behind a multi-threaded Flask dashboard.*

</div>

---

## Overview

Single-model crowd monitoring systems fail at one of the two extremes: object detectors like YOLO miss heavily occluded people in dense crowds, while density networks like CSRNet produce noisy counts in sparse scenes and cannot track individual motion.

This framework solves both with a **3-phase hybrid switching pipeline**:
1. **Sparse scenes (`<= 10` people):** Uses **YOLOv8** bounding boxes + Gaussian spatial density.
2. **Transition & Dense scenes:** Automatically switches to **CSRNet (VGG-16 + dilated convolutions)** for pixel-level density heatmaps.
3. **Kinetic Anomaly Detection:** Combines **Lucas-Kanade sparse optical flow** with a **3×3 Grid EMA Risk Engine** and adaptive thresholding (`mean + 1.0 + 2.0 * std`) to classify `SAFE`, `MODERATE`, and `HIGH RISK` states and save forensic snapshots.

---

## System Architecture

```
Video Input (Upload / Webcam / File)
   │
   ▼
[1] Preprocessing (preprocessing/processor.py)
    └─ Resize 800×600 + CLAHE low-light contrast enhancement
   │
   ├──► [2] YOLOv8 Detector (detection/yolo_detector.py)       ──┐
   ├──► [3] CSRNet + Gaussian Density (density/csrnet.py)       ──┼──► Hybrid Fusion Switch
   └──► [4] Lucas-Kanade Optical Flow (motion/flow_calculator.py)──┘    (3-Phase Switching)
                                                                          │
                                                                          ▼
[5] 3×3 Grid EMA Risk Engine (anomaly/risk_engine.py)
    └─ Congestion + Kinetic Panic scoring on 150-frame rolling baseline
   │
   ├──► [6] Visualization Dashboard (visualization/dashboard.py) → Flask MJPEG (/video_feed)
   └──► [7] Telemetry & Alerts (alert/telemetry_engine.py)       → CSV logs + JPEG snapshots
```

---

## Visual Results

| Dense Crowd (CSRNet Heatmap) | 3×3 Grid Anomaly Detection |
|---|---|
| ![CSRNet Dashboard](assets/dashboard_csrnet.png) | ![Anomaly Dashboard](assets/dashboard_anomaly.png) |

---

## Performance & Evaluation

### Reproducible Local Evaluation (`python evaluate.py`)

Running the full 7-module pipeline (`weights/best.pt` + `models/csrnet/csrnet_model.pth`) on sample test videos:

```text
========================================================================
HYBRID CROWD ANALYSIS FRAMEWORK — REPRODUCIBLE EVALUATION RUN
========================================================================
[INFO] CSRNet loaded from models/csrnet/csrnet_model.pth on cpu
Device          : cpu
CSRNet Ready    : True
YOLO Weights    : weights/best.pt (exists=True)
------------------------------------------------------------------------
[36510-411342239.mp4]   frames=25 | avg=771.4ms (1.30 FPS) | count=8..12 (avg 10.1)    | CSRNet=56%  | motion=2.99 | peak_risk=SAFE (0.0%)
[6387-191695740.mp4]    frames=25 | avg=767.9ms (1.30 FPS) | count=26..33 (avg 28.8)   | CSRNet=100% | motion=1.99 | peak_risk=SAFE (0.0%)
[test_case_3_anomaly.mp4] frames=25 | avg=751.1ms (1.33 FPS) | count=327..387 (avg 351.3)| CSRNet=100% | motion=0.85 | peak_risk=HIGH RISK (100.0%)
========================================================================
```

### Reference Architecture Benchmarks

| Model | Dataset | Metric | Value | Notes |
|---|---|---|---|---|
| **YOLOv8-Small** | CrowdHuman | mAP@0.5 | **85.9%** | Reference benchmark (`weights/best.pt` is COCO-pretrained YOLOv8n for out-of-the-box inference) |
| **YOLOv8-Small** | CrowdHuman | Precision / Recall | **86.1% / 83.4%** | Reference benchmark |
| **CSRNet** | ShanghaiTech Part A | MAE / MSE | **68.2 / 115.0** | High-density benchmark |
| **CSRNet** | ShanghaiTech Part B | MAE / MSE | **10.6 / 16.0** | Street-level benchmark |

![Precision-Recall Curve](assets/pr_curve.png)

---

## Project Structure

```
├── main.py                      # 7-module AsyncInferenceThread & CSRNetEstimator + CLI runner
├── evaluate.py                  # Reproducible end-to-end pipeline benchmark script
├── demo_modules.py              # Standalone per-module visual demo runner
├── setup_and_run.sh             # One-command environment setup & dashboard launch
├── requirements.txt             # Python dependencies
│
├── web/
│   ├── app.py                   # Multi-threaded Flask server (reader, inference, collector)
│   └── templates/index.html     # Live MJPEG dashboard UI (upload, webcam, metrics)
│
├── preprocessing/processor.py   # Module 1: Frame resize (800×600) & CLAHE enhancement
├── detection/yolo_detector.py   # Module 2: YOLOv8 person detection (class 0)
├── density/
│   ├── csrnet.py                # Module 3: CSRNet VGG-16 + dilated conv architecture
│   ├── csr_estimator.py         # CSRNet inference helper
│   └── density_estimator.py     # Gaussian spatial density fallback & 3×3 grid counts
├── motion/flow_calculator.py    # Module 4: Lucas-Kanade sparse optical flow + ROI masking
├── anomaly/risk_engine.py       # Module 5: 3×3 Grid EMA Risk Engine & adaptive thresholds
├── visualization/dashboard.py   # Module 6: Bounding boxes, heatmap & 3×3 risk grid overlay
├── alert/telemetry_engine.py    # Module 7: Cooldown-throttled CSV telemetry & snapshots
│
├── weights/best.pt              # Bundled YOLOv8n weights (~6.2 MB)
├── models/csrnet/csrnet_model.pth # Bundled CSRNet weights (~62 MB)
└── assets/                      # README screenshots & PR curve
```

---

## Quick Start

### 1. Clone & Launch (Weights Included)

```bash
git clone https://github.com/rahulkarthick/rahul-final.git
cd rahul-final
chmod +x setup_and_run.sh
./setup_and_run.sh
```

Then open **http://127.0.0.1:5001** in your browser.

### 2. Manual Setup

```bash
python3 -m venv crowd_env
source crowd_env/bin/activate
pip install -r requirements.txt

# Start the Flask web dashboard
python3 web/app.py

# Or run the reproducible evaluation benchmark
python3 evaluate.py

# Or run the CLI pipeline on a video / webcam (0)
python3 main.py --source path/to/video.mp4
```

---

## Flask API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Live web dashboard UI |
| `/video_feed` | `GET` | MJPEG annotated video stream |
| `/api/metrics` | `GET` | Live JSON (`count`, `density`, `motion`, `risk`, `csrnet_active`, `anomaly_score`) |
| `/api/set_source` | `POST` | Switch source via MP4 upload or JSON `{"source": 0}` (webcam) |

---

## Author

**Rahul D** — MCA Final Year Project, Anna University, Chennai  
[![GitHub](https://img.shields.io/badge/GitHub-rahulkarthick-black?logo=github)](https://github.com/rahulkarthick) · License: [MIT](LICENSE)
