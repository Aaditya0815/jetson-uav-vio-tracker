# Jetson UAV VIO Architecture & Real-Time Edge Target Tracker

<p align="center">
  <img src="https://img.shields.io/badge/Compute-Jetson_Nano_%7C_Orin_Nano_Super-76B900?logo=nvidia&logoColor=white" alt="NVIDIA Jetson" />
  <img src="https://img.shields.io/badge/Inference-TensorRT_FP16_%7C_YOLOv8-76B900?logo=nvidia&logoColor=white" alt="TensorRT FP16" />
  <img src="https://img.shields.io/badge/Autopilot-ArduPilot_EKF3_%7C_MAVLink-00599C" alt="ArduPilot MAVLink" />
  <img src="https://img.shields.io/badge/Video-GStreamer_NVMM_%7C_RTSP-E95420" alt="GStreamer NVMM" />
  <img src="https://img.shields.io/badge/Python-3.6_%7C_3.10-3776AB?logo=python&logoColor=white" alt="Python" />
</p>

An end-to-end **autonomous UAV edge perception, target tracking, and GPS-denied navigation engineering stack** targeting **NVIDIA Jetson Nano 4GB** (Maxwell / JetPack 4.6) and **NVIDIA Jetson Orin Nano Super** (Ampere / JetPack 6) paired with **ArduPilot** flight controllers over **MAVLink**.

This repository brings together two closely linked phases of UAV autonomy engineering:
1. **Real-Time Edge Detection, Multi-Object Tracking & MAVLink Follow Control** ([`jetson_tracker/`](jetson_tracker/) & [`orin_tracker/`](orin_tracker/)) — production-structured TensorRT FP16 YOLOv8 detection, 8-state Kalman SORT / DeepSORT-lite tracking, WebGCS & hardware-accelerated H.264 RTSP streaming, click-to-track target locking (browser or QGroundControl/Mission Planner), and closed-loop `GUIDED`-mode velocity setpoints (`SET_POSITION_TARGET_LOCAL_NED`).
2. **GPS-Denied Visual-Inertial Odometry (VIO) Return-to-Home Architecture** ([`docs/vio_rth_architecture.md`](docs/vio_rth_architecture.md)) — hardware-in-the-loop navigation design covering closed-loop camera STROBE synchronization (`CAMERA_FEEDBACK` Msg 180), hover-degeneracy nullspace elimination, single-precision `sqrtVINS`, ArduPilot EKF3 Z-axis covariance inflation, and kinematically decoupled FILO breadcrumb Return-to-Home.

---

## System Architecture

### 1. Real-Time Edge Target Tracking & MAVLink Follow Pipeline

```mermaid
flowchart TB
    subgraph Edge["NVIDIA Jetson (Nano 4GB / Orin Nano Super)"]
        direction TB
        Cam["USB Camera (1280x720 MJPEG)<br/>ThreadedCamera (queue-of-1, drop-old)"]
        Gst["GStreamer Hardware Decode<br/>v4l2src -> nvv4l2decoder -> nvvidconv -> BGR"]
        Det["TensorRT FP16 Detector<br/>YOLOv8n @ 416 (Nano) / YOLOv8s @ 640 (Orin)"]
        Trk["SORT / DeepSORT-Lite Tracker<br/>8-State Kalman + Anti-ID-Theft Velocity Gating<br/>+ HSV Bhattacharyya Re-ID (Orin)"]
        Web["WebGCS (HTTP :5000)<br/>MJPEG + Browser Click-to-Lock"]
        Rtsp["RTSP Server (:8554/live)<br/>Hardware H.264 for QGC / Mission Planner"]
        Ctrl["MAVLink Follow Controller<br/>P-Control + EMA Filter + Dead Zone<br/>+ 1 Hz Heartbeat Watchdog"]

        Cam --> Gst --> Det --> Trk
        Trk --> Web
        Trk --> Rtsp
        Web -->|"Locked Track ID"| Ctrl
        Rtsp -.->|"MAV_CMD_CAMERA_TRACK_POINT"| Ctrl
    end

    subgraph Flight["Flight Management Unit (ArduPilot)"]
        FC["CUAV X7+ / Pixhawk (GUIDED Mode)<br/>SET_POSITION_TARGET_LOCAL_NED (BODY_NED)"]
    end

    Ctrl -->|"MAVLink UART (/dev/ttyTHS1) or UDP"| FC
```

### 2. Platform Comparison: Jetson Nano vs. Jetson Orin Nano Super

Both codebases enforce strict **Abstract Base Class (`ABC`) hardware boundaries** (`ICameraSource`, `IDetector`, `ITracker`) so cameras, inference backends, or trackers can be swapped without modifying orchestration or flight-control logic.

| Subsystem | `jetson_tracker/` (Jetson Nano 4GB) | `orin_tracker/` (Jetson Orin Nano Super) |
| :--- | :--- | :--- |
| **GPU / JetPack** | 128-core Maxwell, JetPack 4.6 (Ubuntu 18.04, Python 3.6) | 1024-core Ampere (67 TOPS), JetPack 6 (Ubuntu 22.04, Python 3.10) |
| **Detector** | YOLOv8n (`416x416`, FP16 TensorRT, 1 GB workspace cap) | YOLOv8s (`640x640`, FP16 TensorRT, 4 GB workspace) |
| **Tracker** | 8-state Kalman SORT (`[cx, cy, a, h, vx, vy, va, vh]`), IoU + center-distance fallback, velocity direction gating | Enhanced SORT / DeepSORT-lite with VIP target pre-match, HSV histogram Bhattacharyya matching & dynamic Q/R scaling |
| **GStreamer Path** | `nvv4l2decoder` → NVMM `I420` → CPU `videoconvert` (bypasses JetPack 4.6 chroma-plane bug) | Direct `nvv4l2decoder` → `nvvidconv` `BGRx` (JetPack 5/6 fix) |
| **Throughput** | **25.7 FPS** live GUI / **40.3 FPS** headless (`113.1 ms → ~34 ms` detector latency, `3.3×` speedup) | **30 FPS** camera-limited (~8–17 ms TensorRT FP16 inference, 60 Hz internal loop capable) |
| **Thermal Policy** | Dynamic frame-skipping at 75°C / 82°C for passive heatsink | Active fan thermal curve (90°C / 95°C thresholds) |
| **Follow Control** | `BODY_NED` P-controller + EMA filter, `40 px` dead zone, `10 Hz` setpoints | `BODY_NED` P-controller + EMA filter, `20 px` dead zone, `20 Hz` setpoints |
| **Target Lock UI** | Local OpenCV window, WebGCS (`:5000`), and QGC RTSP click | Local window (3-phase hit testing), WebGCS (`:5000`), Mission Planner & QGC RTSP click |

---

## Key Engineering Highlights

* **End-to-End Edge Pipeline Optimization (`113.1 ms → ~34 ms`, 3.3× Speedup):** Replaced slow Python/NumPy preprocessing with single-call C++ `cv2.dnn.blobFromImage()` (`18.7 ms → ~6 ms`), scaled Jetson Nano input to `416×416` FP16 (`55.9 ms → ~25 ms`), added pre-argmax target-class mask filtering (`37.1 ms → ~3 ms`), and decoupled capture into a drop-old queue-of-1 `ThreadedCamera` daemon to reach **25.7 FPS live GUI / 40.3 FPS headless**.
* **Occlusion & ID-Swap Hardening:** Both trackers combine 8-state constant-velocity Kalman filtering with velocity-direction dot-product gating, edge-aware `2×` ghost survival for targets temporarily leaving the frame, and (on Orin) HSV Bhattacharyya appearance scoring to prevent ghost ID theft.
* **GLib / GTK / GStreamer Deadlock & Signal Fix:** Resolved C-level `SIGINT` swallowing and GTK/GLib main-loop deadlocks when running `GstRtspServer` alongside OpenCV in headless and GUI modes (`_thread.interrupt_main()` propagation + clean signal handling).
* **GPS-Denied VIO Return-to-Home Design ([`docs/vio_rth_architecture.md`](docs/vio_rth_architecture.md)):**
  * **Closed-Loop Hardware Trigger (`Msg 180`):** Uses physical AR0234 MIPI-CSI2 `STROBE` feedback into the CUAV X7+ input-capture pin (`CAMERA_FEEDBACK`, MAVLink Msg 180) instead of open-loop `CAMERA_TRIGGER` (Msg 112), removing time-delay `t_d` from the VIO state vector to eliminate the hover-degeneracy unobservable nullspace ($\partial e / \partial t_d \to 0$).
  * **Single-Precision Stability (`sqrtVINS`):** Tracks the Cholesky factor $L$ ($P = LL^T$) to guarantee positive semi-definiteness under 32-bit float arithmetic on Cortex-A57.
  * **EKF3 Z-Axis Covariance Inflation:** Zeroes `z` and inflates `cov_z → 9999.0` upstream of MAVROS so ArduPilot EKF3 mathematically ignores drifting monocular Z and trusts the MS5611 barometer.
  * **Kinematically Decoupled FILO RTH:** Distance-triggered breadcrumbs ($\Delta d > 1.0\text{ m}$), fixed-yaw reverse translation to prevent yaw-pitch mixer saturation, and a dynamically expanding/contracting arrival sphere $r_{\text{tol}} = 0.3 + 0.02 \int |ds|$.

---

## Repository Structure

```text
jetson-uav-vio-tracker/
├── docs/
│   ├── vio_rth_architecture.md      # Complete GPS-denied VIO RTH architecture & math defense
│   └── handover_reference.md        # Jetson Nano system manual, debugging log & hardware swap guide
├── jetson_tracker/                  # Jetson Nano 4GB (JetPack 4.6 / YOLOv8n / TensorRT 8.0)
│   ├── main.py                      # Pipeline orchestrator & thermal manager
│   ├── config/settings.yaml         # Camera, detector, tracker, MAVLink, WebGCS & RTSP config
│   ├── perception/
│   │   ├── camera/                  # ICameraSource, USBCamera (GStreamer), ThreadedCamera
│   │   ├── detector/                # IDetector, TensorRTDetector (FP16)
│   │   └── tracker/                 # ITracker, SORTTracker (8-state Kalman)
│   ├── control/mavlink_controller.py
│   ├── communication/               # WebGCS (HTTP MJPEG) & GstRtspServer (H.264)
│   ├── launch/                      # start_tracker.sh & verify_link.sh
│   └── tools/                       # ONNX export, TensorRT build, camera/detector profilers
└── orin_tracker/                    # Jetson Orin Nano Super (JetPack 6 / YOLOv8s / TensorRT 8.6+)
    ├── main.py                      # 30–60 FPS orchestrator with 3-phase click hit-testing
    ├── config/settings.yaml
    ├── perception/                  # Modular camera, TensorRT detector & DeepSORT-lite tracker
    ├── control/mavlink_controller.py
    ├── communication/               # WebGCS & hardware H.264 RTSP streamer
    ├── launch/                      # Orin launch & MAVLink link verification scripts
    └── tools/                       # Export, TensorRT engine compilation & benchmarks
```

---

## Quick Start

Model weights (`.pt`, `.onnx`, `.engine`) are excluded from version control because TensorRT `.engine` binaries are GPU-architecture-specific (Maxwell vs. Ampere).

### 1. Export YOLOv8 to ONNX (Development Machine)

```bash
pip install ultralytics onnx

# For Jetson Nano (416x416 YOLOv8n):
cd jetson_tracker
python tools/export_onnx_416.py

# For Jetson Orin Nano Super (640x640 YOLOv8s):
cd orin_tracker
python tools/export_onnx.py
```

### 2. Compile FP16 TensorRT Engine (On Target Jetson)

Transfer the generated `.onnx` file into `models/` on your Jetson and compile:

```bash
# Jetson Nano:
cd jetson_tracker
python3 tools/build_engine.py

# Jetson Orin Nano Super:
cd orin_tracker
python3 tools/build_engine.py
```

### 3. Configure & Launch

Update `config/settings.yaml` with your flight controller UART (`/dev/ttyTHS1`) or SITL UDP endpoint (`udpout:<GCS_IP>:14552`), then run:

```bash
# Verify MAVLink link & heartbeat
./launch/verify_link.sh

# Start tracker pipeline (add --headless when running without a monitor)
./launch/start_tracker.sh
```

* **WebGCS Click-to-Track UI:** `http://<JETSON_IP>:5000`
* **RTSP Stream (QGC / Mission Planner / VLC):** `rtsp://<JETSON_IP>:8554/live`

For platform-specific setup, see [`jetson_tracker/README.md`](jetson_tracker/README.md), [`orin_tracker/README.md`](orin_tracker/README.md), and [`orin_tracker/MISSION_PLANNER_GUIDE.md`](orin_tracker/MISSION_PLANNER_GUIDE.md).

---

## License

Released under the [MIT License](LICENSE).
