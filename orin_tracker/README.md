# Orin Tracker â€” Autonomous Drone Tracking System

Real-time person/vehicle detection, tracking, and drone follow control on the **NVIDIA Jetson Orin Nano Super** (67 TOPS, Ampere GPU).

> **Looking for the Jetson Nano version?** See `../jetson_tracker/` â€” optimised for the Nano's Maxwell GPU with its own settings and workarounds.

---

## Hardware Requirements

| Component | Specification |
|-----------|--------------|
| **Compute** | Jetson Orin Nano Super Developer Kit (8 GB) |
| **JetPack** | 6.x (Ubuntu 22.04, TensorRT 8.6+, Python 3.10) |
| **Camera** | USB webcam (Logitech 720p) connected to USB 3.0 port |
| **Flight Controller** | ArduPilot-compatible FC (via MAVLink over UDP or UART) |
| **GCS** | Mission Planner on Windows PC (<GCS_IP>) |
| **Network** | Ethernet or WiFi between Orin and GCS |

---

## Architecture Overview

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚                  JETSON ORIN NANO SUPER                  â”‚
â”‚                                                         â”‚
â”‚  USB Camera (1280Ã—720 @ 30fps MJPEG)                    â”‚
â”‚       â”‚                                                 â”‚
â”‚       â–¼                                                 â”‚
â”‚  ThreadedCamera (queue-of-1, drop-old)                  â”‚
â”‚       â”‚                                                 â”‚
â”‚       â–¼                                                 â”‚
â”‚  GStreamer: v4l2src â†’ nvv4l2decoder â†’ nvvidconv(BGRx)    â”‚
â”‚       â”‚         â†’ videoconvert(BGR) â†’ appsink           â”‚
â”‚       â”‚                                                 â”‚
â”‚       â–¼                                                 â”‚
â”‚  TensorRT Detector (YOLOv8s, 640Ã—640, FP16)             â”‚
â”‚       â”‚         ~17ms inference on Ampere GPU (FP16)     â”‚
â”‚       â”‚         32 Tensor Cores, 1024 CUDA cores         â”‚
â”‚       â–¼                                                 â”‚
â”‚  SORT Tracker (VIP pre-match + Euclidean fallback)      â”‚
â”‚       â”‚         0-7ms per frame (scales w/ tracks)      â”‚
â”‚       â”‚                                                 â”‚
â”‚       â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”               â”‚
â”‚       â–¼                                 â–¼               â”‚
â”‚  WebGCS (Port 5000)                RTSP Server (8554)   â”‚
â”‚  Click-to-Track UI                 Hardware H.264       â”‚
â”‚       â”‚                                 â”‚               â”‚
â”‚       â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜               â”‚
â”‚                    â–¼                                    â”‚
â”‚  MAVLink Controller (P-control, EMA filter, dead zone)  â”‚
â”‚  <-- Receives MAV_CMD_CAMERA_TRACK_POINT clicks         â”‚
â”‚       â”‚         SET_POSITION_TARGET_LOCAL_NED            â”‚
â”‚       â”‚                                                 â”‚
â”‚       â–¼                                                 â”‚
â”‚  Flight Controller (ArduPilot Guided Mode)              â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

---

## Pipeline Configuration

All settings in `config/settings.yaml`:

### Camera
```yaml
camera:
  device: "/dev/video0"
  width: 1280
  height: 720
  fps: 30                      # 30fps â€” Orin handles full frame rate
  driver: "usb"
```

### Detector
```yaml
detector:
  model_path: "models/yolov8s_640_fp16.engine"
  input_size: 640              # Full 640Ã—640 â€” halves bbox jitter vs 416
  conf_threshold: 0.25         # Higher than Nano (0.15) â€” YOLOv8s is more confident
  iou_threshold: 0.45
  target_classes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20, 21, 22, 23]
```

### Tracker
```yaml
tracker:
  max_age: 120                 # 120 frames at 30fps = 4 seconds
  min_hits: 3                  # 3 detections to confirm
  iou_threshold: 0.2
```

### Follow Control
```yaml
follow:
  connection_string: "udpout:<GCS_IP>:14552"
  baud_rate: 115200
  setpoint_hz: 10
```

---

## Key Differences from Jetson Nano Version

| Feature | Nano (`jetson_tracker/`) | Orin (`orin_tracker/`) | Why |
|---------|--------------------------|------------------------|-----|
| **Model** | YOLOv8n (3.2M params, mAP 37.3) | YOLOv8s (11.2M params, mAP 44.9) | 20% more accurate, Orin runs it faster than Nano ran YOLOv8n |
| **Input** | 416Ã—416 | 640Ã—640 | Better small-object detection, less bounding box jitter |
| **Camera FPS** | 30 | 30 | Standard frame rate for stability |
| **Pipeline FPS** | ~20 (GPU-limited) | ~30 (camera-limited) | Ampere is 10Ã— faster than Maxwell |
| **Thermal** | 75/82Â°C (passive heatsink) | 90/95Â°C (active fan) | Frame-skipping effectively disabled |
| **GStreamer** | I420 workaround for JetPack 4.6 chroma bug | Direct BGRx (bug fixed in JetPack 5+) | Saves ~1ms CPU per frame |
| **TRT Workspace** | 1 GB (4GB RAM limit) | 4 GB (8GB RAM) | More tactics benchmarked = faster engine |
| **Dead Zone** | 40px | 20px | 640px input halves jitter â†’ dead zone can halve |
| **kP_fwd** | 1.2 | 1.5 | Increased for better responsiveness |
| **Python** | 3.6 (Ubuntu 18.04) | 3.10 (Ubuntu 22.04) | Modern syntax, better typing |
| **INT8** | Not supported (Maxwell) | Available (Ampere Tensor Cores) | Future ~2Ã— speedup option |

---

## File Structure

```
orin_tracker/
â”œâ”€â”€ main.py                          # Pipeline orchestrator (entry point)
â”œâ”€â”€ config/
â”‚   â””â”€â”€ settings.yaml                # All tunable parameters
â”œâ”€â”€ perception/
â”‚   â”œâ”€â”€ camera/
â”‚   â”‚   â”œâ”€â”€ interface.py             # ICameraSource + Frame dataclass
â”‚   â”‚   â”œâ”€â”€ usb_camera.py            # GStreamer pipeline (Orin/JetPack 6.x)
â”‚   â”‚   â””â”€â”€ threaded_camera.py       # Background capture thread
â”‚   â”œâ”€â”€ detector/
â”‚   â”‚   â”œâ”€â”€ interface.py             # IDetector + Detection dataclass
â”‚   â”‚   â””â”€â”€ tensorrt_detector.py     # YOLOv8 TensorRT inference
â”‚   â””â”€â”€ tracker/
â”‚       â”œâ”€â”€ interface.py             # ITracker + Track dataclass
â”‚       â””â”€â”€ sort_tracker.py          # SORT with VIP lock + Euclidean fallback
â”œâ”€â”€ control/
â”‚   â””â”€â”€ mavlink_controller.py        # P-controller + EMA + dead zone
â”œâ”€â”€ communication/
â”‚   â””â”€â”€ web_gcs.py                   # MJPEG streaming server + click-to-follow
â”œâ”€â”€ tools/
â”‚   â”œâ”€â”€ export_onnx.py               # Export YOLOv8 â†’ ONNX (run on Windows)
â”‚   â”œâ”€â”€ build_engine.py              # ONNX â†’ TensorRT engine (run on Orin)
â”‚   â”œâ”€â”€ test_camera.py               # Camera diagnostic tool
â”‚   â”œâ”€â”€ test_detector.py             # Detector benchmark tool
â”‚   â””â”€â”€ profile_detector.py          # Detailed TensorRT profiling
â”œâ”€â”€ launch/
â”‚   â”œâ”€â”€ start_tracker.sh             # Main launch script
â”‚   â””â”€â”€ verify_link.sh               # MAVLink connectivity test
â”œâ”€â”€ models/                          # Engine files (built on Orin)
â”œâ”€â”€ logs/                            # Runtime logs
â”œâ”€â”€ ARCHITECTURE.md                  # Detailed architecture documentation
â”œâ”€â”€ QUICKSTART.md                    # 5-step setup guide
â””â”€â”€ README.md                        # This file
```

---

## Getting Started

See [QUICKSTART.md](QUICKSTART.md) for the full setup walkthrough, and [MISSION_PLANNER_GUIDE.md](MISSION_PLANNER_GUIDE.md) for detailed instructions on connecting the drone to Mission Planner for simulation or real-world flights.

**TL;DR:**
```bash
# On Windows: export model
cd <repo-root>\orin_tracker
python tools\export_onnx.py

# Copy to Orin
scp -r <repo-root>\orin_tracker <orin-user>@<ORIN_IP>:~/Desktop/

# On Orin: fix permissions, set performance, build engine, run
cd ~/Desktop/orin_tracker
chmod +x launch/*.sh
sudo nvpmodel -m 0 && sudo jetson_clocks
python3 tools/build_engine.py --onnx models/yolov8s.onnx --engine models/yolov8s_640_fp16.engine
./launch/start_tracker.sh
```

WebGCS live stream: `http://<ORIN_IP>:5000`
