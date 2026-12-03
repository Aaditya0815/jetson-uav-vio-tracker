# jetson_tracker â€” Developer Handover & Setup Guide

> ðŸ“– **Master Handover Document**: For the complete project manual, architectural contracts, historical problem-fixing log, hardware swap guide, and performance tuning, read **[HANDOVER_DOCUMENTATION.md](../docs/handover_reference.md)**.

---

## Table of Contents

1. [What This System Does](#1-what-this-system-does)
2. [Hardware Reference](#2-hardware-reference)
3. [Software Architecture](#3-software-architecture)
4. [First-Time Setup â€” Windows PC](#4-first-time-setup--windows-pc)
5. [First-Time Setup â€” Jetson Nano](#5-first-time-setup--jetson-nano)
6. [Building the TensorRT Engine](#6-building-the-tensorrt-engine)
7. [Running the Pipeline](#7-running-the-pipeline)
8. [Day-by-Day Build Log and Problems We Faced](#8-day-by-day-build-log-and-problems-we-faced)
9. [Configuration Reference](#9-configuration-reference)
10. [How to Add / Swap Hardware](#10-how-to-add--swap-hardware)
11. [Upgrading to Jetson Orin Nano](#11-upgrading-to-jetson-orin-nano)
12. [Known Issues and Gotchas](#12-known-issues-and-gotchas)
13. [Remaining Work (Future Sprints)](#13-remaining-work-future-sprints)

---

## 1. What This System Does

```
USB Camera â†’ YOLOv8n TensorRT â†’ SORT Tracker â†’ Display â†’ User clicks target â†’ MAVLink â†’ FC â†’ Drone follows
```

1. **Camera** captures 720p frames from a USB webcam at 30 FPS using GStreamer hardware decode.
2. **Detector** runs each frame through YOLOv8n on the GPU via TensorRT and returns bounding boxes for 18 relevant object classes (people, vehicles, animals).
3. **Tracker** (SORT algorithm) connects detections across frames, giving each object a persistent ID that doesn't change as it moves.
4. **Display** (when a monitor is connected) shows annotated video. The user clicks on a bounding box in the local window **OR** in the **QGroundControl RTSP stream** (via MAVLink clicks) to "lock on" to that target.
5. **Follow module** takes the locked target's screen position and sends velocity setpoints to the flight controller over MAVLink so the drone physically follows the object.

---

## 2. Hardware Reference

| Component | Specification | Notes |
|---|---|---|
| Compute | Jetson Nano 4GB Developer Kit (B01) | Maxwell GPU, 128 CUDA cores |
| Carrier board | Seeed Studio J101 | **See USB port note below** |
| OS | Ubuntu 18.04 LTS | JetPack 4.6.x, L4T 32.6.x |
| Python | 3.6 | Jetson's system Python â€” do not upgrade |
| TensorRT | 8.0.1 | Pre-installed with JetPack |
| CUDA | 10.2 | Pre-installed with JetPack |
| Camera | Logitech C920 or similar 720p USB webcam | USB 3.0 SuperSpeed |
| Flight controller | ArduPilot-based (CUAV X7+ or similar) | Must support GUIDED mode |
| FC link | `/dev/ttyTHS1` (Jetson UART) | Physical wiring exists; baud 57600 |

### âš ï¸ Critical: USB Port Selection on J101

The Seeed Studio J101 carrier board has:
- **USB Type-C ports** â€” Electrically wired to USB 2.0 on the PCB, despite looking like USB 3.0.
- **One blue USB Type-A port** â€” The only real USB 3.0 port.

**Always connect the camera to the BLUE USB Type-A port.** Plugging into a Type-C port silently drops the camera to USB 2.0, causing increased latency and dropped frames that break the tracker.

### Hardware Diagnostic Commands

```bash
ls /dev/video*                          # Confirm camera is visible
v4l2-ctl --list-devices                 # Confirm kernel sees camera
cat /sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq  # GPU clock (921600000 = max)
sudo nvpmodel -q                        # Power mode (should show MAXN, 0)
cat /etc/nv_tegra_release               # JetPack version
```

---

## 3. Software Architecture

### The Core Design Rule â€” Interfaces

Every hardware component has an **interface** (abstract base class) that defines a contract. The rest of the system depends only on the interface, never on the concrete implementation. Swapping hardware requires creating one new file. Nothing else changes.

| Interface | File | What it abstracts |
|---|---|---|
| `ICameraSource` | `perception/camera/interface.py` | Camera hardware, GStreamer pipelines |
| `IDetector` | `perception/detector/interface.py` | TensorRT, model format, NMS |
| `ITracker` | `perception/tracker/interface.py` | Kalman filter, assignment algorithm |
| `IFollowOutput` | `perception/follow/interface.py` | MAVLink, FC protocol, serial wiring |

### Data Flow

```
ICameraSource.read()
    â†’ Frame(image, frame_id, timestamp, width, height)
        â†’ IDetector.detect(frame)
            â†’ List[Detection(bbox, confidence, class_id, class_name)]
                â†’ ITracker.update(detections, frame_id, timestamp)
                    â†’ List[Track(track_id, bbox, center, velocity, state)]
                        â†’ [user clicks locally OR in QGC via MAVLink] â†’ followed_track_id set
                            â†’ IFollowOutput.send(track, frame_w, frame_h)
```

### Folder Structure

```
jetson_tracker/
â”œâ”€â”€ perception/
â”‚   â”œâ”€â”€ camera/
â”‚   â”‚   â”œâ”€â”€ interface.py          # ICameraSource (ABC)
â”‚   â”‚   â””â”€â”€ usb_camera.py         # USBCamera implementation
â”‚   â”œâ”€â”€ detector/
â”‚   â”‚   â”œâ”€â”€ interface.py          # IDetector (ABC), Detection dataclass
â”‚   â”‚   â””â”€â”€ tensorrt_detector.py  # TensorRTDetector implementation
â”‚   â””â”€â”€ tracker/
â”‚       â”œâ”€â”€ interface.py          # ITracker (ABC), Track dataclass, TrackState
â”‚       â””â”€â”€ sort_tracker.py       # SORTTracker implementation
â”œâ”€â”€ config/
â”‚   â””â”€â”€ settings.yaml             # ALL tunable parameters
â”œâ”€â”€ models/                       # NOT in git â€” see section 6
â”œâ”€â”€ logs/                         # NOT in git
â”œâ”€â”€ tools/
â”‚   â”œâ”€â”€ export_onnx.py            # Windows: export YOLOv8n â†’ ONNX (640)
â”‚   â”œâ”€â”€ export_onnx_416.py        # Windows: export YOLOv8n â†’ ONNX (416, faster)
â”‚   â”œâ”€â”€ build_engine.py           # Jetson: compile ONNX â†’ TensorRT engine
â”‚   â”œâ”€â”€ test_camera.py            # Day 1 verification
â”‚   â”œâ”€â”€ test_detector.py          # Day 2 verification
â”‚   â””â”€â”€ profile_detector.py       # Performance bottleneck finder
â”œâ”€â”€ main.py                       # Pipeline entry point
â”œâ”€â”€ ARCHITECTURE.md               # High-level design document
â””â”€â”€ README.md                     # This file
```

---

## 4. First-Time Setup â€” Windows PC

The Windows PC is used only for model export.

### Install Python and ultralytics

1. Download Python 3.11: `https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe`
2. **CRITICAL:** Check **"Add python.exe to PATH"** during installation.
3. Open PowerShell:
   ```powershell
   pip install ultralytics
   python --version    # Verify: Python 3.11.x
   ```

### Export the ONNX Model

```powershell
cd c:\path\to\jetson_tracker
python tools/export_onnx_416.py
# Output: models/yolov8n_416.onnx (~12 MB)
```

### Copy to Jetson

```powershell
scp -r c:\path\to\jetson_tracker <jetson-user>@<JETSON_IP>:~/Desktop/
```

---

## 5. First-Time Setup â€” Jetson Nano

SSH in: `ssh <jetson-user>@<JETSON_IP>`

### Verify Required Packages

```bash
python3 -c "import cv2; print('cv2:', cv2.__version__)"
python3 -c "import tensorrt as trt; print('trt:', trt.__version__)"
python3 -c "import pycuda.driver; print('pycuda: ok')"
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import yaml; print('yaml: ok')"
```

If `yaml` fails: `sudo apt-get install python3-yaml`
If `scipy` fails: `pip3 install scipy --user`

TensorRT and PyCUDA must come from JetPack â€” cannot pip-install them.

### Set Performance Mode (run after every reboot)

```bash
sudo nvpmodel -m 0    # Full 10W MAXN mode
sudo jetson_clocks     # Lock all clocks to maximum
cat /sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq   # Verify: 921600000
```

> **Why both commands?** `nvpmodel -m 0` sets the allowed power budget. `jetson_clocks` forces the OS to actually use the maximum frequency instead of throttling based on temperature. You need both. Without `jetson_clocks`, inference ran at 8.5 FPS instead of 25+ FPS.

---

## 6. Building the TensorRT Engine

The engine is a compiled, GPU-optimised network. It must be built on each Jetson individually â€” engines are not portable between GPU architectures.

```bash
cd ~/Desktop/jetson_tracker

# Build 416Ã—416 FP16 engine (recommended for Jetson Nano)
python3 tools/build_engine.py \
  --onnx models/yolov8n_416.onnx \
  --engine models/yolov8n_416_fp16.engine
```

- Build time: **5â€“15 minutes** (TensorRT benchmarks convolution strategies)
- Do **not interrupt** â€” partial engine files are unusable
- Subsequent runs load instantly â€” no rebuild needed

Verify:
```bash
ls -lh models/
# yolov8n_416_fp16.engine  ~13MB
```

---

## 7. Running the Pipeline

```bash
# Every reboot first:
sudo nvpmodel -m 0 && sudo jetson_clocks

cd ~/Desktop/jetson_tracker

# Step 1: Verify camera
python3 tools/test_camera.py
# Expected: GStreamer: YES | FPS: 30.0 | 1280x720

# Step 2: Verify detector
python3 tools/test_detector.py
# Expected: FPS 20+, detections appear for objects in frame

# Step 3: Run full pipeline (no FC commands yet)
python3 main.py --no-follow
# SSH headless: prints log lines every 60 frames
# With display: click a bounding box to lock target, q to quit
```

---

## 8. Day-by-Day Build Log and Problems We Faced

### Problem 1: GStreamer MJPEG Decoder Chroma Corruption (Day 1)

**Symptom:** Frames had wrong colours â€” desaturated, greenish, or partially grayscale.

**Root cause:** JetPack 4.6.x bug in the `nvv4l2decoder mjpeg=1` NVDEC hardware block. When chaining `nvv4l2decoder â†’ nvvidconv â†’ BGRx`, the driver mis-aligns the U/V chroma planes in the NVMM DMA buffer. The resulting frame has correct luminance (brightness) but completely wrong chroma (colour information).

**Fix:** Route through I420 (standard YUV format) first, then let the ARM CPU do the final colour conversion:

```gstreamer
v4l2src â†’ image/jpeg â†’ nvv4l2decoder â†’ nvvidconv â†’ I420 â†’ videoconvert â†’ BGR â†’ appsink
```

The CPU `videoconvert` step costs ~1ms per frame. **Do not remove it** â€” without it, every frame is wrong colour and neural network detections become unreliable.

**File:** `perception/camera/usb_camera.py`, `_build_gstreamer_pipeline()`

---

### Problem 2: Camera USB Port Giving Dropped Frames (Day 1)

**Symptom:** Inconsistent frame timing, occasional frame drops, lower than expected FPS from camera.

**Root cause:** Camera was plugged into a USB Type-C port on the J101 carrier. The J101's Type-C ports are wired to USB 2.0 electrical traces on the PCB â€” the connector shape is modern but the electrical capability is USB 2.0 (480 Mbps theoretical, ~280 Mbps actual vs 5 Gbps for USB 3.0).

**Fix:** Move cable to the **blue USB Type-A port**. Camera FPS immediately stabilised at 30.0.

---

### Problem 3: Detector FPS Only 8.5 (Day 2)

**Symptom:** After building TensorRT engine with FP16 and setting MAXN power mode, `test_detector.py` showed only 8.5 FPS instead of 25+.

**Diagnosis:** Added `tools/profile_detector.py` which times each stage individually:

```
Preprocess (CPU)    18.7ms   â† slow numpy chain
Hâ†’D copy             0.9ms   â† fine
GPU inference       55.9ms   â† FP16 working but 640Ã—640 is too big for Maxwell
Dâ†’H copy             0.5ms   â† fine
Postprocess (CPU)   37.1ms   â† very slow numpy on 8400 anchors
TOTAL              113.1ms   â†’ 8.8 FPS
```

**Fixes:**

**Fix A â€” Preprocessing (18.7ms â†’ ~6ms):**
Replaced five separate Python/numpy operations with `cv2.dnn.blobFromImage()` â€” a single C++ call that does resize + BGRâ†’RGB + normalise + CHW layout in one pass. Code is simpler and ~3Ã— faster.

**Fix B â€” GPU inference (55.9ms â†’ ~25ms):**
Reduced input resolution from 640Ã—640 to 416Ã—416. YOLOv8n supports arbitrary square input sizes. At 416Ã—416, the network processes fewer pixels (58% reduction in compute) and produces 3549 anchor predictions instead of 8400. Accuracy drops slightly (harder to detect very small objects) but is acceptable for drone tracking. One config line change: `input_size: 416` in settings.yaml.

**Fix C â€” Postprocessing (37.1ms â†’ ~3ms):**
Two changes:
- Pre-compute a boolean class mask array in `load()` instead of calling `np.isin()` every frame.
- Filter by confidence threshold *before* computing `argmax()` across class scores. At threshold=0.25, typically 99%+ of anchors are below threshold. By filtering first, we skip argmax on 99% of the 8400 rows â€” from O(8400Ã—80) to O(fewÃ—80).

**Files:** `perception/detector/tensorrt_detector.py`, `config/settings.yaml`

---

### Problem 4: Tracking IDs Swap During Occlusions (Day 3)

**Symptom:** When two people cross paths, the Hungarian tracker gets confused and swaps their IDs.

**Root cause:** Standard SORT relies strictly on bounding box Intersection-over-Union (IoU) overlap. During a crossover, both bounding boxes overlap the same detection nearly perfectly, so IoU alone cannot distinguish them.

**Fix:** We modified `_iou_matrix` in `sort_tracker.py` to add a **Euclidean distance penalty**. By calculating the distance between the Kalman-predicted center and the actual detection center, the algorithm mathematically separates targets based on their distinct velocity vectors and prevents ID swapping.

---

### Problem 5: "Flying Grey Box" Tracker Drift (Day 3)

**Symptom:** When a tracked person leaves the camera frame, their prediction grey box flies rapidly off-screen forever. Re-acquisition fails when they re-enter.

**Root cause:** The Kalman filter assumes constant velocity. If a track goes LOST while moving at 20px/frame, the filter predicts it will continue moving 20px/frame indefinitely. 

**Fix:** Implemented **Velocity Damping** in `_KalmanTrack.predict()`. If a track is LOST, we decay its velocity components by 20% per missed frame (`vx *= 0.80`). The prediction box now smoothly decelerates to a halt at the edge of the frame, waiting for the target to re-enter.

---

### Problem 6: Mouse Clicks Miss Target Bounding Boxes (Day 3)

**Symptom:** Clicking on a target in the UI only works if clicking near the top-left of the bounding box.

**Root cause:** OpenCV's `cv2.setMouseCallback()` registers clicks in the coordinate space of the displayed window (`640x360`), but the AI's bounding boxes are in the original camera coordinate space (`1280x720`). Clicks were not being up-scaled to match.

**Fix:** Updated `TargetSelector` in `main.py` to calculate scaling factors (`frame_width / 640.0`) and scale the `(x, y)` click coordinates back to the original size before checking bounding box intersections.

---

### Problem 7: `setserial low_latency` fails on `/dev/ttyTHS1` (Day 4)

**Symptom:** `sudo setserial /dev/ttyTHS1 low_latency` returns `Cannot set serial info: Invalid argument`.

**Root cause:** `/dev/ttyTHS1` is NVIDIA's Tegra HS DMA UART driver, not a standard 16550A UART. It does not implement the legacy `TIOCSSERIAL` ioctl that `setserial` requires.

**Fix:** Configure UART timing via POSIX `termios` directly in pymavlink setup, or use UDP localhost routing (which we implemented in `mavlink_controller.py`).

---

## 9. Configuration Reference

Edit `config/settings.yaml` â€” no Python changes needed for routine tuning.

```yaml
camera:
  device: "/dev/video0"     # Check with: ls /dev/video*
  width: 1280
  height: 720
  fps: 30
  driver: "usb"             # "usb" = USBCamera. Add new drivers here when swapping.

detector:
  model_path: "models/yolov8n_416_fp16.engine"
  # Change to models/yolov8n_fp16.engine + input_size: 640 for Orin Nano
  input_size: 416
  conf_threshold: 0.25      # Lower = more detections, more false positives
  iou_threshold: 0.45       # NMS: higher = keep more overlapping boxes
  target_classes: [0,1,2,3,4,5,6,7,8,15,16,17,18,19,20,21,22,23]
  # 0=person, 1=bicycle, 2=car, 3=motorcycle, 4=airplane, 5=bus,
  # 6=train, 7=truck, 8=boat, 15=cat, 16=dog, 17=horse, 18=sheep,
  # 19=cow, 20=elephant, 21=bear, 22=zebra, 23=giraffe

tracker:
  max_age: 60               # Frames before LOST track is deleted (~3s at 20fps)
  min_hits: 2               # Consecutive detections to confirm new track
  iou_threshold: 0.2        # Min IoU to match detection to existing track

follow:
  connection_string: "udpout:<GCS_IP>:14552"  # SITL on Windows Mission Planner
  # connection_string: "/dev/ttyTHS1"             # Real FC over UART (future)
  baud_rate: 57600
  setpoint_hz: 10           # ArduPilot needs >2 Hz; 10 Hz is safe
```

---

## 10. How to Add / Swap Hardware

### Swap Camera

1. Create `perception/camera/realsense_camera.py`
2. Implement `ICameraSource` â€” 4 methods: `open()`, `read()`, `release()`, `is_open()`
3. `read()` must return `Frame(image, frame_id, timestamp_sec, width, height)`
4. Update `settings.yaml`: `camera.driver: "realsense"`
5. In `main.py`: add `elif driver == "realsense": camera = RealSenseCamera(...)`
6. Nothing else changes.

### Swap Detection Model (fine-tuning or new architecture)

1. Train, export to ONNX: `opset=12, dynamic=False`
2. Build TensorRT engine on Jetson: `python3 tools/build_engine.py --onnx models/custom.onnx --engine models/custom_fp16.engine`
3. Update `settings.yaml`: `detector.model_path: "models/custom_fp16.engine"`
4. If output format differs from YOLOv8 [cx, cy, w, h, class_scores...], update `_postprocess()` in `tensorrt_detector.py`
5. Nothing else changes.

### Swap Tracker

1. Create `perception/tracker/bytetrack.py` (or similar)
2. Implement `ITracker` â€” 2 methods: `update(detections, frame_id, timestamp)`, `reset()`
3. `update()` must return `List[Track]` with the same fields
4. Update `main.py`: swap `SORTTracker(...)` for `ByteTracker(...)`
5. Nothing else changes.

---

## 11. Upgrading to Jetson Orin Nano

The Orin Nano has an Ampere GPU (1024 CUDA cores vs 128 Maxwell). Almost everything is faster with no changes.

| Item | Change |
|---|---|
| `input_size` in settings.yaml | **Change 416 â†’ 640** â€” Ampere handles it easily; better accuracy |
| TensorRT engine | **Must rebuild on Orin** â€” engines are GPU-architecture-specific |
| GStreamer chroma workaround in `usb_camera.py` | Bug is fixed in JetPack 5.x â€” can remove `videoconvert` step |
| Python version | JetPack 5.x uses Python 3.8 â€” ultralytics can run on the Jetson itself |
| INT8 quantization | Ampere supports INT8 â€” try `--int8` flag in `build_engine.py` for even faster inference |
| Everything else | Works as-is |

---

## 12. Known Issues and Gotchas

### `setserial low_latency` Fails on ttyTHS1
Expected â€” see Problem 4 in section 8. Not a bug in our code.

### GStreamer Warning "Cannot query video position"
```
GStreamer warning: Cannot query video position: status=1, value=72, duration=-1
```
Harmless â€” appears every camera open. GStreamer noting it can't seek a live stream.

### Engines Are Not Portable
A TensorRT engine built on Jetson Nano B01 will crash on Orin Nano. Always rebuild on target device.

### `models/` Is Not in Git
ONNX and engine files are excluded. When setting up fresh: export ONNX from Windows (section 4), build engine on Jetson (section 6).

### Performance Drops After Long Run
If FPS degrades after 30+ minutes, thermal throttling may be occurring. Add a fan or heatsink to the Jetson. `jetson_clocks` prevents software throttling but cannot prevent hardware thermal protection.

---

## 13. Remaining Work (Future Sprints)

### Autostart on Boot

Add a systemd service for deployment:
```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
python3 ~/Desktop/jetson_tracker/main.py
```

### Fine-Tuned Detection Model

Stock YOLOv8n (COCO) was not trained on drone-altitude imagery. For operational accuracy:
1. Collect drone-view dataset of target classes
2. Fine-tune with `ultralytics` â€” see Ultralytics docs
3. Export ONNX â†’ build TRT engine â†’ update `settings.yaml: model_path`

### CSV Tracking Log

Add a background thread that writes per-frame tracking data to `logs/`. Do not write inline in the main loop â€” file I/O will drop FPS.

### VIO / GPS-Denied Navigation

Explicitly paused per team lead. Do not start until follow target pipeline is field-validated. Prior architecture notes in `Documents/` folder.
