# Comprehensive Project Handover & System Manual
## Jetson Nano Target Perception, Tracking & Autonomous MAVLink Follow System

> **Document Scope**: Single source of truth for the Jetson Tracker project. Designed to be accessible to engineers of all experience levelsâ€”from beginner operators to system architects.

---

## Table of Contents
1. [Executive Summary & Background](#1-executive-summary--background)
2. [System Architecture & Modularity](#2-system-architecture--modularity)
3. [The Development Journey & Historical Troubleshooting](#3-the-development-journey--historical-troubleshooting)
4. [Step-by-Step Operator Guide](#4-step-by-step-operator-guide)
5. [Hardware Adaptation Guide (Swapping Components)](#5-hardware-adaptation-guide-swapping-components)
6. [Unlocking 100% Performance & Future Hardware Upgrades](#6-unlocking-100-performance--future-hardware-upgrades)
7. [Repository File Map](#7-repository-file-map)

---

## 1. Executive Summary & Background

### Purpose
The **Jetson Tracker** is an edge-AI companion computer system built for autonomous multirotor drones (ArduPilot/PX4). It captures live video from an onboard camera, detects targets using a hardware-accelerated deep neural network (YOLOv8 via TensorRT), maintains persistent target IDs across frame occlusions using SORT tracking, and sends real-time MAVLink velocity commands (`SET_POSITION_TARGET_LOCAL_NED`) to control the drone's movement in 3D space.

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”      â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”      â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”      â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”      â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚ Live Camera  â”‚ â”€â”€â”€â–º â”‚ TensorRT Detector â”‚ â”€â”€â”€â–º â”‚ SORT Tracker â”‚ â”€â”€â”€â–º â”‚ Target Selector â”‚ â”€â”€â”€â–º â”‚ MAVLink Controller â”‚
â”‚ (USB / CSI)  â”‚      â”‚ (YOLOv8 @ FP16)   â”‚      â”‚ (Kalman+IoU) â”‚      â”‚ (UI Click / Lock)â”‚      â”‚ (ArduPilot GUIDED) â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜      â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜      â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜      â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜      â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

### Key Technical Achievements
- **20+ FPS Edge AI**: Optimized YOLOv8n to 416x416 resolution and compiled to FP16 TensorRT engine on NVIDIA Jetson Nano.
- **Occlusion-Resistant Tracking**: Integrated SORT tracker with center-distance fallback to preserve track IDs when targets stop or rotate.
- **Dynamic Thermal Management**: Implemented automatic thermal frame-skipping to prevent thermal shutdown on passively cooled hardware.
- **Zero-Latency Control Loop**: Proportional (P) velocity controller converting frame offsets directly into BODY_NED velocity and yaw-rate setpoints.

---

## 2. System Architecture & Modularity

### The Plug-and-Play Philosophy
As mandated by project requirements, **no hardware-specific code is directly coupled to the main execution loop**. All core hardware dependencies are abstracted behind abstract interfaces (Python `ABC` contracts). 

If a hardware component changes (e.g., swapping a USB camera for a CSI-2 sensor or changing the flight controller baud rate), the change is strictly contained within its specific component module inside `perception/` or `control/`. `main.py` remains completely untouched.

```
                               â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                               â”‚         main.py           â”‚
                               â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                                             â”‚
      â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
      â–¼                              â–¼                              â–¼                              â–¼
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”               â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚ICameraSourceâ”‚              â”‚  IDetector   â”‚               â”‚   ITracker   â”‚             â”‚DroneFollowControllerâ”‚
â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”˜               â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”˜             â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
       â”‚                            â”‚                              â”‚                               â”‚
â”Œâ”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”               â”Œâ”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚  USBCamera  â”‚              â”‚TensorRTDet.  â”‚               â”‚ SORTTracker  â”‚             â”‚   MAVLink UDP/UART â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜               â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜             â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

### Modular Interfaces Explained

1. **Camera Interface (`perception/camera/interface.py` & `usb_camera.py`)**:
   - `ICameraSource` defines `.open()`, `.read()`, `.release()`, and properties (`width`, `height`, `fps`).
   - `ThreadedCamera` wraps any `ICameraSource` implementation to run frame capture asynchronously in a background daemon thread, preventing GPU waiting latency.

2. **Detector Interface (`perception/detector/interface.py` & `tensorrt_detector.py`)**:
   - `IDetector` defines `.load()`, `.detect(frame)`, and `.release()`.
   - `TensorRTDetector` handles pre-processing (letterboxing, BGR2RGB, normalization), CUDA memory management, TRT engine execution, and NMS post-processing.

3. **Tracker Interface (`perception/tracker/interface.py` & `sort_tracker.py`)**:
   - `ITracker` defines `.update(detections, frame_id, timestamp)` and `.predict_only()`.
   - `SORTTracker` applies Kalman filtering for motion estimation and Hungarian matching for data association.

4. **MAVLink Controller (`control/mavlink_controller.py`)**:
   - `DroneFollowController` maps pixel displacement $(e_x, e_y)$ from frame center $(w/2, h/2)$ to forward velocity $v_x$ and yaw rate $\dot{\psi}$.

---

## 3. The Development Journey & Historical Troubleshooting

During the implementation and testing phases, several technical challenges arose. This section logs each problem, its root cause diagnosis, and the final verified solution.

### Challenge 1: Mono Mission Planner Crash on Linux (Ubuntu)
- **Symptom**: Clicking *Simulation â†’ Multirotor* inside Mission Planner on Ubuntu caused the screen to go black or hang indefinitely.
- **Root Cause**: Mission Planner running under Mono on Linux attempts to download and run a Windows `.exe` SITL binary, which is incompatible with Linux.
- **Solution**: Decoupled SITL execution. Either run native ArduPilot SITL via `sim_vehicle.py` on Linux OR run Mission Planner natively on Windows.

### Challenge 2: Socket Collision Errors (`0.0.0.0:14550` / `14551`)
- **Symptom**: Attempting to start MAVLink forwarding in Mission Planner resulted in `Error: Only one usage of each socket address is normally permitted`.
- **Root Cause**: Ports 14550 and 14551 were already bound by background processes or SITL's internal GCS server.
- **Solution**: Shifted the MAVLink UDP Inbound listener port in Mission Planner `Ctrl+F` â†’ `MAVLink` to port **`14552`**, which was completely free.

### Challenge 3: Windows Firewall Dropping MAVLink UDP Packets
- **Symptom**: `main.py` ran on Jetson and logged `following #2`, but the drone in SITL did not move.
- **Root Cause**: Windows Firewall blocked incoming UDP traffic from the Jetson IP (`<JETSON_IP>`) to Windows IP (`<GCS_IP>`).
- **Solution**: Added an explicit inbound firewall rule via PowerShell:
  ```powershell
  netsh advfirewall firewall add rule name="MAVLink UDP 14552" dir=in action=allow protocol=UDP localport=14552
  ```

### Challenge 4: Target Lost / Drone Ignores Commands When On Ground
- **Symptom**: MAVLink velocity setpoints were transmitted, but the drone in Mission Planner stayed completely still.
- **Root Cause**: ArduPilot Copter firmware ignores `SET_POSITION_TARGET_LOCAL_NED` velocity commands when the drone is DISARMED or sitting on the ground in STABILIZE/ALT_HOLD mode.
- **Solution**: Established the mandatory flight checklist: Mode must be set to **GUIDED**, copter must be **ARMED**, and a **TAKEOFF** command (e.g. to 5 meters) must be issued before velocity setpoints take effect.

### Challenge 5: Jetson Nano Thermal Overheating
- **Symptom**: Passive heatsink on Jetson Nano reached >75Â°C during continuous GPU inference, causing CPU frequency throttling.
- **Root Cause**: Continuous 416x416 FP16 YOLOv8 inference generated sustained thermal dissipation without active fan cooling.
- **Solution**: Built an automated thermal frame-skipping controller in `main.py` reading `/sys/devices/virtual/thermal/thermal_zone0/temp`. When SoC temperature exceeds 75Â°C, inference dynamically skips every 2nd or 3rd frame while Kalman predictions maintain track persistence.

---

## 4. Step-by-Step Operator Guide

### Master Launch Checklist (Windows PC + Jetson Nano)

#### Step 1: Open Mission Planner SITL (Windows)
1. Launch **Mission Planner** on your Windows PC.
2. Go to **Simulation** â†’ click **Multirotor**. Wait for the virtual drone to spawn on the map.
3. Press **Ctrl + F** â†’ click **MAVLink**.
4. Configure the top row:
   - **Type**: `UDP`
   - **Direction**: `Inbound`
   - **Port**: `14552`
   - **Host/Baud**: `0.0.0.0`
   - **Write**: `[x]` (checked)
   - **Go**: Click `Start` (button text will change to `Started`).
5. Close the small `SerialOutput` window (the listener remains active in the background).

#### Step 2: Arm & Take Off
1. On the left side of Mission Planner, select the **Actions** tab.
2. Set Mode: Select **Guided** â†’ click **Set Mode**.
3. Click the green **Arm/Disarm** button â†’ verify HUD displays **`ARMED`**.
4. In the altitude box, enter **`5`** â†’ click **Takeoff**.
5. Confirm the drone climbs and hovers at 5 meters.

#### Step 3: Run Tracker on Jetson
1. Open a terminal / SSH into Jetson Nano:
   ```bash
   ssh <jetson-user>@<JETSON_IP>
   ```
2. Launch the pipeline:
   ```bash
   cd ~/Desktop/jetson_tracker && python3 main.py
   ```
3. A preview window will appear showing live camera feed.
4. **Click on a bounding box** surrounding a person or vehicle. The box will highlight in **Cyan** and the HUD will display `FOLLOWING #<ID>`.
5. Move across the camera frameâ€”the drone in Mission Planner will yaw and pitch automatically to keep you centered!

### Command-Line Arguments & Modes

```bash
# Standard interactive mode (with GUI window)
python3 main.py

# Headless mode (for remote SSH execution without X11 window)
python3 main.py --headless

# Perception-only mode (tracking enabled, MAVLink output disabled)
python3 main.py --no-follow
```

---

## 5. Hardware Adaptation Guide (Swapping Components)

This guide details how to modify the codebase when changing hardware components in the future.

### Scenario A: Replacing USB Camera with a CSI-2 Sensor (e.g. Raspberry Pi Cam v2 / IMX219)

1. Create a new file `perception/camera/csi_camera.py`:
   ```python
   import cv2
   from perception.camera.interface import ICameraSource, Frame

   class CSICamera(ICameraSource):
       def __init__(self, sensor_id=0, width=1280, height=720, fps=30):
           self._width = width
           self._height = height
           self._fps = fps
           # GStreamer pipeline for Jetson nvarguscamerasrc
           self.pipeline = (
               f"nvarguscamerasrc sensor-id={sensor_id} ! "
               f"video/x-raw(memory:NVMM), width={width}, height={height}, framerate={fps}/1 ! "
               f"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink"
           )
           self.cap = None

       def open((self) -> bool:
           self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
           return self.cap.isOpened()

       def read(self) -> Frame:
           ret, img = self.cap.read()
           if not ret: return None
           return Frame(image=img, frame_id=0, timestamp_sec=0.0, width=self._width, height=self._height)

       def release(self):
           if self.cap: self.cap.release()
   ```

2. Update `config/settings.yaml`:
   ```yaml
   camera:
     driver: "csi"
   ```

3. In `main.py`, instantiate `CSICamera` when `driver == "csi"`. No other code changes required!

---

### Scenario B: Changing Flight Controller Connection (UDP SITL â†’ Real Serial UART)

When mounting the Jetson Nano on a physical drone connected to a Pixhawk/Cube/Navio flight controller via TELEM2:

1. Connect TELEM2 TX/RX to Jetson Nano UART pins (`/dev/ttyTHS1` or `/dev/ttyUSB0`).
2. Set flight controller `SERIAL2_PROTOCOL = 2` (MAVLink 2) and `SERIAL2_BAUD = 57` (57600 baud).
3. Edit **`config/settings.yaml`**:
   ```yaml
   follow:
     connection_string: "/dev/ttyTHS1"
     baud_rate: 57600
   ```
4. Done! `DroneFollowController` automatically switches from UDP socket to PySerial UART communication.

---

### Scenario C: Upgrading AI Model (e.g. Fine-tuned YOLOv8 / YOLOv9 / YOLOv10)

1. Train or download new model weights (`.pt` or `.onnx`).
2. Run ONNX export on Windows:
   ```powershell
   python tools/export_onnx.py --weights custom_model.pt --imgsz 416
   ```
3. Copy `.onnx` to Jetson and build engine:
   ```bash
   python3 tools/build_engine.py --onnx models/custom_model_416.onnx --engine models/custom_model_416_fp16.engine
   ```
4. Update `config/settings.yaml`:
   ```yaml
   detector:
     model_path: "models/custom_model_416_fp16.engine"
   ```

---

## 6. Unlocking 100% Performance & Future Hardware Upgrades

Currently, the software is configured conservatively to accommodate the hardware limitations of a stock, passively cooled Jetson Nano (Maxwell GPU, 128 CUDA cores). Here is how to unlock maximum potential when upgrading.

### 1. Disabling Thermal Frame-Skipping (With Active Cooling)
- **Prerequisite**: Attach a standard 5V 4-pin PWM cooling fan to the Jetson Nano heatsink headers.
- **Action**: In `main.py`, thermal skipping is automatically bypassed when temperatures stay below 75Â°C. To force 100% full-rate GPU processing on every single frame, set:
  ```python
  THERMAL_WARM_C = 99     # Disable skip threshold
  ```

### 2. Tuning PID Control Gains for Aggressive Pursuits
In `control/mavlink_controller.py`, the proportional gains control how fast the drone yaws and moves toward the target:

```python
# Default conservative gains
kP_yaw = 0.5   # rad/s per normalized pixel error
kP_fwd = 2.0   # m/s per normalized pixel error
```

- For faster, sports-drone responsiveness, increase gains in `control/mavlink_controller.py`:
  ```python
  kP_yaw = 1.0   # Double yaw speed
  kP_fwd = 4.0   # Double forward acceleration
  ```

### 3. Upgrading Processor Hardware (Jetson Orin Nano / Orin NX / AGX Orin)
When upgrading to an NVIDIA Jetson Orin Nano (1024 Ampere CUDA cores, 8x performance of Jetson Nano):

1. **Run 1080p Resolution @ 60 FPS**:
   Edit `config/settings.yaml`:
   ```yaml
   camera:
     width: 1920
     height: 1080
     fps: 60
   detector:
     input_size: 640  # Run full 640x640 resolution without speed penalty
   ```
2. **Compile INT8 Calibrated Engine**:
   Use TensorRT INT8 quantization for 2x inference speedup with negligible precision loss.

---

## 7. Repository File Map

```
jetson_tracker/
â”œâ”€â”€ config/
â”‚   â””â”€â”€ settings.yaml             # Single configuration file for all hardware & parameters
â”œâ”€â”€ control/
â”‚   â””â”€â”€ mavlink_controller.py     # MAVLink controller sending SET_POSITION_TARGET_LOCAL_NED
â”œâ”€â”€ launch/
â”‚   â”œâ”€â”€ start_sitl.sh             # Linux helper script for SITL sim_vehicle.py
â”‚   â”œâ”€â”€ start_tracker.sh          # Jetson helper launch script
â”‚   â””â”€â”€ verify_link.sh            # MAVLink heartbeat diagnostic script
â”œâ”€â”€ logs/
â”‚   â””â”€â”€ .gitkeep                  # Runtime CSV logs directory
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ yolov8n.onnx              # Pre-compiled ONNX models
â”‚   â””â”€â”€ yolov8n_416_fp16.engine   # Compiled TensorRT FP16 engine (Jetson Nano)
â”œâ”€â”€ perception/
â”‚   â”œâ”€â”€ camera/                   # Camera driver abstraction layer
â”‚   â”‚   â”œâ”€â”€ interface.py          # ICameraSource & Frame dataclass
â”‚   â”‚   â”œâ”€â”€ threaded_camera.py    # Asynchronous daemon thread frame buffer
â”‚   â”‚   â””â”€â”€ usb_camera.py         # OpenCV / GStreamer V4L2 USB camera driver
â”‚   â”œâ”€â”€ detector/                 # AI detection abstraction layer
â”‚   â”‚   â”œâ”€â”€ interface.py          # IDetector & Detection dataclass
â”‚   â”‚   â””â”€â”€ tensorrt_detector.py  # TensorRT YOLOv8 CUDA engine wrapper
â”‚   â””â”€â”€ tracker/                  # Multi-object tracking layer
â”‚       â”œâ”€â”€ interface.py          # ITracker & Track dataclass
â”‚       â””â”€â”€ sort_tracker.py       # SORT tracker (Kalman filter + Hungarian algorithm)
â”œâ”€â”€ tools/
â”‚   â”œâ”€â”€ build_engine.py           # Compiles ONNX models to TensorRT .engine files on Jetson
â”‚   â”œâ”€â”€ export_onnx.py            # Exports PyTorch YOLOv8 models to ONNX on Windows
â”‚   â”œâ”€â”€ profile_detector.py       # Benchmark script for detector FPS & latency
â”‚   â”œâ”€â”€ test_camera.py            # Standalone camera hardware diagnostic tool
â”‚   â””â”€â”€ test_detector.py          # Standalone AI detector diagnostic tool
â”œâ”€â”€ main.py                       # Main pipeline entry point & interactive UI
â”œâ”€â”€ HANDOVER_DOCUMENTATION.md     # Master handover documentation & system manual (THIS FILE)
â”œâ”€â”€ ARCHITECTURE.md               # High-level architecture overview
â”œâ”€â”€ QUICKSTART.md                 # Daily launch reference card
â””â”€â”€ README.md                     # General repository introduction
```
