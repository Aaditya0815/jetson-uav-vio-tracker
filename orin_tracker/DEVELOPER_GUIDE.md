# Orin Tracker — Developer Onboarding Guide

Welcome to the Orin Tracker project! If you are taking over this codebase, this document is your map. It explains exactly what the system does, how the files are structured, and — most importantly — how to safely modify and tune the system's core behaviors.

---

## 1. Project Overview

**Orin Tracker** is a high-performance, edge-AI computer vision pipeline built for the **NVIDIA Jetson Orin Nano Super (25W)**. 

**What it does:**
1. Captures a live video feed from a USB webcam using hardware-accelerated decoding.
2. Runs the frames through a TensorRT-optimized **YOLOv8** neural network to detect objects (people, cars, etc.).
3. Tracks those objects across frames using a custom **DeepSORT-lite** algorithm (Kalman filters + color appearance tracking).
4. Streams the video to a web browser where a user can "click-to-lock" onto a specific target.
5. Calculates the target's position relative to the center of the screen and sends **MAVLink velocity commands** to an ArduPilot/PX4 flight controller to make the drone physically follow the target.

---

## 2. File Structure & Component Breakdown

The project uses a highly modular architecture. You can swap out the camera, the AI model, or the flight controller without rewriting the core loop.

```text
orin_tracker/
├── main.py                          # The core pipeline loop (Camera -> AI -> Tracker -> Drone)
├── config/
│   └── settings.yaml                # The brain. 90% of tuning happens here.
├── perception/
│   ├── camera/
│   │   ├── usb_camera.py            # GStreamer pipeline (Hardware MJPEG decode)
│   │   └── threaded_camera.py       # Runs the camera in a background thread for max FPS
│   ├── detector/
│   │   └── tensorrt_detector.py     # GPU-accelerated YOLOv8 inference (TensorRT 10.x API)
│   └── tracker/
│       └── sort_tracker.py          # The tracking math. Matches detections across frames.
├── control/
│   └── mavlink_controller.py        # Drone physics. Converts pixel errors to drone velocity.
├── communication/
│   ├── web_gcs.py                   # Flask server providing the live video stream UI
│   └── rtsp_streamer.py             # RTSP server (used by QGroundControl/Mission Planner)
├── tools/
│   ├── export_onnx.py               # (Run on Windows PC) Converts YOLOv8 to ONNX
│   ├── build_engine.py              # (Run on Orin) Compiles ONNX to TensorRT
│   ├── test_camera.py               # Debug tool: View raw camera feed
│   └── test_detector.py             # Debug tool: Benchmark AI FPS without the drone code
└── launch/
    └── start_tracker.sh             # The master boot script
```

---

## 3. The Tuning Guide: Frequent Modifications

**CRITICAL PERFORMANCE NOTE:** The pipeline requires the device to be in **MAXN (25W)** mode to hit target inference times (~17ms). The `start_tracker.sh` script applies `sudo nvpmodel -m 0`, waits 3 seconds for frequencies to ramp, and then runs `sudo jetson_clocks`. Do not bypass this or inference latency will double.

As you develop this project, you will frequently need to adjust its behavior for different environments, cameras, or drones. Here is exactly where to go and what to change.

### A. Tuning Drone Responsiveness (Aggressiveness)
If the drone reacts too slowly to the target moving, or if it twitches/oscillates violently, you need to tune the Proportional Controller (P-controller).
* **Where to look:** `config/settings.yaml` -> `follow:` section
* **What to change:**
  * `kP_fwd` and `kP_yaw`: These are the proportional gains. Increase them to make the drone react faster. Decrease them if the drone oscillates (shakes left and right).
  * `dead_zone_radius_px`: If the target is inside this pixel radius (center of screen), the drone stops moving. Increase it if the drone jitters while hovering.
  * `max_speed`: Hard limits for safety (in meters/second). 

### B. Upgrading or Changing the AI Model
If you want to track vehicles instead of people, or you want to use a heavier/lighter YOLO model (like YOLOv8m instead of YOLOv8s).
* **Where to look:** `config/settings.yaml` and `tools/`
* **What to change:**
  1. On your Windows PC, modify `tools/export_onnx.py` to download your desired model (e.g. `yolov8m.pt`), and run it.
  2. Copy the new `.onnx` file to the Orin.
  3. On the Orin, run `python3 tools/build_engine.py --onnx models/new_model.onnx --engine models/new_model.engine`.
  4. Finally, edit `config/settings.yaml` -> `detector: model_path` to point to the new engine.
  5. If you want to track cars, change `config/settings.yaml` -> `target_classes` to `[2]` (COCO dataset ID for car).

### C. Fixing Camera Crashes (GStreamer)
If you plug in a new camera and the pipeline immediately crashes with `Internal data stream error`.
* **Where to look:** `config/settings.yaml` -> `camera:` section
* **What to change:**
  * GStreamer strictly enforces camera capabilities. If `settings.yaml` asks for `fps: 60` but the physical webcam only supports 30 FPS, it will crash. 
  * Change `fps`, `width`, and `height` to exactly match what the physical camera supports.

### D. Tuning Tracking Robustness (Identity Swapping & Persistence)
If two people cross paths and the tracker accidentally swaps their IDs, or if ID stealing happens.
* **Where to look:** `perception/tracker/sort_tracker.py`
* **What to change:**
  * **VIP Lock Pre-matching:** We prioritize matching the currently selected VIP track before falling back to general matching. If the lock is unstable, check the distance thresholds in `_assign_vip_track()`.
  * **Color Appearance Gating:** To prevent ID stealing, we use color histograms (`cv2.compareHist`). If the tracker is swapping IDs during cross-overs, lower the appearance threshold in `_assign` (e.g. from `0.4` to `0.3`) to penalize slight clothing mismatches more aggressively.
  * **Close-to-Camera Tracking:** If targets move rapidly when close to the camera, the Kalman filter can lag. We dynamically scale the position noise (`kf.Q`) based on bounding box size. Adjust the scaling factor if close-up tracking feels sluggish.
  * **Ghost ID Re-entry:** If an ID is stolen by a new person entering where a previous person left, it's handled by aggressive edge deletion. If an object touches the screen edge (within 20px), its track is deleted rather than aged out.

### E. Adjusting "Follow Lock" Tenacity (Occlusion)
If the target walks behind a tree and the tracker deletes their ID before they emerge on the other side.
* **Where to look:** `config/settings.yaml` -> `tracker: max_age`
* **What to change:**
  * `max_age` is the number of frames a track will survive while invisible. At 30 FPS, `max_age: 120` means the tracker will remember the target for 4 full seconds of occlusion. Increase this if targets frequently hide behind obstacles for long periods.
  * *Note:* Tracks near the edge of the screen are handled differently now to prevent ghosting, so this mostly applies to center-screen occlusions (e.g. walking behind a tree).

---

## 4. Under the Hood: The Core Loop (`main.py`)

If you need to heavily modify the logic of the app, you will be working inside `main.py`'s `run()` function. It operates as a strict synchronized loop:

1. **Grab Frame:** Pulled from the background camera thread.
2. **Detect:** Pushed through the TensorRT GPU engine. (Yields bounding boxes).
3. **Track:** Pushed through SORT. (Yields persistent IDs, velocities, and color profiles).
4. **Select:** Compares the active tracks against the user's web click (if any) to designate the "VIP" followed track.
5. **Control:** Converts the VIP track's screen coordinates into real-world velocity vectors via MAVLink.
6. **Render:** Draws the bounding boxes and HUD onto the frame.
7. **Stream:** Pushes the rendered frame to the Flask Web GCS server so you can see it in your browser.
