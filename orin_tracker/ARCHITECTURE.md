# Architecture — Orin Tracker

This document covers the technical architecture of the Orin Tracker, focusing on what changed from the Jetson Nano version and why.

---

## Hardware Platform

**Jetson Orin Nano Super Developer Kit**

| Spec | Value |
|------|-------|
| GPU | Ampere, 1024 CUDA cores, 32 Tensor Cores |
| AI Performance | 67 TOPS (INT8) |
| CPU | 6-core Arm Cortex-A78AE @ 1.5 GHz |
| RAM | 8 GB LPDDR5 (102 GB/s bandwidth) |
| Cooling | Active fan (included with dev kit) |
| JetPack | 6.x (Ubuntu 22.04, TensorRT 10.3) |
| Python | 3.10 |
| Power Modes | 7W / 15W / 25W (MAXN "Super") |

### vs. Jetson Nano (for reference)

| Spec | Nano | Orin Super | Multiplier |
|------|------|------------|------------|
| GPU Cores | 128 Maxwell | 1024 Ampere | 8× |
| Tensor Cores | 0 | 32 | — |
| AI TOPS | ~0.47 | 67 | ~140× |
| RAM | 4 GB @ 25.6 GB/s | 8 GB @ 102 GB/s | 2× / 4× |
| CPU | 4× A57 @ 1.43 GHz | 6× A78AE @ 1.5 GHz | ~2.5× |

---

## Detection Pipeline

### Model: YOLOv8s at 640×640 (FP16)

The Orin's Ampere GPU runs YOLOv8**s** (11.2M params) at full 640×640 FP16 resolution.

**Measured inference time: ~17ms** (engine built natively on device with TensorRT 10.3, MAXN 25W mode).

This is faster than the Nano running YOLOv8**n** (3.2M params) at 416×416 (~25ms) while using a significantly more accurate model.

**Impact on tracking:**
- **+20% accuracy** (mAP 37.3 → 44.9 on COCO val2017)
- **Better small-object detection**: 640px input resolves small people at drone altitude that 416px missed
- **Less bounding box jitter**: 1280÷640 = 2.0px per detection pixel (vs 1280÷416 = 3.07px on Nano)
  - Jitter drops from ±10-20px to ±5-10px in camera space
  - Dead zone can be halved (40px → 20px) for tighter following

### INT8 Option

Ampere supports INT8 quantization via Tensor Cores. YOLOv8s at INT8 runs faster — enabling higher throughput. Use `--int8` flag with `build_engine.py`.

**When to use INT8:**
- If you need to run heavier models (YOLOv8m, YOLOv8l) within the 30fps budget
- If you're running multiple AI tasks simultaneously (tracking + VIO + obstacle avoidance)

---

## GStreamer Camera Pipeline

### Orin Pipeline (JetPack 6.x)

```
v4l2src io-mode=2
  → image/jpeg (1280×720 @ 60fps)
  → nvv4l2decoder mjpeg=1       # GPU NVDEC
  → nvvidconv → BGRx             # GPU colorspace conversion
  → videoconvert → BGR            # Trivial alpha strip (~0.1ms)
  → appsink drop=1
```

### What Changed From Nano

The Nano pipeline had an extra step:
```
nvvidconv → I420 → videoconvert(CPU) → BGR
```

This I420 intermediate was a **workaround for a JetPack 4.6.x chroma corruption bug** where direct BGRx output from `nvvidconv` after MJPEG decode produced desaturated/grayscale frames. The bug was fixed in JetPack 5.0.

On the Orin (JetPack 6.x), we go directly to BGRx, saving ~1ms of CPU conversion per frame.

### RTSP Streaming

The Orin runs a secondary `GstRtspServer` pipeline parallel to the main detection loop.

- **Encoder priority:** `nvv4l2h264enc` (Orin HW) → `omxh264enc` (legacy HW) → `x264enc` (SW fallback)
- **Status (measured):** `nvv4l2h264enc` is not available via `gst-inspect-1.0` on this JetPack 10.3 install despite `nvidia-l4t-multimedia` being up to date. SW `x264enc` fallback is functional but adds ~5ms of memory-bandwidth contention. **RTSP is currently disabled in `settings.yaml`** (`rtsp.enabled: false`) until the hardware encoder issue is resolved.
- **Integration:** Feeds into QGroundControl or Mission Planner for live situational awareness when enabled.
- **To re-enable:** Set `rtsp.enabled: true` in `config/settings.yaml`.

---

## Control Loop

### Dead Zone

```
DEAD_ZONE_PX = 20 pixels (was 40 on Nano)
```

At 640×640 detection input, bounding box jitter is ~half of 416×416. The dead zone scales proportionally. This means the drone starts correcting **sooner** when the target actually moves, while still filtering out detector noise.

### P-Gains

```
kP_yaw = 0.5   # rad/s per normalized pixel error
kP_fwd = 1.5   # m/s per normalized pixel error (was 1.2 on Nano)
```

With 30fps camera output (actual measured), each correction is applied at the camera frame rate. The camera is the bottleneck at 30fps; the pipeline runs at camera speed regardless of inference headroom.

### EMA Filter

```
filter_alpha = 0.15
```

Unchanged from the tuned Nano value.

### Click-to-Track (QGroundControl)

The `DroneFollowController` runs a background MAVLink listener thread to intercept `COMMAND_LONG` (ID 2004: `MAV_CMD_CAMERA_TRACK_POINT`) messages. When an operator clicks on the RTSP video stream inside QGroundControl, the drone intercepts those normalized coordinates (0.0–1.0) and uses them to lock onto the nearest TensorRT track dynamically.

---

## Thermal Management

### Orin (Active Fan Cooling)

The Orin Nano Super dev kit includes an active cooling fan. Under sustained YOLOv8s inference:
- **Typical temperature**: 55–70°C
- **Throttling point**: ~97°C (hardware limit)
- **Our safety thresholds**: 90°C / 95°C (effectively never triggered)

Compare to the Nano (passive heatsink) which regularly hit 80°C+ and needed aggressive frame-skipping at 75°C/82°C.

The thermal frame-skipping mechanism is retained as a safety net but should never activate during normal operation.

### Thermal Zone Path

JetPack 6.x thermal zone numbering differs from JetPack 4.6.x:
- **Nano**: `thermal_zone0` = GPU/SoC temperature
- **Orin**: `thermal_zone1` = GPU/SoC temperature (zone0 is CPU cluster on Orin)

---

## TensorRT Engine Building

### Workspace Memory

```
workspace_bytes = 4096 MB (was 1024 MB on Nano)
```

The Orin has 8 GB RAM (vs 4 GB). Giving TensorRT 4× more workspace lets it benchmark more convolution "tactics" during engine compilation, potentially finding faster kernel implementations.

### Build Time

YOLOv8s at 640×640 on the Orin takes **~7 minutes** to build (measured: 7.2 minutes, 428 seconds). The engine must be built on the **target device** — engines built elsewhere trigger a TensorRT device-mismatch warning and run at degraded performance.

---

## Frame Rate Budget

Camera runs at **30 FPS** (configured and measured). Each frame has a **33.3ms budget**:

| Stage | Time (Orin, measured) | Time (Nano) |
|-------|----------------------|-------------|
| Camera decode (GPU) | ~1ms | ~2ms |
| TensorRT inference (FP16) | **~17ms** | ~25ms |
| Tracker (0 tracks) | ~0.0ms | ~0.5ms |
| Tracker (1–2 tracks) | ~1–4ms | ~0.5ms |
| Tracker (3–4 tracks) | ~5–7ms | ~1ms |
| Display / WebGCS | ~1ms | ~4ms |
| **Total (empty scene)** | **~19ms** | **~32ms** |
| **Total (busy scene, 4 tracks)** | **~26ms** | **~33ms** |
| **Headroom (busy scene)** | **~7ms** | **~0ms** |

**Notes:**
- Tracker time scales with track count due to appearance-gating histogram comparisons (O(tracks × detections)). This is expected and deliberate — the additional comparisons prevent ID stealing.
- Pipeline runs camera-limited at 30fps. Inference headroom does not increase frame rate beyond camera capability.
- Nano was consistently over-budget; Orin has ~7ms of headroom even in crowded scenes.

---

## Future Upgrade Path

### Camera Upgrade (CSI-2)
The Orin has native MIPI CSI-2 connectors. A CSI-2 camera (e.g., IMX477, 1080p60 or 4K30) eliminates USB bandwidth bottlenecks and enables:
- Zero-copy capture via `nvarguscamerasrc`
- ISP processing (auto-exposure, auto-white-balance) in hardware
- Higher resolution for better long-range detection

To add CSI support: implement a new `CSICamera` class behind `ICameraSource`. No changes to detector, tracker, or controller needed.

### Multi-Target Tracking
With ~7ms headroom in busy scenes, there is room to track and follow multiple targets simultaneously, switching between them based on priority rules.

### VIO Integration
Visual-Inertial Odometry (T265 or software-based) could be fused with the tracking data for GPS-denied environments. The Orin's CPU has enough headroom to run a VIO pipeline concurrently.

---

## Known Bugs & Concurrency Mechanics

### GLib Thread Deadlock & Unkillable Headless Mode
**Symptom:** Running with local display freezes instantly; running `--headless` cannot be killed with `Ctrl+C`.  
**Root cause:** OpenCV's GTK initialization creates a default GLib context on the main thread, which deadlocks against `GstRtspServer` trying to use the same context from a background thread. Meanwhile, PyGObject and GStreamer both swallow `SIGINT` at the C-level, preventing `KeyboardInterrupt` from reaching Python.  
**Fix:** 
1. Isolate the RTSP server to its own `GLib.MainContext.new()`.
2. Wrap the RTSP thread in `except KeyboardInterrupt: _thread.interrupt_main()`.
3. Force Python to handle signals by explicitly setting `signal.signal(signal.SIGINT, signal.default_int_handler)` in `main.py`.
