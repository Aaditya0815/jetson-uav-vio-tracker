# ARCHITECTURE.md
# jetson_tracker â€” System Architecture

> ðŸ“– **Master Handover Document**: For complete system documentation, step-by-step guides, problem history, and hardware upgrade instructions, see **[HANDOVER_DOCUMENTATION.md](../docs/handover_reference.md)**.

---

## What This System Does

```
Camera â†’ Detect objects â†’ Track them across frames â†’ User picks one â†’ Drone follows it
```

More precisely:

1. **Camera** captures video frames from a USB webcam on the Jetson Nano.
2. **Detector** runs each frame through a YOLOv8n neural network (on the GPU) and returns a list of bounding boxes for people, vehicles, and animals.
3. **Tracker** connects detections across frames so each object gets a persistent ID that doesn't change as it moves.
4. **User** clicks on a tracked object in the local preview window OR via the **QGroundControl RTSP stream** (using MAVLink click coordinates) to "lock on" to it.
5. **Follow module** takes the locked target's position and sends velocity/position setpoints to the flight controller via MAVLink so the drone physically follows it.

---

## Why the Interfaces Exist (The Core Design Rule)

The team lead has stated explicitly: **if we change hardware in the future â€” different camera, different detection model, different flight controller â€” we should be able to do so by changing code in one folder, not across the whole system.**

That requirement, given directly by a stakeholder, is why every major component has an **interface** (an abstract contract) that sits between it and the rest of the system. The system only ever depends on the interface, never on the concrete hardware class. Swapping hardware means writing a new concrete class in one folder; nothing else changes.

| Interface | Defined in | What it hides | What can be swapped behind it |
|---|---|---|---|
| `ICameraSource` | `perception/camera/interface.py` | Camera hardware, GStreamer pipelines | USB webcam â†’ CSI-2 sensor, RTSP stream |
| `IDetector` | `perception/detector/interface.py` | TensorRT, model format, NMS logic | YOLOv8n â†’ fine-tuned model, different architecture |
| `ITracker` | `perception/tracker/interface.py` | Kalman filter math, assignment algorithm | SORT â†’ ByteTrack, DeepSORT |
| `GimbalController` | `control/mavlink_controller.py` | MAVLink protocol, gimbal PID loop | pymavlink UDP â†’ Serial UART, different FC |

---

## Folder Structure

```
jetson_tracker/
â”œâ”€â”€ perception/          # All computer-vision and FC-output code lives here
â”‚   â”œâ”€â”€ camera/
â”‚   â”‚   â”œâ”€â”€ interface.py      # ICameraSource â€” the contract
â”‚   â”‚   â””â”€â”€ usb_camera.py     # USBCamera â€” the implementation
â”‚   â”œâ”€â”€ detector/
â”‚   â”‚   â”œâ”€â”€ interface.py      # IDetector â€” the contract
â”‚   â”‚   â””â”€â”€ tensorrt_detector.py  # TensorRT YOLOv8 â€” the implementation
â”‚   â”œâ”€â”€ tracker/
â”‚   â”‚   â”œâ”€â”€ interface.py      # ITracker â€” the contract
â”‚   â”‚   â””â”€â”€ sort_tracker.py   # SORT algorithm â€” the implementation
â”‚
â”œâ”€â”€ control/
â”‚   â””â”€â”€ mavlink_controller.py # GimbalController: pymavlink ArduPilot control loop
â”‚
â”œâ”€â”€ config/
â”‚   â””â”€â”€ settings.yaml    # All tunable parameters. No Python changes needed
â”‚                        # for routine config changes (device path, thresholds, etc.)
â”‚
â”œâ”€â”€ models/              # TensorRT .engine files. NOT committed to git â€”
â”‚                        # engines are GPU-architecture-specific, must be
â”‚                        # built on the target device. See tools/build_engine.py.
â”‚
â”œâ”€â”€ logs/                # CSV tracking output. One file per run.
â”‚
â”œâ”€â”€ tools/               # Standalone scripts. Run these manually, not as part
â”‚   â”œâ”€â”€ test_camera.py   #   of the main pipeline.
â”‚   â”œâ”€â”€ export_onnx.py   #   Run on Windows PC to export YOLOv8 â†’ ONNX
â”‚   â””â”€â”€ build_engine.py  #   Run on Jetson to compile ONNX â†’ TensorRT engine
â”‚
â”œâ”€â”€ main.py              # Entry point. Wires components together and runs the loop.
â”œâ”€â”€ ARCHITECTURE.md      # This file.
â””â”€â”€ README.md            # Setup and run instructions.
```

---

## Data Flow (What Gets Passed Between Components)

```
[ICameraSource].read()
    â†’ Frame(image, frame_id, timestamp_sec, width, height)
         â†“
[IDetector].detect(frame)
    â†’ List[Detection(bbox, confidence, class_id, class_name)]
         â†“
[ITracker].update(detections, frame_id, timestamp)
    â†’ List[Track(track_id, bbox, center, velocity, class_id, state)]
         â†“
[User clicks on a track in the display window OR in QGroundControl over MAVLink]
    â†’ followed_track_id is set
         â†“
[GimbalController].update(target_cx, target_cy)
    â†’ MAVLink DO_MOUNT_CONTROL pitch/yaw rate sent to FC
```

Each step consumes the output of the previous one. Nothing knows about
implementation details of the next step â€” it only knows the data type.

---

## Configuration

Everything tunable lives in `config/settings.yaml`. You should not need to
edit any Python file for routine adjustments (camera resolution, confidence
thresholds, FC baud rate, etc.). See the comments inside settings.yaml for
what each parameter does.

---

## Detection Classes

We use stock YOLOv8n weights trained on COCO (80 classes), but only keep
the 18 classes relevant to this drone's use case. All others are discarded
at post-processing before the tracker ever sees them.

| Person | Vehicles | Animals |
|---|---|---|
| person | bicycle, car, motorcycle, airplane, bus, train, truck, boat | cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe |

**On fine-tuning:** The IDetector interface is designed so the model can be
swapped without touching anything else. When the team is ready to fine-tune
on domain-specific (outdoor/drone-view) data, the workflow is:
1. Train the model, export to ONNX, build TensorRT engine on the Jetson.
2. Update `config/settings.yaml: detector.model_path`.
3. Nothing else changes.

---

## Known Bugs and Workarounds

### JetPack 4.6.x: MJPEG Hardware Decoder Chroma Corruption
**Symptom:** Frames appear desaturated, incorrect colours, or partially grayscale.  
**Root cause:** The `nvv4l2decoder mjpeg=1` hardware block mis-aligns U/V chroma
planes during YUV â†’ BGR conversion in JetPack 4.6.x L4T 32.6.x drivers.  
**Fix:** We insert a CPU-side `videoconvert` step after demoting the NVMM buffer
to I420. This adds ~1ms per frame but gives correct colours. The GStreamer pipeline
in `usb_camera.py` implements this; do not "optimise" it away.

### Jetson `/dev/ttyTHS1`: `setserial low_latency` Does Not Work
**Symptom:** `sudo setserial /dev/ttyTHS1 low_latency` returns `Cannot set serial info: Invalid argument`.  
**Root cause:** `/dev/ttyTHS1` is NVIDIA's Tegra High Speed DMA driver, which does
not implement legacy 16550A UART ioctls that `setserial` requires.  
**Fix:** Configure POSIX `termios` directly in the pymavlink connection setup
if using UART. Our `mavlink_controller.py` defaults to UDP for compatibility.

### GLib Thread Deadlock & Unkillable Headless Mode
**Symptom:** Running with local display freezes instantly; running `--headless` cannot be killed with `Ctrl+C`.  
**Root cause:** OpenCV's GTK initialization creates a default GLib context on the main thread, which deadlocks against `GstRtspServer` trying to use the same context from a background thread. Meanwhile, PyGObject and GStreamer both swallow `SIGINT` at the C-level, preventing `KeyboardInterrupt` from reaching Python.  
**Fix:** 
1. Isolate the RTSP server to its own `GLib.MainContext.new()`.
2. Wrap the RTSP thread in `except KeyboardInterrupt: _thread.interrupt_main()`.
3. Force Python to handle signals by explicitly setting `signal.signal(signal.SIGINT, signal.default_int_handler)` in `main.py`.

---

## Extension Points (Future Work, Not Built Yet)

These are intentionally NOT implemented this sprint. Extension points are marked
with `# FUTURE:` comments in the relevant files.

- **VIO / GPS-denied navigation** â€” the `GimbalController` architecture can be
  extended to send VIO odometry to ArduPilot via `VISION_POSITION_ESTIMATE`.
- **Fine-tuned detection model** â€” swap `model_path` in settings.yaml.
- **Multi-target follow** â€” the tracker already assigns IDs to all confirmed
  tracks; the follow module currently locks one. Multi-target would require
  UI changes in main.py and potentially a swarm-coordination layer.
- **CSV logging** â€” a `logging/` module implementing a background CSV writer
  can be added without touching any existing code.

---

## Hardware Reference

| Component | Spec | Notes |
|---|---|---|
| Compute | Jetson Nano 4GB, Maxwell GPU (128 CUDA cores) | |
| OS | Ubuntu 18.04, JetPack 4.6.x, L4T 32.6.x | Python 3.6 constraint |
| Camera | Logitech 720p USB 3.0 webcam | Must use BLUE USB-A port on J101 |
| TensorRT | 8.0.1 | Workspace capped at 1024 MB on this device |
| CUDA | 10.2 | |
| FC | ArduPilot-based (CUAV X7+ or similar) | GUIDED mode required for offboard setpoints |
| FC link | UART at `/dev/ttyTHS1` or `/dev/ttyUSB0` | Baud rate: see settings.yaml |
