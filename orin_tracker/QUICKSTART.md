# Orin Tracker â€” Quick Start & Setup Guide

Get the tracker running on your **Jetson Orin Nano Super** from scratch.
**Target Device:** `<orin-user>@<ORIN_IP>`

---

## Step 0: Orin First-Time Setup (Dependencies)
*If you have already installed these, you can skip this step.*

SSH into the Orin from your Windows PC:
```bash
ssh <orin-user>@<ORIN_IP>
```

Install system libraries (GStreamer, OpenCV, and the full JetPack suite to guarantee TensorRT dependencies) and Python packages:
```bash
sudo apt update
sudo apt install -y python3-pip python3-dev libopencv-dev python3-opencv \
    gstreamer1.0-tools gstreamer1.0-alsa gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    nvidia-jetpack gir1.2-gst-rtsp-server-1.0

# Point pip to the CUDA headers so PyCUDA can compile from source
export PATH=/usr/local/cuda/bin:$PATH
export CPATH=/usr/local/cuda/include:$CPATH

pip3 install --upgrade pip
pip3 install pymavlink pyyaml Flask "numpy<2" scipy ultralytics tensorrt pycuda

# IMPORTANT: The ultralytics package installs a broken version of OpenCV from pip. 
# We MUST uninstall it so Python falls back to the system OpenCV (which has GStreamer support).
pip3 uninstall -y opencv-python opencv-python-headless
```

Point Linux to the NVIDIA hardware libraries by adding them to your PATH (run this once):
```bash
echo -e "\n# NVIDIA TensorRT/CUDA Paths\nexport LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:\$LD_LIBRARY_PATH" >> ~/.bashrc
source ~/.bashrc
```

---

## Step 1: Set Max Performance Mode

The Orin Nano Super needs to be in its 25W "Super" mode for peak performance. On the Orin SSH session:

```bash
sudo nvpmodel -m 0        # MAXN (25W) mode
sleep 3                   # Wait for frequencies to ramp up
sudo jetson_clocks        # Lock CPU/GPU/EMC to max frequency
```

> **Tip:** Add these to your `.bashrc` or a startup script so the Orin always boots into max mode.

---
    
## Step 2: Export the Model (On Windows PC)

Open a terminal on your Windows PC and run:
```bash
cd <repo-root>\orin_tracker
python tools\export_onnx.py
```

This downloads `yolov8s.pt` (~22 MB) and exports it to `models/yolov8s_640.onnx`.

---

## Step 3: Copy to the Orin

Open a **new** terminal on your Windows PC (do not use the SSH session) and copy the project:

```bash
scp -r <repo-root>\orin_tracker <orin-user>@<ORIN_IP>:~/Desktop/
```

Then, in your Orin SSH session, fix the script permissions (Windows strips executable permissions during transfer):
```bash
cd ~/Desktop/orin_tracker
chmod +x launch/*.sh
```

---


## Step 4: Build the TensorRT Engine (On the Orin)

Go back to your Orin SSH session:

```bash
cd ~/Desktop/orin_tracker
python3 tools/build_engine.py \
    --onnx models/yolov8s.onnx \
    --engine models/yolov8s_640_fp16.engine
```

First build takes **~7 minutes** (TensorRT benchmarks GPU tactics).  
Subsequent runs detect the engine and skip immediately. **Note:** If you copied a `.engine` file from another Jetson device, you MUST delete it first (`rm models/*.engine`) and rebuild it on the Orin natively. TensorRT engines are hardware-locked.

---

## Step 5: Verify Connectivity

Make sure Mission Planner is running on Windows with MAVLink output (UDP to `<GCS_IP>:14552`).
On the Orin:

```bash
./launch/verify_link.sh
```

You should see: **âœ… SUCCESS â€” MAVLink link is LIVE**

> **Note:** If this fails, or if you need to set up Mission Planner for the first time, read the full [MISSION_PLANNER_GUIDE.md](MISSION_PLANNER_GUIDE.md) which covers firewall rules, UDP port configuration (Ctrl+F menu), and real-world UART flight controller wiring.

---

## Step 6: Run the Tracker

```bash
./launch/start_tracker.sh
```

Or with options:

```bash
./launch/start_tracker.sh --headless    # No GUI (SSH)
./launch/start_tracker.sh --no-follow   # Tracking only, no drone commands
```

The WebGCS live stream is at: `http://<ORIN_IP>:5000`
The RTSP live stream is at: `rtsp://<ORIN_IP>:8554/live`

---

## Key Differences from Jetson Nano Version

| Setting | Nano (`jetson_tracker/`) | Orin (`orin_tracker/`) |
|---------|--------------------------|------------------------|
| Model | YOLOv8**n** (3.2M params) | YOLOv8**s** (11.2M params) |
| Input size | 416Ã—416 | **640Ã—640** |
| Camera FPS | 30 | **30** |
| Pipeline FPS | ~20 | **~30 (camera-limited)** |
| Thermal limit | 75Â°C / 82Â°C | **90Â°C / 95Â°C** (fan-cooled) |
| TensorRT workspace | 1 GB | **4 GB** |
| Dead zone | 40px | **20px** |
| GStreamer pipeline | I420 workaround (JetPack 4.6 bug) | **Direct BGRx** (bug fixed) |

---

## Useful Commands (Cheat Sheet)

If you are SSH'd into the Orin but want to force the camera/tracker window to **pop up on the physical HDMI monitor connected to the Orin**, prefix your commands with `export DISPLAY=:0`. 

**Start tracker and show window on Orin monitor:**
```bash
export DISPLAY=:0 && ./launch/start_tracker.sh
```

**Test only the camera (no AI, shows raw feed on Orin monitor):**
```bash
export DISPLAY=:0 && python3 tools/test_camera.py
```

**Test only the AI (no camera, measures max FPS):**
```bash
python3 tools/test_detector.py
```

---

## Troubleshooting

### "ImportError: libnvdla_compiler.so" or "libcudla.so.1"
This happens when `tensorrt` is imported, but the underlying NVIDIA JetPack libraries are missing or cannot be found by Linux. This is extremely common on the Orin Nano because it lacks DLA hardware, so basic JetPack installations skip these libraries, but TensorRT still requires them.

**Fix 1: Install the Master JetPack Package**
Force the OS to install every NVIDIA dependency, even for hardware the Nano doesn't have:
```bash
sudo apt update
sudo apt install -y nvidia-jetpack
```

**Fix 2: Point Linux to the NVIDIA Folders**
If the libraries are installed but Python still can't find them, add them to your `LD_LIBRARY_PATH` inside your `~/.bashrc`:
```bash
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### "Permission denied" when running scripts
If you see `-bash: ./launch/start_tracker.sh: Permission denied`, it means Windows stripped the Linux executable permissions when you copied the files over via `scp`.
**Fix:** Run `chmod +x launch/*.sh`

### "Internal data stream error" or "GStreamer pipeline failed to open"
This usually means a camera is not physically plugged into the Jetson/Orin, or it's plugged into the wrong port (e.g. not mapping to `/dev/video0`). 
**Fix:** Ensure the USB or CSI camera is plugged in. If it still fails, run `ls -l /dev/video*` to verify the camera exists, and update `config/settings.yaml` to match.

### "AttributeError: 'ICudaEngine' object has no attribute 'get_binding_shape'"
This means you are running older code that was written for JetPack 5 (TensorRT 8.x). In JetPack 6, NVIDIA upgraded to TensorRT 10, which completely removed `get_binding_shape`. 
**Fix:** Ensure you are using the latest version of this `orin_tracker` repository, which has been updated for TensorRT 10 natively.

### "ValueError: Namespace GstRtspServer not available"
GStreamer is trying to start the RTSP server but the Python bindings for it are missing.
**Fix:** Run `sudo apt install gir1.2-gst-rtsp-server-1.0`.

### High Inference Latency (~17-20ms instead of ~8ms)
If your `Det` time is much higher than expected, it is usually caused by:
1. **Wrong Power Mode:** The device is in 15W mode instead of MAXN. The `start_tracker.sh` script attempts to set this automatically (requires sudo).
2. **Clocks locked too early:** `jetson_clocks` was run immediately after `nvpmodel -m 0`. You must wait ~3 seconds between these commands for frequencies to ramp up, otherwise you lock the lower frequencies in place.
3. **SW x264 RTSP Encoding:** If the hardware encoder `nvv4l2h264enc` is unavailable, GStreamer falls back to `x264enc` (CPU). On the Orin, the CPU and GPU share the memory bus, so the software encoder steals memory bandwidth from TensorRT. You can disable RTSP in `config/settings.yaml` to instantly regain performance.
