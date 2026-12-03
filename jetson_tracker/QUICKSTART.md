# Jetson Tracker â€” QUICKSTART

> Full pipeline: Camera â†’ YOLOv8 Detection â†’ SORT Tracking â†’ MAVLink Follow (SITL & Hardware)

---

## System Map (Windows SITL Setup)

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”         â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚  JETSON NANO        â”‚         â”‚  WINDOWS PC              â”‚
â”‚  <JETSON_IP>       â”‚â”€â”€â”€â”€â”€â”€â”€â”€â–ºâ”‚  <GCS_IP>            â”‚
â”‚                     â”‚ MAVLink â”‚                          â”‚
â”‚  Runs:              â”‚ UDP     â”‚  Runs:                   â”‚
â”‚  â€¢ YOLOv8 detector  â”‚ :14552  â”‚  â€¢ Mission Planner SITL  â”‚
â”‚  â€¢ SORT tracker     â”‚         â”‚  â€¢ Ctrl+F UDP Inbound    â”‚
â”‚  â€¢ MAVLink client   â”‚         â”‚                          â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜         â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
         â†‘
    USB Webcam
```

---

## Every-Session Launch Sequence

### STEP 1 â€” Start SITL in Mission Planner (Windows)
1. Open **Mission Planner** â†’ **Simulation** â†’ **Multirotor**.
2. Press **Ctrl + F** â†’ click **MAVLink**.
3. Set top row:
   - **Type**: `UDP`
   - **Direction**: `Inbound`
   - **Port**: `14552`
   - **Host/Baud**: `0.0.0.0`
   - **Write**: `[x]` checked
   - **Go**: Click `Start` (will read `Started`).

---

### STEP 2 â€” Arm & Takeoff
1. In Mission Planner â†’ **Actions** tab.
2. Mode â†’ **Guided**.
3. Click **Arm**.
4. Set altitude `5` â†’ click **Takeoff**.

---

### STEP 3 â€” Run Tracker on Jetson (SSH)
```bash
cd ~/Desktop/jetson_tracker && python3 main.py
```

1. Click on a target bounding box (turns cyan).
2. Move in front of camera â€” drone follows in Mission Planner!

---

## Hardware Deployment (Future Real Flight Controller)

When connecting to a physical flight controller over UART, edit `config/settings.yaml` on Jetson:
```yaml
follow:
  connection_string: "/dev/ttyTHS1"
  baud_rate: 57600
```
No other code changes needed!

---

## Tracker Controls (when GUI window is open)

| Action | Effect |
|--------|--------|
| **Click** a bounding box | Lock onto that target â€” drone follows it |
| **Click** same box again | Deselect â€” drone stops following |
| **Click** empty space | Deselect |
| **Q** or **Esc** | Quit cleanly |

---

## Modes

```bash
# Full pipeline (default)
./launch/start_tracker.sh

# Headless â€” no GUI (SSH without display)
./launch/start_tracker.sh --headless

# Tracking only â€” no MAVLink commands sent
./launch/start_tracker.sh --no-follow
```

**Live Streams:**
* WebGCS: `http://<jetson-ip>:5000`
* RTSP Stream: `rtsp://<jetson-ip>:8554/live` (Open in QGroundControl or VLC)

---

## Configuration

All tuneable parameters are in **`config/settings.yaml`**.  
You should never need to edit any Python file for routine changes.

| Section | Key setting |
|---------|------------|
| `camera` | Device path, resolution, FPS |
| `detector` | Model path, confidence threshold |
| `tracker` | Max age, min hits, IoU threshold |
| `follow` | `connection_string` â€” switch between SITL and real FC here |

### Switch to Real Flight Controller (Future)
In `config/settings.yaml`, change:
```yaml
# SITL on Windows Mission Planner (current)
connection_string: "udpout:<GCS_IP>:14552"

# Real FC over UART (future)
connection_string: "/dev/ttyTHS1"
```
That single line is the only change needed.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `verify_link.sh` fails | SITL not running or wrong IP | Run `start_sitl.sh` first |
| `Permission denied` on scp | Wrong username | Use `<jetson-user>@` for Jetson, `ubuntu@` for Ubuntu |
| `No camera` error | Wrong `/dev/video*` | Run `ls /dev/video*` on Jetson and update `config/settings.yaml` |
| Tracker shows but drone doesn't move | Target not locked | Click a bounding box in the GUI window |
| `Heartbeat received` but drone unresponsive | Not in GUIDED mode | In MAVProxy console type: `mode guided` |
