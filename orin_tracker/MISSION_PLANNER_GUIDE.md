# Mission Planner & MAVLink Setup Guide

This guide covers how to link the Orin Tracker to ArduPilot via Mission Planner (for simulation/SITL) or directly to a flight controller like the CUAV X7+ (for real-world flight).

---

## 1. Connecting for Simulation (SITL)

When testing indoors, the Orin Tracker runs on the Jetson, but it sends movement commands over your WiFi/Ethernet network to Mission Planner running on your Windows PC.

### Step 1: Configure the Orin
1. Open a terminal on Windows and check your IPv4 address using `ipconfig`. (Let's assume it is `<GCS_IP>`).
2. On the Orin, edit `config/settings.yaml`:
   ```yaml
   follow:
     connection_string: "udpout:<GCS_IP>:14552"
   ```
   *Note: `udpout` tells the Orin to aggressively push data to that IP without waiting for a handshake.*

### Step 2: Configure Mission Planner (Windows)
By default, Mission Planner connects to a simulator via TCP, but it doesn't automatically listen for external MAVLink commands on UDP. You must configure it to route our Orin's packets into the simulation.

1. Open Mission Planner and connect to your SITL simulator (e.g. TCP port 5760).
2. Press **Ctrl + F** to open the hidden Temp menu.
3. Click the **Mavlink** button.
4. In the `SerialOutput - Mavlink` window that pops up:
   - Row 1 Type: Select **UDP Inbound** from the dropdown.
   - Port: Enter **14552**.
   - Check the **Write** box.
   - Click **Connect** or **Start**.
5. The Orin is now allowed to inject MAVLink packets into the simulation.

### Step 3: Verifying the Connection
Run the verification script on the Orin:
```bash
./launch/verify_link.sh
```
If successful, it means the Orin successfully reached Mission Planner.

---

## 2. Connecting for Real Flight (Hardware UART)

When flying outside, the Orin mounts to the drone and connects directly to the Flight Controller (e.g. CUAV X7+) via a physical serial cable.

### Step 1: Wiring
Connect the Orin's GPIO UART pins (usually UART1 / `ttyTHS0` or `ttyTHS1`) to the `TELEM1` or `TELEM2` port on your Flight Controller (CUAV X7+).
* **TX (Orin)** â†’ **RX (X7+ / Pixhawk)**
* **RX (Orin)** â†’ **TX (X7+ / Pixhawk)**
* **GND (Orin)** â†’ **GND (X7+ / Pixhawk)**
* *Do NOT connect 5V/VCC.*

### Step 2: Configure the Orin
Edit `config/settings.yaml`:
```yaml
follow:
  connection_string: "/dev/ttyTHS1"  # Or whatever UART port you wired to
  baud_rate: 115200                  # Must match the FC TELEM parameter
```

### Step 3: Configure ArduPilot
In Mission Planner -> Full Parameter List, set the TELEM2 port parameters:
* `SERIAL2_PROTOCOL` = 2 (MAVLink 2)
* `SERIAL2_BAUD` = 115 (115200 baud)

---

## 3. How the Tracker Controls the Drone

Understanding how the system works will help you debug issues.

1. **HEARTBEAT (1 Hz):** The Orin sends a heartbeat every second. If ArduPilot doesn't receive this, it will exit GUIDED mode after ~3 seconds for safety.
2. **WebGCS Lock:** Open `http://<orin-ip>:5000` and click a bounding box to designate a "VIP Target".
3. **Velocity Commands (20 Hz):** ONLY when a VIP target is locked, the Orin sends `SET_POSITION_TARGET_LOCAL_NED` messages. These command the drone to move forward/backward/yaw to keep the target centered.

---

## 4. Troubleshooting Common Issues

### Issue 1: "verify_link.sh hangs and times out" (Simulation)
**Cause:** Windows Defender Firewall is blocking incoming UDP packets on port 14552.
**Fix:** 
1. Open Windows "Windows Defender Firewall with Advanced Security".
2. Click "Inbound Rules" -> "New Rule".
3. Select "Port" -> "UDP" -> Specific local ports: `14552`.
4. Allow the connection for Domain, Private, and Public.
**Alternative Fix:** Ensure your PC's IP address hasn't changed. Run `ipconfig` and update `settings.yaml`.

### Issue 2: "Drone ignores the tracker / won't move"
**Cause 1:** The drone is not in the correct flight mode. ArduPilot will reject velocity commands unless the drone is in **GUIDED** mode.
**Fix:** Switch to GUIDED mode using your RC transmitter or Mission Planner.
**Cause 2:** You haven't locked a target.
**Fix:** Open `http://<orin-ip>:5000` and click on a person/vehicle. The UI will show a red targeting reticle, and the commands will start flowing.

### Issue 3: "Permission denied for /dev/ttyTHS1" (Real Flight)
**Cause:** The `nano` Linux user doesn't have permission to use serial ports.
**Fix:** Add your user to the `dialout` group (run on Orin):
```bash
sudo usermod -aG dialout $USER
```
Then log out and log back in (or reboot the Orin).

### Issue 4: "Drone oscillates or violently twitches left and right"
**Cause:** The Proportional gains (`kP_yaw`, `kP_fwd`) are too high for your specific drone's weight/tune, or the `setpoint_hz` is overwhelming the flight controller buffer.
**Fix:** 
1. Open `config/settings.yaml`.
2. Lower `kP_yaw` (e.g., from 0.5 to 0.3).
3. Ensure `setpoint_hz` is not higher than 20. (Higher rates can buffer-bloat ArduPilot's serial queue, causing delayed, violent reactions).

### Issue 5: How to view the Orin's video inside Mission Planner?
If you have RTSP enabled on the Orin (see `QUICKSTART.md`), you can view it directly inside the Mission Planner HUD.
**Fix:**
1. In Mission Planner, Right-Click anywhere on the Artificial Horizon / HUD.
2. Select **Video** -> **Set GStreamer Source**.
3. Paste the Orin's RTSP URL: `rtsp://<orin-ip>:8554/live`
4. The HUD will now be underlaid with the live object-tracking video.
