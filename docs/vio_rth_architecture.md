# GPS-Denied VIO Return-to-Home System
## Master Architectural Presentation & Defense Document

**Author:** Aaditya Sabharwal | R&D Intern, IoTechWorld Avigation
**Platform:** CUAV X7+ (ArduPilot) + NVIDIA Jetson Nano 4GB (ROS1 Melodic)

---

## 1. Executive Topology & Hardware Interconnects

### 1.1 System Topology

```mermaid
flowchart TB
    subgraph FMU["CUAV X7+ Flight Management Unit â€” Hard Real-Time (ArduPilot RTOS)"]
        MCU["STM32H743 MCU @ 480MHz"]
        IMU["Redundant IMUs: ICM-42688-P / ICM-20689"]
        BARO["Dual MS5611 Barometers"]
        MAG["RM3100 Compass"]
        TIM["TIM3 Timer â†’ 30Hz Trigger Pulse"]
        CAP["Input Capture Pin â† STROBE Feedback"]
        EKF["EKF3 24-State Estimator"]
    end

    subgraph JETSON["Jetson Nano 4GB â€” Soft Real-Time (Ubuntu 18.04 / ROS1 Melodic)"]
        UART["termios UART Driver â€” /dev/ttyTHS1 @ 921600 baud (VMIN=0, VTIME=1)"]
        GST["GStreamer NVMM Pipeline"]
        VIO["sqrtVINS State Estimator"]
        MAVROS["MAVROS Middleware"]
        ZSTRIP["Z-Axis Strip & Covariance Inflation Node"]
    end

    subgraph CAM["MIPI-CSI2 Global Shutter Camera (TEVM/VLS3-AR0234)"]
        SENSOR["AR0234 Sensor Array"]
        STROBE["Hardware STROBE Output Pin"]
    end

    TIM -->|"30Hz Active Pulse â€” Auxiliary GPIO"| SENSOR
    SENSOR -->|"MIPI-CSI2 Ribbon â€” Raw Bayer Frame"| GST
    SENSOR -->|"STROBE goes HIGH at end of photon integration"| STROBE
    STROBE -->|"Hard-wired Feedback Line"| CAP
    CAP -->|"CAMERA_FEEDBACK (Msg 180)"| MCU
    MCU -->|"MAVLink over UART, 921600 baud"| UART
    UART --> MAVROS
    GST --> VIO
    VIO --> MAVROS
    MAVROS -->|"/mavros/vision_pose/pose"| ZSTRIP
    ZSTRIP -->|"VISION_POSITION_ESTIMATE, Z=0.0, cov_z=9999.0"| MAVROS
    MAVROS -->|"UART, 921600 baud"| EKF
    IMU --> EKF
    BARO --> EKF
    MAG --> EKF
```

### 1.2 Why MIPI-CSI2, Not USB 3.0 With Raw Trigger Pins

The bench-baseline TechNexion `UVCI-AR0234-C-S128-IR` is a **UVC (USB Video Class)** module. Its Type-C connector is electrically fixed by the USB-C spec: pins A3/B3 carry the TXN1/TXN2 differential transmit pair â€” not GPIO. The raw sensor's hardware EXPOSURE/STROBE line sits behind the module's onboard ISP and housing; reaching it requires micro-soldering onto the AR0234 die traces, which is not a serviceable interconnect for a flight system.

MIPI-CSI2 carrier variants (TEVM-AR0234 / VLS3-AR0234) break the sensor's native STROBE and I2C lines out to standard header pins by design. That is the only physical path that makes a hard-wired trigger â€” and, critically, a hard-wired **feedback** line â€” possible.

This is why the trigger architecture itself had to change, not just the connector:

- **Open-loop trigger (rejected):** CUAV X7+ fires a 30 Hz pulse and blindly stamps `CAMERA_TRIGGER` (Msg 112) with `time_usec`, assuming every pulse produced a frame. Under indoor auto-exposure, shutter time can stretch to 60â€“70 ms â€” longer than the 33.3 ms trigger period â€” so frames get dropped while the timestamp stream keeps counting. The `seq` counters desync permanently and VIO crashes on takeoff.
- **Closed-loop feedback (mandated):** the STROBE pin â€” which only goes high once the sensor has *actually finished* integrating a frame â€” is wired back into the flight controller's input-capture pin. The FMU only emits `CAMERA_FEEDBACK` (Msg 180) when a frame was physically captured. A timestamp is never sent without a corresponding frame.

### 1.3 Why Hardware Sync, Not `estimate_td: 1`

**The Hover Degeneracy nullspace.** Software time-delay estimation folds `t_d` into the optimizer's state vector:

$$\mathcal{X} = [\mathbf{p}_w, \mathbf{v}_w, \mathbf{q}_w, \mathbf{b}_a, \mathbf{b}_g, t_d, \lambda_1 \dots \lambda_m]$$

But the only gradient information the solver has for `t_d` comes from the *apparent velocity of features on the image plane* â€” the same term that drives the optical flow constraint $I_x u + I_y v + I_t = 0$. During a stable hover, feature velocities go to zero, so:

$$\frac{\partial (\text{reprojection error})}{\partial t_d} \to 0$$

`t_d` drops into the system's unobservable right nullspace exactly at the moment the drone is easiest to fly â€” hover. With no gradient to converge on, the solver oscillates, hunting for an undefined value, and injects noise into the pose estimate during the most stability-critical flight phase. Hardware triggering removes `t_d` from the state vector entirely: the flight controller's clock is the single master timing plane, so there is nothing left for the solver to estimate.

### 1.4 UART: termios, Not `setserial`

`/dev/ttyTHS1` is NVIDIA's Tegra High-Speed DMA driver â€” not the legacy 16550A UART. `setserial ... low_latency` targets the `ASYNC_LOW_LATENCY` ioctl, which only the legacy `/dev/ttyS*` driver implements; on `ttyTHS1` it fails outright (`Cannot set serial info: Invalid argument`). The correct low-latency path is configuring the POSIX termios struct directly inside the MAVROS/serial node â€” `VMIN = 0`, `VTIME = 1` â€” which forces an immediate read off the DMA ring buffer instead of waiting on the kernel's default buffering window.

### Expected Q&A Defense

**Q1: "Why not just use a USB 3.0 camera with a raw trigger wire soldered on â€” wouldn't that be cheaper and simpler than sourcing a MIPI carrier board?"**
> Soldering onto the AR0234's exposed die traces to reach EXPOSURE bypasses the sensor's ISP and voids the shielding/impedance characteristics the UVC housing is built around â€” it's not a repeatable or flight-safe interconnect. MIPI-CSI2 carrier variants expose the same STROBE/I2C lines through a designed header, at the same silicon cost, with no rework risk. It's not a cost trade-off, it's the only serviceable path to closed-loop feedback.

**Q2: "If CAMERA_FEEDBACK (Msg 180) requires a physical STROBE wire back to the FMU, what happens if that wire is damaged or disconnected mid-flight?"**
> No feedback pulses arrive, so no `CAMERA_FEEDBACK` messages are generated â€” the ROS-side timestamp-alignment node simply stops receiving trigger telemetry and the VIO pipeline loses its hardware time base. The system is designed to fail *safe* here: an EKF3 lane-health watchdog (Section 3) detects the loss of the ExternalNav stream and the flight controller falls back to whatever GNSS/baro lane is configured, rather than continuing to fly on a silently desynchronized VIO estimate.

---

## 2. The Zero-Copy Software & Memory Pipeline

### 2.1 Frame Pipeline â€” Photon to State Estimate

```mermaid
sequenceDiagram
    participant Sensor as AR0234 Sensor
    participant V4L2 as v4l2src (io-mode=2)
    participant NVDEC as nvv4l2decoder (HW)
    participant NVVID as nvvidconv (NVMMâ†’I420)
    participant CPU as videoconvert (CPU, BGR)
    participant CV as FAST Corner Detector
    participant VIO as sqrtVINS Pre-Integration
    participant MAV as MAVROS Serialization

    Sensor->>V4L2: Compressed MJPEG frame, 640x480@30Hz
    V4L2->>NVDEC: mmap ingestion, zero-copy handoff
    NVDEC->>NVVID: Hardware-decoded frame (NVMM buffer)
    NVVID->>CPU: I420 planar â†’ CPU memory
    CPU->>CV: BGR matrix (native OpenCV format)
    CV->>VIO: Tracked FAST corners (I_x, I_y gradients)
    VIO->>MAV: 6DoF pose, Cholesky-factored covariance
    MAV->>MAV: Strip Z, inflate cov_z to 9999.0
    MAV-->>Sensor: (loop closes at 30Hz)
```

### 2.2 The Corrected GStreamer Pipeline

```bash
v4l2src device=/dev/video0 io-mode=2 ! \
  image/jpeg, width=640, height=480, framerate=30/1 ! \
  nvv4l2decoder mjpeg=1 ! \
  nvvidconv ! video/x-raw, format=I420 ! \
  videoconvert ! video/x-raw, format=BGR ! \
  appsink drop=1
```

### 2.3 Why the Software `videoconvert` Bypass Is Mandatory

A fully hardware NVMM path â€” `nvv4l2decoder â†’ nvvidconv â†’ BGRx, all in NVMM` â€” is the theoretically faster pipeline, and it's what Document 2 originally specified. It is also broken on this stack: the `nvv4l2decoder` block on JetPack 4.6.x (L4T 32.x) has a known silicon/driver defect in its MJPEG decode path where the U/V chroma planes are mis-aligned during I420/I422 conversion. Feeding that corrupted plane data straight into a hardware `nvvidconv` color-space conversion doesn't just look wrong on screen â€” it destroys the exact spatial gradients ($I_x$, $I_y$) that FAST corner detection depends on, silently killing feature tracking before VIO even starts.

The fix keeps the GPU decode (still zero-copy, still hardware-accelerated) but inserts one CPU-side `videoconvert` after the frame has already been demoted to `I420` in NVMM. That single conversion step avoids the buggy direct-to-BGRx hardware path, at the cost of one memory copy per frame â€” a cost the Cortex-A57 can absorb at 640Ã—480/30Hz, unlike a full software decode.

### 2.4 Why sqrtVINS, Not Standard Sliding-Window MSCKF

To hit 30 Hz on a quad-core Cortex-A57, the pipeline must run in 32-bit single-precision arithmetic â€” 64-bit double-precision sliding-window optimization measured over 120 ms per frame on this hardware, an unusable ~8 Hz.

Standard covariance-form filters (MSCKF and similar) accumulate round-off error under repeated addition/subtraction of small numbers at 32-bit precision. Eventually the covariance matrix $P$ loses positive semi-definiteness ($P \not\ge 0$), which is mathematically required for the filter to remain valid â€” once it's lost, the estimator crashes.

**sqrtVINS never stores $P$ directly.** It tracks the Cholesky factor $L$ where $P = LL^T$, and updates $L$ via orthogonal transformations. Because $LL^T$ is positive semi-definite by construction for any real $L$, the representation cannot drift into an invalid state the way a directly-updated $P$ can â€” the structure itself enforces the constraint that 32-bit round-off would otherwise violate. This is what lets the filter run safely at single precision and ~2x the throughput of the sliding-window approach, with cold-start initialization in as little as 100 ms (3 keyframes).

### Expected Q&A Defense

**Q1: "You're doing a CPU memory copy in `videoconvert` specifically to work around a decoder bug â€” how much latency does that actually cost you, and is it bounded?"**
> At 640Ã—480 the I420â†’BGR copy is a fixed, small workload for the Cortex-A57 â€” it's a linear pass over ~460KB per frame, not a variable-cost operation, so it doesn't introduce jitter. It's a deterministic tax we accept in exchange for not silently corrupting every frame's gradient information, which would fail intermittently and be far harder to diagnose in flight than a fixed few milliseconds of copy latency.

**Q2: "Why not just avoid the bug by not using MJPEG/hardware decode at all, and decode in software from the start?"**
> Software JPEG decode at 640Ã—480/30Hz on a quad-core A57 competes directly with the VIO front-end for the same CPU budget that sqrtVINS needs to hit 30Hz. Keeping decode on the NVDEC hardware block and only paying a CPU cost for the final color conversion isolates the bug to the smallest possible software surface while preserving the CPU headroom the estimator needs.

---

## 3. Autopilot Integration & The EKF3 Z-Axis Failsafe

### 3.1 EKF3 Lane Configuration

| ArduPilot Parameter | Required Value | Functional Control-Theory Implication |
|---|---|---|
| `EK3_ENABLE` | `1` | Activates the 24-state EKF3 framework and multi-lane source switching. |
| `AHRS_EKF_TYPE` | `3` | Forces AHRS to use EKF3 exclusively, deprecating legacy estimators. |
| `EK3_SRC1_POSXY` | `6` | Horizontal position sourced from ExternalNav (VIO stream) instead of GPS. |
| `EK3_SRC1_VELXY` | `6` | Horizontal velocity sourced from ExternalNav. |
| `EK3_SRC1_POSZ` | `1` | Altitude sourced from the internal MS5611 barometer â€” deliberately *not* VIO. |
| `EK3_SRC1_YAW` | `6` | Heading sourced from vision, bypassing the RM3100 compass in EM-noisy enclosed environments. |
| `CAM_FEEDBACK_PIN` | GPIO input-capture pin | Monitors the hard-wired STROBE line to generate `CAMERA_FEEDBACK` (Msg 180). |

### 3.2 Why Barometer for Altitude, Not VIO â€” and the Snap Bug It's Actually Protecting Against

Monocular VIO's metric scale is inherently unobservable (Section 4.2) and its vertical-axis drift compounds fastest â€” so `POSZ = 1` (barometer) is the correct default, sidestepping VIO's Z-drift entirely in favor of a sensor that's stable over long missions.

But setting `EK3_SRC1_POSZ = 1` is **not sufficient by itself**. There's an undocumented behavior in ArduPilot's `AP_NavEKF3` core: when a `VISION_POSITION_ESTIMATE` or `ODOMETRY` MAVLink packet arrives carrying a full 3D position, EKF3's Position-Down state snaps instantaneously to the incoming Z-value â€” **even when `EK3_SRC1_POSZ` is explicitly configured to ignore VIO and trust the barometer.** The parameter controls which source EKF3 nominally *fuses on*, not whether an incoming full-3D external-nav packet can override the vertical state outright. Since monocular Z-drift is exactly the axis most corrupted by scale unobservability, this snap can command an uncontrolled descent that the barometer configuration was supposed to prevent.

### 3.3 The Middleware Countermeasure: Flatten Z, Inflate Covariance to âˆž

The fix has to happen upstream of the FMU, in the Jetson-side MAVROS bridge, since the snap behavior can't be disabled on the ArduPilot side. Before the VIO pose is serialized into `VISION_POSITION_ESTIMATE`:

1. **Flatten** the Z-translation field to `0.0`.
2. **Inflate** the Z-axis entries of the pose covariance matrix to `9999.0` (effectively infinite variance).

```mermaid
flowchart LR
    A["VIO Pose Output<br/>(x, y, z, cov)"] --> B{"Z-Axis Strip Node"}
    B -->|"z â†’ 0.0"| C["Flattened Pose"]
    B -->|"cov_z â†’ 9999.0"| C
    C --> D["MAVROS Serialization"]
    D --> E["VISION_POSITION_ESTIMATE (MAVLink)"]
    E --> F["ArduPilot EKF3"]
    F -->|"Sees astronomical Z variance"| G["Rejects visual Z-data"]
    G --> H["Falls back to MS5611 Barometer<br/>(honors EK3_SRC1_POSZ=1)"]
```

An EKF operates on the principle that measurements with very high declared variance are given correspondingly low trust in the fusion step. By declaring the Z-axis variance as astronomically high, the filter's own math is used against the snap behavior: EKF3 mathematically discounts the Z-channel of the incoming packet to near-zero weight and continues trusting the barometer, without ever needing a firmware-level fix.

### Expected Q&A Defense

**Q1: "Isn't setting covariance to 9999.0 a hack rather than a real fix? Why not patch or avoid the ArduPilot behavior directly?"**
> It's a deliberate use of the EKF's own trust mechanism rather than fighting the firmware. Patching `AP_NavEKF3` would mean maintaining a custom ArduPilot fork â€” a much larger maintenance and certification burden for a Phase 1 bench system. Declaring a variance is a standard, spec-compliant way to tell any Kalman filter "don't trust this channel," and it's fully reversible from the middleware side if the firmware behavior changes upstream.

**Q2: "If you're already discarding VIO's Z-axis, why compute full 6DoF VIO at all instead of a cheaper 5DoF estimator?"**
> XY-position and yaw are exactly the channels GPS and the compass can't provide reliably in this environment â€” VIO is doing real load-bearing work there. Z is the one axis where a better onboard sensor (the barometer) already exists and is cheaper and more stable than vision. Rather than re-deriving a specialized 5DoF estimator, we let VINS run its full, well-tested 6DoF formulation and discard only the one channel we don't need â€” that's a middleware-layer decision, not a modeling limitation.

---

## 4. Aerodynamic Failsafes and RTH Kinematics

### 4.1 FILO Spatial Logging â€” Distance-Triggered, Not Time-Triggered

The outbound breadcrumb trail is logged by Euclidean distance, not by a fixed clock tick:

$$\Delta d = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2}$$

A coordinate is pushed onto the FILO stack only when $\Delta d$ exceeds **1.0 meter** since the last logged pose. Temporal logging (e.g., once per second) would flood the stack with near-duplicate coordinates any time the drone hovers to inspect something, wasting memory and â€” worse â€” creating a return path with dense, low-value waypoints exactly where precision matters least.

### 4.2 Kinematic Decoupling â€” Defeating the "Aerodynamic Flip"

**The failure mechanism.** When the RTH sequence pops the first breadcrumb, that target sits directly *behind* the drone's current heading. Standard multirotor guidance logic wants the nose pointed at the target, so the flight controller simultaneously commands:
- a ~180Â° yaw reversal, and
- an aggressive pitch reversal to kill forward momentum.

Commanding maximum yaw angular acceleration and extreme pitch deflection at the same instant cross-couples torque across the hexacopter's motor mixer. The PID loops saturate, integral windup sets in, and the airframe flips.

**The decoupling solution.** The RTH node does not command the drone to yaw toward the target. It computes a **reverse translation vector** in the X-Y plane while explicitly holding the outbound yaw heading fixed â€” the drone flies backward, tail-first along its own track, never rotating. The attitude controller only ever sees a linear pitch command to manage reverse velocity; no coupled yaw-pitch saturation event can occur because yaw is never commanded to move at all.

```mermaid
flowchart TD
    A["RTH Triggered â€” Pop FILO Stack"] --> B{"Target is behind current heading"}
    B -->|"Naive approach"| C["Command 180Â° yaw + pitch reversal"]
    C --> D["Motor mixer cross-coupling"]
    D --> E["PID integral windup"]
    E --> F["Aerodynamic Flip â€” Crash"]
    B -->|"Kinematic Decoupling"| G["Hold outbound yaw heading fixed"]
    G --> H["Command reverse X-Y translation only"]
    H --> I["Linear pitch control, no yaw coupling"]
    I --> J["Stable backward retrace"]
```

Arrival handling closes the loop safely: on entering the final tolerance sphere, the node explicitly publishes a hard zero-velocity `TwistStamped` $(0,0,0)$ to `/mavros/setpoint_velocity/cmd_vel`. Without this, ArduPilot continues tracking the last commanded velocity vector indefinitely once the node stops publishing position setpoints â€” a silent flyaway risk at exactly the moment the mission should be ending safely.

### 4.3 The Dynamically Expanding Tolerance Sphere

**Why static tolerances fail.** Monocular VIO has no stereo baseline, so metric scale is inferred entirely from double-integrated IMU acceleration â€” a process that accumulates roughly 2% Absolute Trajectory Error (ATE) over distance traveled on this class of embedded optimizer. On a 100 m outbound leg, the VIO map's internal notion of "origin" can be ~2.0 m removed from physical reality by the time the drone turns around.

A static arrival radius (e.g., 0.3 m) breaks under that drift: the drone can be physically standing at the real-world breadcrumb while VIO still reports it as 2.0 m away. The controller keeps commanding thrust to close a gap that doesn't physically exist â€” the classic waypoint "hunting" failure, producing high-speed orbiting and wall strikes.

**The governing calculus:**

$$r_{tol} = r_{base} + K_d \int |ds|$$

- $r_{base} = 0.3\text{ m}$ â€” the ArduPilot position controller's baseline mechanical precision under ideal conditions.
- $K_d = 0.02$ â€” the empirical scale-drift coefficient, matching the ~2% ATE baseline for optimization-based monocular VIO on this hardware.
- $\int |ds|$ â€” cumulative scalar distance traveled since VIO initialization at boot.

```mermaid
flowchart LR
    A["Takeoff â€” âˆ«|ds| = 0<br/>r_tol = 0.3m"] --> B["Outbound flight<br/>âˆ«|ds| grows"]
    B --> C["Turnaround at 100m<br/>r_tol â‰ˆ 2.3m (expanded)"]
    C --> D["Return flight begins<br/>âˆ«|ds| unwinds"]
    D --> E["Approaching origin<br/>r_tol tightens toward 0.3m"]
    E --> F["Final approach<br/>High-precision hover + landing"]
```

At the far turnaround point, $r_{tol}$ has expanded to roughly 2.3 m â€” the sphere is deliberately loose exactly where drift is worst, so the controller crosses the threshold early and smoothly cuts the corner to the next breadcrumb instead of hunting. As the drone retraces its path, $\int|ds|$ from the *current* position back to origin shrinks, and $r_{tol}$ contracts back toward the 0.3 m baseline â€” forcing high-precision alignment exactly at the point where precision is achievable and necessary: the final landing.

### Expected Q&A Defense

**Q1: "If VIO drift is unbounded over time, doesn't the tolerance sphere just keep growing until it's useless â€” what stops it from becoming, say, 10 meters wide on a long mission?"**
> $r_{tol}$ is a function of *distance already traveled from takeoff*, and by construction it only ever grows on the outbound leg and shrinks on the return leg â€” it's bounded by the mission's own geometry, not by elapsed time. For genuinely long-range missions we'd pair this with the Range-VIO / downward LiDAR scale correction to actively bound the 2% drift coefficient rather than just tolerating it â€” that's a planned hardening step, not a gap in the current logic.

**Q2: "Kinematic decoupling means the drone flies backward with cameras and sensors facing the wrong way relative to travel direction â€” doesn't that blind the VIO frontend to obstacles ahead on the return path?"**
> The monocular camera's FOV was already mapping the corridor geometry on the outbound leg, and the FILO breadcrumbs encode that already-explored space â€” the return path is, by construction, a path the drone has already flown safely once. The forward-facing camera during backward translation is watching the direction the outbound flight came from, i.e., terrain it already has feature correspondences for, which if anything improves tracking robustness on the retrace versus a fresh unmapped corridor.

---

*All parameter values, MAVLink message IDs, and pipeline configurations reflect the final audited hardware-in-the-loop architecture.*
