"""
MAVLink Controller for Target Tracking (ArduPilot Integration)

This module handles communication with an ArduPilot-based flight controller via
MAVLink. It implements a P-controller + EMA filter that takes pixel errors (how far
the followed target is from the camera center) and outputs MAVLink velocity commands
to keep the target centred.

ArduPilot-specific notes
------------------------
- HEARTBEAT at 1 Hz is MANDATORY. ArduPilot exits GUIDED mode after ~3 s without
  a heartbeat from the companion computer. This is a safety feature; if the Orin
  crashes, the drone should stop following.
- Velocity setpoints should be sent at 10-30 Hz. We default to 20 Hz.
  Sending at 60 Hz (one per camera frame) wastes serial bandwidth and can
  overflow UART buffers on Pixhawk/Cube flight controllers.
- MAV_FRAME_BODY_NED is used so the drone moves relative to its own heading,
  not an absolute world frame â€” correct for a body-fixed camera.

Multi-camera future note
------------------------
Currently wired for a single forward-facing camera. If a second camera is added
(e.g., thermal / IR), this controller remains unchanged. The perception layer
(SORT tracker) would be extended to fuse multi-stream detections and pass a
single (target_cx, target_cy) to this controller's update() method.
"""

import logging
import threading
import time
from typing import Optional, Callable

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None

logger = logging.getLogger("tracker.control")


class DroneFollowController:
    def __init__(
        self,
        connection_string: str = "udp:127.0.0.1:14550",
        baud: int = 115200,
        frame_width: int = 1280,
        frame_height: int = 720,
        setpoint_hz: int = 20,
        on_click_callback: Optional[Callable[[float, float], None]] = None,
    ):
        """
        Initialise the MAVLink connection and start background threads.

        Parameters
        ----------
        connection_string : str
            pymavlink connection string. Examples:
              UDP (SITL):  "udpout:192.168.1.100:14552"
              UART (real): "/dev/ttyTHS1"
        baud : int
            Baud rate for serial connections (ignored for UDP).
        frame_width, frame_height : int
            Camera frame dimensions used to calculate the frame centre and
            normalise pixel errors for the P-controller.
        setpoint_hz : int
            Rate at which velocity setpoints are sent to ArduPilot.
            Recommended: 20 Hz. Valid range: 10-30 Hz.
            Do NOT use camera FPS (60 Hz) â€” it overflows the FC serial buffer.
        on_click_callback : Callable[[float, float], None]
            Called when QGroundControl sends a MAV_CMD_CAMERA_TRACK_POINT click.
            Arguments are (rel_x, rel_y) in [0.0, 1.0] normalised range.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.on_click_callback = on_click_callback

        self.center_x = frame_width / 2.0
        self.center_y = frame_height / 2.0

        # EMA low-pass filter for velocity commands.
        # alpha=0.08 at 60fps gives a smoothing window of ~13 frames (~217ms),
        # matching the Nano's alpha=0.15 at 20fps (~350ms) in real-time terms.
        self._filtered_vx = 0.0
        self._filtered_yaw_rate = 0.0
        self.filter_alpha = 0.08

        # Rate limiting: only send setpoints at setpoint_hz, not at camera FPS.
        # ArduPilot is healthy at 10-30 Hz; 60 Hz saturates UART/UDP buffers.
        self._setpoint_interval = 1.0 / max(setpoint_hz, 1)
        self._last_setpoint_t: float = 0.0

        self._running = False
        self.master = None

        if mavutil is not None:
            try:
                logger.info("Connecting MAVLink on %s ...", connection_string)
                self.master = mavutil.mavlink_connection(connection_string, baud=baud)
                self.master.target_system = 1
                self.master.target_component = 1
                logger.info("MAVLink connected. Targeting system 1, component 1.")

                self._running = True

                # --- Heartbeat thread (1 Hz) â€” ArduPilot safety-critical ---
                # ArduPilot GUIDED mode exits after ~3 s without a companion
                # computer heartbeat. This thread keeps the link alive.
                self._hb_thread = threading.Thread(
                    target=self._heartbeat_loop,
                    daemon=True,
                    name="mavlink-heartbeat",
                )
                self._hb_thread.start()
                logger.info("MAVLink heartbeat thread started (1 Hz).")

                # --- Receive thread (QGroundControl click-to-track) ---
                self._recv_thread = threading.Thread(
                    target=self._recv_loop,
                    daemon=True,
                    name="mavlink-recv",
                )
                self._recv_thread.start()

            except Exception as e:
                logger.error("Failed to connect MAVLink: %s", e)
        else:
            logger.warning("pymavlink not installed. Running in offline/simulation mode.")

    # ------------------------------------------------------------------
    # Background threads
    # ------------------------------------------------------------------

    def _heartbeat_loop(self) -> None:
        """
        Send a MAVLink HEARTBEAT at 1 Hz.

        ArduPilot monitors companion computer heartbeats and will:
          - Exit GUIDED mode after ~3 s without one (FS_GCS_ENABL parameter).
          - Log a "GCS heartbeat lost" event in the flight data log.

        MAV_TYPE_ONBOARD_CONTROLLER identifies us as a companion computer.
        MAV_AUTOPILOT_INVALID is correct for non-autopilot systems.
        """
        while self._running:
            try:
                self.master.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,  # base_mode
                    0,  # custom_mode
                    0,  # system_status (MAV_STATE_UNINIT)
                )
            except Exception as e:
                logger.debug("Heartbeat send error: %s", e)
            time.sleep(1.0)

    def _recv_loop(self) -> None:
        """
        Background thread to receive MAVLink messages from the GCS.

        Specifically listens for MAV_CMD_CAMERA_TRACK_POINT (command 2004).
        QGroundControl sends this when the operator clicks a point in the
        video stream. We forward the relative (x, y) coordinates to the
        TargetSelector which finds the nearest tracked bounding box and
        locks onto it â€” same effect as clicking the WebGCS browser page.

        Uses blocking=True with a 1.0 s timeout so the thread sleeps most
        of the time and wakes only on actual messages â€” zero CPU burn.
        """
        while self._running:
            try:
                msg = self.master.recv_match(
                    type="COMMAND_LONG", blocking=True, timeout=1.0
                )
                if msg is None:
                    continue

                if msg.command == 2004:  # MAV_CMD_CAMERA_TRACK_POINT
                    rel_x = float(msg.param1)  # 0.0 - 1.0 horizontal
                    rel_y = float(msg.param2)  # 0.0 - 1.0 vertical

                    logger.info(
                        "MAVLink target click received: (%.3f, %.3f)",
                        rel_x, rel_y
                    )
                    if self.on_click_callback:
                        self.on_click_callback(rel_x, rel_y)

                    # Acknowledge so QGC shows the command was accepted.
                    self.master.mav.command_ack_send(
                        msg.command,
                        mavutil.mavlink.MAV_RESULT_ACCEPTED,
                        0, 0,
                        msg.target_system,
                        msg.target_component,
                    )
            except Exception as e:
                logger.debug("MAVLink receive error: %s", e)

    # ------------------------------------------------------------------
    # Public control API
    # ------------------------------------------------------------------

    def update(self, target_cx: float, target_cy: float) -> None:
        """
        Calculate pixel error and send MAVLink velocity commands to centre the target.

        This is called every camera frame (60 Hz) but the actual MAVLink send
        is rate-limited to setpoint_hz (default 20 Hz). The EMA filter accumulates
        all 60 Hz samples so nothing is lost â€” the FC just gets the smooth result
        at a rate it can comfortably handle.
        """
        err_x = target_cx - self.center_x
        err_y = target_cy - self.center_y

        # --- Dead Zone ---
        # YOLOv8s at 640px input produces bounding boxes that jitter +-5-10px
        # (half the Nano's +-10-20px at 416px). The dead zone can be halved.
        DEAD_ZONE_PX = 20   # pixels on original 1280x720 frame (was 40 on Nano)

        if abs(err_x) < DEAD_ZONE_PX:
            err_x = 0.0
        if abs(err_y) < DEAD_ZONE_PX:
            err_y = 0.0

        # P-gains â€” slightly more aggressive than Nano because the 60fps
        # control loop corrects errors more frequently, preventing overshoot.
        kP_yaw = 0.5   # rad/s per normalised pixel error
        kP_fwd = 1.5   # m/s per normalised pixel error (was 1.2 on Nano)

        yaw_rate = (err_x / self.center_x) * kP_yaw
        vx = -(err_y / self.center_y) * kP_fwd

        # EMA low-pass filter accumulates at full 60 Hz,
        # but only sends at setpoint_hz via _send_velocity_setpoint's rate limiter.
        self._filtered_vx = self.filter_alpha * vx + (1.0 - self.filter_alpha) * self._filtered_vx
        self._filtered_yaw_rate = self.filter_alpha * yaw_rate + (1.0 - self.filter_alpha) * self._filtered_yaw_rate

        self._send_velocity_setpoint(self._filtered_vx, 0.0, 0.0, self._filtered_yaw_rate)

    def stop(self) -> None:
        """
        Send zero-velocity setpoint and reset EMA filter state.

        MUST be called when the followed target is lost or deselected.
        Without this, ArduPilot continues executing the last velocity command
        for up to 500ms (setpoint timeout), causing the drone to drift ~1m.

        Stop commands BYPASS the rate limiter to ensure immediate halt.
        """
        self._filtered_vx = 0.0
        self._filtered_yaw_rate = 0.0
        self._last_setpoint_t = 0.0  # bypass rate limit
        self._send_velocity_setpoint(0.0, 0.0, 0.0, 0.0)
        logger.info("Stop command sent â€” zero velocity.")

    def send_status_text(self, text: str, severity: int = 4) -> None:
        """
        Broadcast a plain-text status message to QGroundControl.

        Used to surface Orin health events (thermal warnings, camera loss) directly
        in the GCS so the pilot does not need to SSH into the board mid-flight.

        Parameters
        ----------
        text : str
            Message text. Truncated to 50 characters (MAVLink STATUSTEXT limit).
        severity : int
            MAVLink MAV_SEVERITY:
              0=EMERGENCY  1=ALERT    2=CRITICAL  3=ERROR
              4=WARNING    5=NOTICE   6=INFO      7=DEBUG
        """
        if self.master is None:
            return
        text = text[:50]
        try:
            self.master.mav.statustext_send(severity, text.encode("utf-8"))
            logger.debug("STATUSTEXT (sev=%d): %s", severity, text)
        except Exception as e:
            logger.debug("STATUSTEXT send error: %s", e)

    # ------------------------------------------------------------------
    # Internal: MAVLink send (rate-limited)
    # ------------------------------------------------------------------

    def _send_velocity_setpoint(
        self, vx: float, vy: float, vz: float, yaw_rate: float
    ) -> None:
        """
        Send SET_POSITION_TARGET_LOCAL_NED commanding velocity in body frame.
        Rate-limited to self._setpoint_interval. Stop commands (all zeros) bypass.
        """
        if self.master is None:
            return

        # Rate limit: drop this send if we sent one too recently.
        # All-zero stop commands are always sent immediately.
        now = time.monotonic()
        is_stop = (vx == 0.0 and vy == 0.0 and vz == 0.0 and yaw_rate == 0.0)
        if not is_stop and (now - self._last_setpoint_t) < self._setpoint_interval:
            return
        self._last_setpoint_t = now

        # Type mask: use velocity + yaw_rate; ignore position and acceleration.
        type_mask = (
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
            # YAW_RATE is intentionally NOT ignored.
        )

        # BODY_NED: forward/right/down relative to drone heading.
        coordinate_frame = mavutil.mavlink.MAV_FRAME_BODY_NED

        try:
            self.master.mav.set_position_target_local_ned_send(
                0,                          # time_boot_ms (not used)
                self.master.target_system,
                self.master.target_component,
                coordinate_frame,
                type_mask,
                0, 0, 0,                    # x, y, z positions (ignored)
                vx, vy, vz,                 # velocities in m/s
                0, 0, 0,                    # accelerations (ignored)
                0,                          # yaw (ignored)
                yaw_rate,                   # yaw_rate in rad/s
            )
        except Exception as e:
            logger.error("Error sending MAVLink velocity setpoint: %s", e)

