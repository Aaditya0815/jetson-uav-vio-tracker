"""
MAVLink Controller for Target Tracking (Gremsy-style Integration)

This module handles communication with a flight controller via MAVLink.
It implements a simple Proportional (P) controller that takes pixel errors
(how far the followed target is from the center of the camera frame)
and outputs MAVLink commands to move the gimbal/drone to keep the target centered.
"""

import logging
import math
import threading
import time
from typing import Optional, Tuple, Callable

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
        on_click_callback: Optional[Callable[[float, float], None]] = None,
    ):
        """
        Initialize the MAVLink connection.
        If pymavlink is not installed, it runs in simulation mode.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.on_click_callback = on_click_callback
        
        self.center_x = frame_width / 2.0
        self.center_y = frame_height / 2.0
        
        # Exponential Moving Average (EMA) low-pass filter state
        self._filtered_vx = 0.0
        self._filtered_yaw_rate = 0.0
        self.filter_alpha = 0.15  # Smoothing factor — lower = smoother, less jitter-sensitive
        
        self.master = None
        if mavutil is not None:
            try:
                logger.info(f"Connecting MAVLink on {connection_string}...")
                self.master = mavutil.mavlink_connection(connection_string, baud=baud)
                self.master.target_system = 1
                self.master.target_component = 1
                logger.info("MAVLink ready (udpout). Sending setpoints to system 1.")
                
                # Start listener thread for incoming clicks
                self._running = True
                self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True, name="mavlink-recv")
                self._recv_thread.start()
            except Exception as e:
                logger.error(f"Failed to connect MAVLink: {e}")
        else:
            logger.warning("pymavlink not installed. Running in offline mode.")

    def _recv_loop(self):
        """
        Background thread to receive MAVLink messages from the GCS.
        Specifically listens for MAV_CMD_CAMERA_TRACK_POINT (2004).
        """
        while self._running:
            try:
                # blocking=True with timeout ensures the thread doesn't spin at 100% CPU
                msg = self.master.recv_match(type='COMMAND_LONG', blocking=True, timeout=1.0)
                if msg is None:
                    continue
                
                # MAV_CMD_CAMERA_TRACK_POINT
                if msg.command == 2004:
                    # param1: Point X (0.0 to 1.0)
                    # param2: Point Y (0.0 to 1.0)
                    rel_x = msg.param1
                    rel_y = msg.param2
                    
                    logger.info(f"Received MAVLink target click: ({rel_x:.3f}, {rel_y:.3f})")
                    if self.on_click_callback:
                        self.on_click_callback(rel_x, rel_y)
                    
                    # Acknowledge the command so QGC knows we received it
                    self.master.mav.command_ack_send(
                        msg.command,
                        mavutil.mavlink.MAV_RESULT_ACCEPTED,
                        0, 0, msg.target_system, msg.target_component
                    )
            except Exception as e:
                logger.debug(f"MAVLink receive error: {e}")


    def update(self, target_cx: float, target_cy: float) -> None:
        """
        Calculate pixel error and send MAVLink commands to center the target.
        """
        err_x = target_cx - self.center_x
        err_y = target_cy - self.center_y

        # --- Dead Zone ---
        # YOLOv8 at 416px input produces bounding boxes that jitter ±10-20px
        # even on a perfectly stationary target. Without a dead zone, every
        # frame of jitter generates a small but real velocity command, causing
        # the drone to continuously drift even when the target is "locked".
        #
        # If the error is within the dead zone, treat it as zero — the target
        # is "close enough to centre", don't move.
        #
        # Tune DEAD_ZONE_PX:
        #   Too small → drift returns (jitter bleeds through)
        #   Too large → drone stops correcting too early, target drifts off-center
        DEAD_ZONE_PX = 40   # pixels on original 1280×720 frame

        if abs(err_x) < DEAD_ZONE_PX:
            err_x = 0.0
        if abs(err_y) < DEAD_ZONE_PX:
            err_y = 0.0

        # P-gains
        kP_yaw = 0.5   # rad/s per normalized pixel error
        kP_fwd = 1.2   # m/s per normalized pixel error (reduced from 2.0 — less overshoot)

        yaw_rate = (err_x / self.center_x) * kP_yaw
        vx = -(err_y / self.center_y) * kP_fwd

        # EMA low-pass filter — alpha lowered to 0.15 for more smoothing.
        # At 0.35 (old value) the filter followed jitter closely; at 0.15
        # it averages over more frames, settling faster when error is zero.
        self._filtered_vx = self.filter_alpha * vx + (1.0 - self.filter_alpha) * self._filtered_vx
        self._filtered_yaw_rate = self.filter_alpha * yaw_rate + (1.0 - self.filter_alpha) * self._filtered_yaw_rate

        self._send_velocity_setpoint(self._filtered_vx, 0.0, 0.0, self._filtered_yaw_rate)

    def stop(self):
        """
        Send zero-velocity setpoint and reset EMA filter state.

        MUST be called when the followed target is lost or deselected.
        Without this, the flight controller continues executing the last
        velocity command for up to 500ms (ArduPilot's setpoint timeout),
        causing the drone to drift ~1m at typical tracking speeds.
        """
        self._filtered_vx = 0.0
        self._filtered_yaw_rate = 0.0
        self._send_velocity_setpoint(0.0, 0.0, 0.0, 0.0)
        logger.info("Stop command sent — zero velocity.")

    def _send_velocity_setpoint(self, vx: float, vy: float, vz: float, yaw_rate: float):
        """
        Sends SET_POSITION_TARGET_LOCAL_NED commanding velocity in the body frame.
        """
        if self.master is None:
            return

        # Type mask: ignore position, ignore acceleration, use velocity and yaw rate
        type_mask = (
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
            # Note: We do NOT ignore YAW_RATE
        )
        
        # Coordinate frame: BODY_NED (forward/right/down relative to drone)
        coordinate_frame = mavutil.mavlink.MAV_FRAME_BODY_NED

        try:
            self.master.mav.set_position_target_local_ned_send(
                0,                      # time_boot_ms (not used)
                self.master.target_system,
                self.master.target_component,
                coordinate_frame,
                type_mask,
                0, 0, 0,                # x, y, z positions (ignored)
                vx, vy, vz,             # x, y, z velocity in m/s
                0, 0, 0,                # x, y, z acceleration (ignored)
                0,                      # yaw (ignored)
                yaw_rate                # yaw_rate in rad/s
            )
        except Exception as e:
            logger.error(f"Error sending MAVLink command: {e}")
