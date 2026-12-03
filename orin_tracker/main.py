"""
main.py — Entry point for the drone perception + tracking + follow pipeline.

This file wires all components together and runs the main loop:
  Camera → Detect → Track → Display → (User selects target) → Follow FC

INTERACTIVE TARGET SELECTION:
  When a display window is open (not SSH headless), click on any
  bounding box to "lock onto" that track. The selected track is
  highlighted in a different colour and its ID is shown in the top bar.
  Click elsewhere (outside all boxes) to deselect and stop following.
  Press 'q' or Esc to quit cleanly.

HEADLESS MODE (SSH without display):
  The pipeline still runs — detections and tracking happen — but no
  window opens and target selection is not available. Follow commands
  would still be sent if a target was pre-selected (future: CLI flag).

Usage:
  python3 main.py                    # uses config/settings.yaml
  python3 main.py --headless         # force headless even if display exists
  python3 main.py --no-follow        # run without sending FC commands
"""

import argparse
import logging
import os
import signal
import sys
import time
from typing import List, Optional

import cv2
import yaml

# ---------------------------------------------------------------------------
# SIGINT restore — must happen before any GStreamer/GLib/PyGObject import.
#
# Both GStreamer and PyGObject install C-level handlers that intercept
# SIGINT (Ctrl+C) and prevent KeyboardInterrupt from reaching Python.
# Restoring the default handler here ensures Ctrl+C always works, whether
# we are running headless with RTSP or with a local display window.
# ---------------------------------------------------------------------------
signal.signal(signal.SIGINT, signal.default_int_handler)

from perception.camera.usb_camera import USBCamera
from perception.camera.threaded_camera import ThreadedCamera
from perception.detector.tensorrt_detector import TensorRTDetector
from perception.tracker.sort_tracker import SORTTracker
from perception.tracker.interface import Track, TrackState
from control.mavlink_controller import DroneFollowController

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Interactive target selector (mouse callback state)
# ---------------------------------------------------------------------------

class TargetSelector:
    """
    Manages the "which track is the drone following" state.

    The user clicks on a bounding box in the display window.
    This class captures that click, matches it to a track, and stores
    the followed track_id. The follow module reads followed_track_id
    to know what to send setpoints toward.

    Using a class (rather than a global variable) keeps the state
    encapsulated and makes it testable.
    """

    def __init__(self, frame_width: int = 1280, frame_height: int = 720, on_follow_change=None):
        self.followed_track_id: Optional[int] = None
        self._current_tracks: List[Track] = []
        # Callback to notify the tracker when the followed ID changes.
        # This wires TargetSelector → SORTTracker.set_followed_id().
        self._on_follow_change_cb = on_follow_change or (lambda x: None)
        
        # Display is resized to 640x360 in cv2.imshow(). We must scale clicks back up.
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.scale_x = frame_width / 640.0
        self.scale_y = frame_height / 360.0

    def set_tracks(self, tracks: List[Track]) -> None:
        """Called each frame with the latest confirmed tracks."""
        self._current_tracks = tracks

    def on_mouse(self, event, x: int, y: int, flags, param) -> None:
        """
        OpenCV mouse callback. Registered via cv2.setMouseCallback().
        Called automatically when the user interacts with the display window.
        """
        if event == cv2.EVENT_MOUSEMOVE:
            # Keep event queue alive on X11
            return
            
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Scale mouse coordinates from the 640x360 display back to original frame size
        orig_x = int(x * self.scale_x)
        orig_y = int(y * self.scale_y)
        self._process_click_at(orig_x, orig_y)

    def on_web_click(self, rel_x: float, rel_y: float) -> None:
        """Called by the WebGCS server when a user clicks the video in their browser."""
        orig_x = int(rel_x * self.frame_width)
        orig_y = int(rel_y * self.frame_height)
        logger.info("Web click received: rel=(%.3f, %.3f) -> pixel=(%d, %d)", rel_x, rel_y, orig_x, orig_y)
        self._process_click_at(orig_x, orig_y)

    def _process_click_at(self, orig_x: int, orig_y: int) -> None:
        logger.info("Processing click at (%d, %d). Current active tracks: %d", orig_x, orig_y, len(self._current_tracks))
        
        inside_hits = []
        fallback_hits = []
        EXPAND_PX = 8   # forgiveness margin for border clicks
        FALLBACK_RADIUS = self.frame_width * 0.08   # 8% of frame width fallback
        
        for track in self._current_tracks:
            if track.state not in (TrackState.CONFIRMED, TrackState.LOST):
                continue
                
            cx, cy = track.center
            dist = ((orig_x - cx) ** 2 + (orig_y - cy) ** 2) ** 0.5
            x1, y1, x2, y2 = track.bbox
            
            if (x1 - EXPAND_PX) <= orig_x <= (x2 + EXPAND_PX) and \
               (y1 - EXPAND_PX) <= orig_y <= (y2 + EXPAND_PX):
                inside_hits.append((dist, track))
            elif dist < FALLBACK_RADIUS:
                fallback_hits.append((dist, track))
                
        # Phase 1 & 2: Prefer tracks where click is actually inside the box
        if inside_hits:
            inside_hits.sort(key=lambda item: item[0])
            best_track = inside_hits[0][1]
            logger.info("Hit-test: click inside %d box(es).", len(inside_hits))
        # Phase 3: Fallback for near-miss edge clicks
        elif fallback_hits:
            fallback_hits.sort(key=lambda item: item[0])
            best_track = fallback_hits[0][1]
            logger.info("Hit-test: near-miss fallback. %d candidates.", len(fallback_hits))
        else:
            best_track = None

        if best_track is not None:
            if self.followed_track_id != best_track.track_id:
                self.followed_track_id = best_track.track_id
                logger.info(
                    "Target locked: track #%d (%s) at bbox %s",
                    best_track.track_id, best_track.class_name,
                    best_track.bbox
                )
                self._on_follow_change_cb(self.followed_track_id)
            return

        # Click landed outside all boxes → deselect.
        if self.followed_track_id is not None:
            self.followed_track_id = None
            logger.info("Target deselected (clicked outside all tracks).")
            self._on_follow_change_cb(None)

    def get_followed(self, tracks: List[Track]) -> Optional[Track]:
        """Return the currently followed Track object, or None if not found."""
        if self.followed_track_id is None:
            return None
        for track in tracks:
            if track.track_id == self.followed_track_id:
                return track
        # The track we were following has been deleted — auto-deselect.
        self.followed_track_id = None
        self._on_follow_change_cb(None)  # Sync the tracker's followed_id too
        logger.info("Followed track lost — deselecting.")
        return None


# ---------------------------------------------------------------------------
# Display rendering
# ---------------------------------------------------------------------------

# Colour palette for track bounding boxes — cycles through 20 distinct colours.
# Selected (followed) track always draws in bright yellow.
_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]
_SELECTED_COLOUR = (0, 255, 255)    # bright cyan for the followed track
_LOST_COLOUR     = (100, 100, 100)  # grey for lost tracks


def draw_tracks(
    image: "cv2.Mat",
    tracks: List[Track],
    followed_id: Optional[int],
    fps: float,
    det_ms: float,
    trk_ms: float,
) -> None:
    """
    Render bounding boxes, labels, and HUD onto the display image (in-place).

    Each track gets a colour from the palette (consistent per track_id).
    The followed track is drawn in cyan with a thicker border.
    Lost tracks (Kalman-only, no detection) are drawn in grey.
    """
    for track in tracks:
        x1, y1, x2, y2, = track.bbox
        is_followed = (track.track_id == followed_id)

        if track.state == TrackState.LOST:
            if not is_followed:
                # Selective tracking visual effect: non-followed targets
                # vanish immediately when occluded. Only the followed
                # target gets the "memory" (grey box) treatment.
                continue
            colour = _LOST_COLOUR
            thickness = 1
        elif is_followed:
            colour = _SELECTED_COLOUR
            thickness = 3
        else:
            colour = (50, 205, 50)  # Generic LimeGreen for all unselected targets
            thickness = 1

        # Bounding box.
        cv2.rectangle(image, (x1, y1,), (x2, y2), colour, thickness)

        # Full telemetry ONLY for the followed target.
        if is_followed:
            # Velocity vector arrow.
            vx, vy = track.velocity
            speed = (vx ** 2 + vy ** 2) ** 0.5
            if speed > 2.0:
                cx, cy = track.center
                arrow_scale = 5.0   # pixels-per-frame → arrow-pixel length
                end_x = int(cx + vx * arrow_scale)
                end_y = int(cy + vy * arrow_scale)
                cv2.arrowedLine(
                    image, (cx, cy), (end_x, end_y),
                    colour, 2, tipLength=0.3,
                )

            # Label: "★ person #7  0.91"
            label = f"\u2605 {track.class_name} #{track.track_id}  {track.confidence:.2f}"
            label_y = max(y1 - 8, 18)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(image, (x1, label_y - th - 4), (x1 + tw + 4, label_y + 2), (0, 0, 0), -1)
            cv2.putText(image, label, (x1 + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        else:
            # Basic YOLO label for non-targets: "person"
            label = track.class_name
            label_y = max(y1 - 6, 15)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(image, (x1, label_y - th - 2), (x1 + tw + 2, label_y + 2), (0, 0, 0), -1)
            cv2.putText(image, label, (x1 + 1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)

    # HUD top bar.
    hud = f"FPS {fps:5.1f}  |  Det {det_ms:5.1f}ms  |  Trk {trk_ms:4.1f}ms  |  Tracks: {len(tracks)}"
    if followed_id is not None:
        hud += f"  |  FOLLOWING #{followed_id}"
    else:
        hud += "  |  Click a box to follow"

    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(image, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)


# ---------------------------------------------------------------------------
# Main pipeline loop
# ---------------------------------------------------------------------------

def run(cfg: dict, headless: bool, no_follow: bool) -> int:
    project_root = os.path.dirname(os.path.abspath(__file__))

    # --- Camera ---
    # ThreadedCamera wraps the base camera and runs frame capture in a background
    # daemon thread to overlap capture with inference.
    cam_cfg = cfg["camera"]
    driver = cam_cfg.get("driver", "usb")
    
    if driver == "ip":
        logger.error(
            "IP camera driver is not available. "
            "Use driver: usb in config/settings.yaml."
        )
        return 1
    else:
        from perception.camera.usb_camera import USBCamera
        _base_camera = USBCamera(
            device=cam_cfg["device"],
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
        )
        
    camera = ThreadedCamera(_base_camera)
    if not camera.open():
        logger.error("Could not open camera. Aborting.")
        return 1

    # --- Detector ---
    det_cfg = cfg["detector"]
    engine_path = os.path.join(project_root, det_cfg["model_path"])
    if not os.path.exists(engine_path):
        logger.error(
            "TensorRT engine not found at %s. "
            "Build it with: python3 tools/build_engine.py", engine_path
        )
        camera.release()
        return 1

    detector = TensorRTDetector(
        engine_path=engine_path,
        input_size=det_cfg["input_size"],
        conf_threshold=det_cfg["conf_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        target_classes=det_cfg["target_classes"],
    )
    if not detector.load():
        logger.error("Detector failed to load. Aborting.")
        camera.release()
        return 1

    # --- Tracker ---
    trk_cfg = cfg["tracker"]
    tracker = SORTTracker(
        max_age=trk_cfg["max_age"],
        min_hits=trk_cfg["min_hits"],
        iou_threshold=trk_cfg["iou_threshold"],
        frame_width=cam_cfg["width"],
        frame_height=cam_cfg["height"],
    )

    # --- Follow output ---
    follow_output = None
    follow_cfg = cfg.get("follow", {})
    if not no_follow:
        try:
            # Default to the Ubuntu 22 SITL IP if not provided
            conn_str = follow_cfg.get("connection_string", "udpout:127.0.0.1:14550")
            baud = follow_cfg.get("baud_rate", 115200)
            
            follow_output = DroneFollowController(
                connection_string=conn_str,
                baud=baud,
                frame_width=cam_cfg["width"],
                frame_height=cam_cfg["height"],
                setpoint_hz=follow_cfg.get("setpoint_hz", 20),
            )
            logger.info(f"Drone follow controller initialized on {conn_str}")
        except Exception as e:
            logger.error(f"Failed to initialize DroneFollowController: {e}")
            follow_output = None
    else:
        logger.info(
            "Follow output disabled via --no-follow. "
            "Target selection is active but no FC commands will be sent."
        )

    # --- Display & Web GCS ---
    has_display = bool(os.environ.get("DISPLAY")) and not headless
    selector = TargetSelector(
        frame_width=cam_cfg["width"],
        frame_height=cam_cfg["height"],
        on_follow_change=tracker.set_followed_id
    )
    # Wire MAVLink incoming clicks → target selector.
    # When a QGC operator clicks the RTSP stream, DroneFollowController
    # receives MAV_CMD_CAMERA_TRACK_POINT (2004) and calls this callback,
    # which locks onto the nearest track — same as a browser click.
    if follow_output is not None:
        follow_output.on_click_callback = selector.on_web_click

    window_name = "orin_tracker — click a box to follow | q to quit"

    if has_display:
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, selector.on_mouse)
        logger.info("Display window open. Click a bounding box to lock target.")
    else:
        logger.info("Headless mode — local display disabled.")
        
    web_gcs = None
    gcs_cfg = cfg.get("gcs", {"enabled": True, "port": 5000})
    if gcs_cfg.get("enabled", True):
        from communication.web_gcs import WebGCS
        web_gcs = WebGCS(
            port=gcs_cfg.get("port", 5000),
            on_click_callback=selector.on_web_click
        )
        web_gcs.start()

    rtsp_streamer = None
    rtsp_cfg = cfg.get("rtsp", {})
    if rtsp_cfg.get("enabled", False):
        from communication.rtsp_streamer import RTSPStreamer
        rtsp_streamer = RTSPStreamer(
            port=rtsp_cfg.get("port", 8554),
            path=rtsp_cfg.get("path", "/live"),
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg.get("fps", 20),
        )
        ok = rtsp_streamer.start()
        if not ok:
            logger.warning("RTSP streamer failed to start — continuing without RTSP.")
            rtsp_streamer = None

    # --- Thermal protection (effectively disabled for Orin with active fan) ---
    # The Orin Nano Super dev kit includes an active cooling fan, so sustained
    # GPU inference does not overheat the SoC under normal conditions.
    # We keep the frame-skip mechanism as a safety net but raise thresholds
    # high enough that it never triggers during normal operation.
    # NOTE: thermal zone numbering differs between Nano and Orin.
    # On JetPack 6.x (Orin), zone0 is typically the CPU cluster;
    # zone1 is the GPU/SoC — which is what we care about.
    THERMAL_PATH = "/sys/devices/virtual/thermal/thermal_zone1/temp"
    THERMAL_WARM_C = 90     # start skipping every 2nd frame (safety only)
    THERMAL_HOT_C  = 95     # start skipping every 3rd frame (safety only)
    thermal_skip = 1        # 1 = run every frame (default on Orin)
    thermal_check_interval = 30  # check every N frames

    def _read_temp_c():
        """Read SoC temperature in Celsius. Returns 0 if sysfs not available."""
        try:
            with open(THERMAL_PATH) as f:
                return int(f.read().strip()) / 1000.0
        except (IOError, ValueError):
            return 0.0

    # --- Main loop ---
    frame_count = 0
    fps_smooth = 0.0
    t_last = time.monotonic()
    _prev_followed = None   # tracks target-loss transition for stop command

    logger.info("Pipeline running.")

    try:
        while True:
            # -- Capture --
            frame = camera.read()
            if frame is None:
                logger.warning("Camera read returned None — possible disconnect.")
                time.sleep(0.1)
                continue

            # -- Thermal check (update skip rate) --
            if frame_count % thermal_check_interval == 0:
                temp_c = _read_temp_c()
                if temp_c > 0:  # sysfs is available (i.e., running on Orin)
                    old_skip = thermal_skip
                    if temp_c >= THERMAL_HOT_C:
                        thermal_skip = 3
                    elif temp_c >= THERMAL_WARM_C:
                        thermal_skip = 2
                    else:
                        thermal_skip = 1
                    if thermal_skip != old_skip:
                        msg = (
                            f"Orin {temp_c:.0f}C — skip 1/{thermal_skip} "
                            "(check airflow)"
                        )
                        logger.info(
                            "Thermal %.1f\u00b0C \u2014 inference skip set to 1/%d "
                            "(Orin active fan running; check airflow if this persists).",
                            temp_c, thermal_skip,
                        )
                        if follow_output is not None:
                            follow_output.send_status_text(msg, severity=4)

            # -- Detect + Track --
            # On inference frames: run GPU detector + full SORT pipeline.
            # On thermally-skipped frames: run predict_only() — Kalman
            # positions advance smoothly but frames_since_update does NOT
            # increment, so tracks never go LOST due to deliberate GPU skipping.
            t0 = time.monotonic()
            if thermal_skip <= 1 or frame_count % thermal_skip == 0:
                detections = detector.detect(frame)
                det_ms = (time.monotonic() - t0) * 1000.0
                t1 = time.monotonic()
                tracks = tracker.update(detections, frame.frame_id, frame.timestamp_sec, frame.image)
                trk_ms = (time.monotonic() - t1) * 1000.0
            else:
                # Skipped frame: just extrapolate positions, no aging.
                detections = []
                det_ms = 0.0
                t1 = time.monotonic()
                tracks = tracker.predict_only()
                trk_ms = (time.monotonic() - t1) * 1000.0

            # -- Update selector with latest tracks --
            selector.set_tracks(tracks)
            followed = selector.get_followed(tracks)

            # -- Follow output --
            if follow_output is not None:
                if followed is not None:
                    # Send the center of the followed target to the PID loop
                    fcx, fcy = followed.center
                    follow_output.update(fcx, fcy)
                elif _prev_followed is not None:
                    # Target just lost or deselected → immediate stop
                    follow_output.stop()
            _prev_followed = followed

            frame_count += 1

            # -- Logging (every 60 frames) --
            if frame_count % 60 == 0:
                confirmed = [t for t in tracks if t.state == TrackState.CONFIRMED]
                follow_str = (
                    f"following #{followed.track_id} ({followed.class_name})"
                    if followed else "no target"
                )
                logger.info(
                    "Frame %d | FPS %.1f | Det %.1fms | Trk %.1fms | "
                    "Tracks: %d | %s",
                    frame_count, fps_smooth, det_ms, trk_ms,
                    len(confirmed), follow_str,
                )

            # -- Display + FPS cap --
            # The Orin can sustain 60+ FPS through the full pipeline.
            # TARGET_FPS caps the main loop to match the camera frame rate.
            TARGET_FPS = 60
            _target_loop_s = 1.0 / TARGET_FPS

            if has_display or web_gcs is not None or rtsp_streamer is not None:
                # Safe to draw in-place: ThreadedCamera creates new frame
                # objects each read() — this frame is never reused.
                display = frame.image
                draw_tracks(
                    display, tracks, selector.followed_track_id,
                    fps_smooth, det_ms, trk_ms,
                )

                if web_gcs is not None:
                    web_gcs.push_frame(display)

                if rtsp_streamer is not None:
                    rtsp_streamer.push_frame(display)

            if has_display:
                display_small = cv2.resize(display, (640, 360))
                cv2.imshow(window_name, display_small)

                # Compute remaining budget and wait exactly that long.
                # waitKey handles X11 event processing during the wait,
                # so we get input handling + rate limiting for free.
                # Use a minimum of 5ms to avoid starving mouse events at high FPS.
                elapsed_s = time.monotonic() - t_last
                remaining_ms = max(5, int((_target_loop_s - elapsed_s) * 1000))
                key = cv2.waitKey(remaining_ms) & 0xFF
                if key in (ord("q"), 27):  # q or Esc
                    break
            else:
                # Headless / WebGCS only: enforce FPS cap with plain sleep.
                elapsed_s = time.monotonic() - t_last
                if elapsed_s < _target_loop_s:
                    time.sleep(_target_loop_s - elapsed_s)

            # FPS measurement at END of loop (after cap) so the measurement
            # captures the true real-world loop time, not just inference time.
            t_now = time.monotonic()
            instant_fps = 1.0 / max(t_now - t_last, 1e-6)
            fps_smooth = 0.9 * fps_smooth + 0.1 * instant_fps
            t_last = t_now

    except KeyboardInterrupt:
        logger.info("Ctrl+C received — shutting down.")

    finally:
        logger.info("Releasing resources...")
        if web_gcs:
            web_gcs.stop()
        if rtsp_streamer:
            rtsp_streamer.stop()
        detector.release()
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Done. %d frames processed.", frame_count)

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drone perception + tracking + follow pipeline."
    )
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config", "settings.yaml"),
        help="Path to settings.yaml (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Force headless mode even if a display is available.",
    )
    parser.add_argument(
        "--no-follow",
        action="store_true",
        help="Run without sending any commands to the flight controller.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    sys.exit(run(cfg, headless=args.headless, no_follow=args.no_follow))
