"""
rtsp_streamer.py — RTSP camera stream server for the Orin Tracker.

Publishes the annotated tracker video as a proper RTSP stream that can be
consumed by VLC, QGroundControl, Mission Planner, ffplay, or any IP camera
client on the LAN.

Architecture
------------
  push_frame(bgr_ndarray)
        │
        ▼
  [appsrc] → videoconvert → [encoder] → rtph264pay → RTSP server
                                │
                   Orin: nvv4l2h264enc  (hardware, Ampere NVENC)
                   Fallback: x264enc   (software, for dev/testing off-board)

Usage (from main.py)
--------------------
  streamer = RTSPStreamer(port=8554, path="/live", width=1280, height=720, fps=60)
  streamer.start()
  ...
  streamer.push_frame(bgr_frame)   # same API as WebGCS.push_frame()
  ...
  streamer.stop()

Connect from LAN
----------------
  rtsp://<orin-ip>:8554/live

Prerequisites (Jetson JetPack 6.x / Ubuntu 22.04)
--------------------------------------------------
  sudo apt install python3-gst-1.0 gstreamer1.0-rtsp \\
                   gstreamer1.0-plugins-bad gstreamer1.0-plugins-good \\
                   gstreamer1.0-plugins-ugly
"""

import logging
import threading
import time
from typing import Optional

import numpy as np

logger = logging.getLogger("communication.rtsp_streamer")


# ---------------------------------------------------------------------------
# Encoder detection helper
# ---------------------------------------------------------------------------

def _has_gst_element(name: str) -> bool:
    """Return True if GStreamer knows about the named element/plugin."""
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        factory = Gst.ElementFactory.find(name)
        return factory is not None
    except Exception:
        return False


def _pick_encoder() -> tuple:
    """
    Choose the best available H.264 encoder and return (element_string, label).

    Priority:
      1. nvv4l2h264enc  — Jetson Orin hardware encoder (Ampere, JetPack 6.x)
      2. omxh264enc     — older Jetson OpenMAX encoder (JetPack 4.x fallback)
      3. x264enc        — CPU software fallback (dev machines / CI)

    NOTE on I420 removal:
      The Jetson Nano pipeline routed BGR → I420 (CPU) → nvvidconv → nvv4l2h264enc
      to work around a JetPack 4.6.x chroma corruption bug. That bug is fixed
      in JetPack 5.0+. On the Orin (JetPack 6.x) we go:
        BGR → nvvidconv (GPU colour convert to NV12) → nvv4l2h264enc
      This skips the CPU I420 step (≈1-2ms per frame saved at 60fps).
    """
    for name, pipeline_fragment, label in [
        (
            "nvv4l2h264enc",
            "videoconvert ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc maxperf-enable=1 bitrate=4000000 ! h264parse",
            "Orin HW (nvv4l2)",
        ),
        (
            "omxh264enc",
            "videoconvert ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! omxh264enc bitrate=4000000 ! h264parse",
            "Jetson HW (OMX)",
        ),
        (
            "x264enc",
            "videoconvert ! video/x-raw,format=I420 ! x264enc tune=zerolatency bitrate=2000 speed-preset=ultrafast ! h264parse",
            "SW x264",
        ),
    ]:
        if _has_gst_element(name):
            return pipeline_fragment, label
    return None, None


# ---------------------------------------------------------------------------
# RTSPStreamer
# ---------------------------------------------------------------------------

class RTSPStreamer:
    """
    RTSP video server that pushes OpenCV BGR frames into a GStreamer appsrc
    and serves them as an H.264 RTSP stream.

    Parameters
    ----------
    port : int
        TCP port for the RTSP server (default 8554).
    path : str
        RTSP mount path, must start with '/' (default '/live').
    width, height : int
        Frame dimensions — must match the frames you push.
    fps : int
        Nominal stream frame rate (default 60).
    """

    def __init__(
        self,
        port: int = 8554,
        path: str = "/live",
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
    ):
        self.port = port
        self.path = path if path.startswith("/") else f"/{path}"
        self.width = width
        self.height = height
        self.fps = fps

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()

        self._running = False
        self._push_thread: Optional[threading.Thread] = None
        self._loop_thread: Optional[threading.Thread] = None

        # These are set up in start()
        self._appsrc = None
        self._loop = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """
        Initialise GStreamer, build the RTSP server pipeline, and start the
        background GLib event loop + frame-push thread.

        Returns True on success, False if GStreamer / GstRtspServer is not
        available (e.g. missing apt packages).
        """
        try:
            import gi
            gi.require_version("Gst", "1.0")
            gi.require_version("GstRtspServer", "1.0")
            from gi.repository import Gst, GstRtspServer, GLib
        except (ImportError, ValueError) as exc:
            logger.error(
                "GStreamer Python bindings not found (%s). "
                "Install with: sudo apt install python3-gst-1.0 "
                "gstreamer1.0-rtsp gstreamer1.0-plugins-bad",
                exc,
            )
            return False

        Gst.init(None)

        encoder_str, encoder_label = _pick_encoder()
        if encoder_str is None:
            logger.error(
                "No H.264 encoder found (tried nvv4l2h264enc, omxh264enc, x264enc). "
                "Install gstreamer1.0-plugins-ugly or gstreamer1.0-plugins-bad."
            )
            return False

        logger.info("RTSP encoder selected: %s", encoder_label)

        # ---- Build the GStreamer pipeline inside the RTSP factory ----
        # We use a custom factory so we can keep a reference to the appsrc
        # element and push frames into it from Python.

        appsrc_caps = (
            f"video/x-raw,format=BGR,"
            f"width={self.width},height={self.height},"
            f"framerate={self.fps}/1"
        )

        pipeline_desc = (
            f"appsrc name=src is-live=true block=false format=time "
            f"caps=\"{appsrc_caps}\" "
            f"! {encoder_str} "
            f"! rtph264pay config-interval=1 pt=96 name=pay0"
        )

        logger.debug("RTSP pipeline: %s", pipeline_desc)

        # Build server
        server = GstRtspServer.RTSPServer()
        server.set_service(str(self.port))

        factory = GstRtspServer.RTSPMediaFactory()
        factory.set_launch(pipeline_desc)
        factory.set_shared(True)   # all clients share one pipeline

        mounts = server.get_mount_points()
        mounts.add_factory(self.path, factory)

        # We need the appsrc element after the pipeline is first built.
        # GstRtspServer builds it lazily on first client connect, so we
        # trigger it ourselves after attaching to the GLib loop.
        factory.connect("media-configure", self._on_media_configure)

        # Isolate the RTSP server in its own GLib context so it doesn't 
        # deadlock with OpenCV's GTK main context in the main thread.
        context = GLib.MainContext.new()
        server.attach(context)

        self._server = server  # keep a reference alive
        self._running = True

        # GLib main loop (drives the RTSP server event loop)
        self._loop = GLib.MainLoop(context)
        
        def _run_loop():
            try:
                self._loop.run()
            except KeyboardInterrupt:
                import _thread
                _thread.interrupt_main()

        self._loop_thread = threading.Thread(
            target=_run_loop, daemon=True, name="rtsp-glib-loop"
        )
        self._loop_thread.start()

        # Frame-push thread (feeds appsrc from the latest pushed frame)
        self._push_thread = threading.Thread(
            target=self._push_loop, daemon=True, name="rtsp-push"
        )
        self._push_thread.start()

        logger.info(
            "RTSP server started — stream at rtsp://<orin-ip>:%d%s",
            self.port, self.path,
        )
        return True

    def push_frame(self, frame: np.ndarray) -> None:
        """
        Store the latest BGR frame for the push thread to send into appsrc.
        This is intentionally non-blocking — same contract as WebGCS.push_frame().
        """
        with self._frame_lock:
            self._latest_frame = frame
        self._frame_event.set()

    def stop(self) -> None:
        """Shut down the RTSP server and background threads cleanly."""
        self._running = False
        self._frame_event.set()  # unblock push thread
        if self._loop is not None:
            self._loop.quit()
        if self._push_thread is not None:
            self._push_thread.join(timeout=2.0)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=2.0)
        logger.info("RTSP streamer stopped.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_media_configure(self, factory, media) -> None:
        """
        Called by GstRtspServer when the pipeline is first instantiated
        (i.e. when the first client connects). We grab the appsrc element here.
        """
        pipeline = media.get_element()
        self._appsrc = pipeline.get_by_name("src")
        if self._appsrc is None:
            logger.error("Could not find appsrc element named 'src' in RTSP pipeline.")
        else:
            logger.info("RTSP appsrc ready — clients can now connect.")

    def _push_loop(self) -> None:
        """
        Background thread: waits for new frames and pushes them into appsrc
        as GStreamer Buffers with monotonic timestamps.
        """
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except Exception:
            logger.error("GStreamer not available in push thread.")
            return

        pts = 0
        frame_duration_ns = int(1e9 / self.fps)

        while self._running:
            # Wait for a new frame (with a 1 s timeout to re-check _running)
            triggered = self._frame_event.wait(timeout=1.0)
            self._frame_event.clear()

            if not triggered or not self._running:
                continue

            if self._appsrc is None:
                # No client has connected yet — nothing to push into
                continue

            with self._frame_lock:
                frame = self._latest_frame

            if frame is None:
                continue

            # Convert the BGR ndarray to a flat bytes object
            if not frame.flags["C_CONTIGUOUS"]:
                frame = np.ascontiguousarray(frame)
            data = frame.tobytes()

            # Wrap in a GStreamer Buffer and stamp it
            buf = Gst.Buffer.new_wrapped(data)
            buf.pts = pts
            buf.duration = frame_duration_ns
            pts += frame_duration_ns

            ret = self._appsrc.emit("push-buffer", buf)
            if ret != Gst.FlowReturn.OK:
                if ret == Gst.FlowReturn.FLUSHING:
                    # Pipeline is stopped or client disconnected
                    pass
                else:
                    logger.warning("appsrc push-buffer returned: %s", ret)
