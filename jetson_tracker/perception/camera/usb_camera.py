"""
USBCamera — GStreamer-backed USB webcam implementation of ICameraSource.

This is the concrete camera implementation for the Logitech 720p USB webcam
connected to the Jetson Nano J101 carrier board.

HARDWARE REQUIREMENT (do not skip this):
  The Seeed Studio J101 carrier board's USB-C ports are wired to USB 2.0 lines
  only (~280 Mbps max). A USB 3.0 camera plugged into Type-C will silently
  downgrade to USB 2.0 speeds, causing dropped frames.
  → The camera MUST be connected to the BLUE USB 3.0 Type-A port on the front.

HOW THE GSTREAMER PIPELINE WORKS:
  We use GStreamer (not raw OpenCV) because the Jetson Nano has a dedicated
  hardware JPEG decoder (NVDEC) inside the Maxwell GPU. This handles the
  MJPEG-to-raw decompression in silicon instead of burning CPU cycles.

  Pipeline stage by stage:
    v4l2src device=... io-mode=2
      → Read raw MJPEG bytes from the USB camera.
         io-mode=2 = memory-mapped I/O (avoids an extra kernel/userspace copy).

    image/jpeg, width=..., height=..., framerate=.../1
      → Tell GStreamer what format to expect from the camera.

    nvv4l2decoder mjpeg=1
      → Send the MJPEG stream to the hardware NVDEC block for decompression.
         This is the GPU-accelerated step. CPU usage: ~2-5% instead of ~40%.

    nvvidconv ! video/x-raw, format=I420
      → Convert the hardware buffer to I420 (planar YUV).
         IMPORTANT: we stop here before the NVMM memory path because of a
         known JetPack 4.6.x bug (see note below).

    videoconvert ! video/x-raw, format=BGR
      → CPU-side conversion from I420 to BGR.
         This is intentional. Direct nvvidconv→BGRx→NVMM is faster on paper,
         but a JetPack 4.6.x driver bug corrupts U/V chroma planes during
         MJPEG hardware decode, making every frame look desaturated or
         grayscale. The CPU copy here costs ~1ms at 1280×720 but gives
         correct colours. See: ARCHITECTURE.md § Known Bugs.

    appsink drop=1
      → Hand the BGR frame to Python. drop=1 means if the Python side is
         busy, old frames are dropped instead of queued — we always want
         the latest frame, not a stale one from 2 seconds ago.

FALLBACK:
  If the GStreamer pipeline fails to open (e.g. GStreamer not built into
  OpenCV on this machine), the code falls back to a plain cv2.VideoCapture
  direct V4L2 open. This gives correct output but uses CPU for JPEG decode.
  A warning is logged so the operator knows hardware acceleration is off.
"""

import time
import logging
from typing import Optional

import cv2

from .interface import ICameraSource, Frame

logger = logging.getLogger(__name__)


class USBCamera(ICameraSource):
    """
    USB webcam using GStreamer hardware-accelerated MJPEG capture.

    Instantiate with settings from config/settings.yaml:
        cam = USBCamera(device="/dev/video0", width=1280, height=720, fps=30)
        cam.open()
        frame = cam.read()   # returns Frame or None
        cam.release()
    """

    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ):
        """
        Parameters
        ----------
        device : str
            Linux video device path. Usually /dev/video0 for a single camera.
            Run `ls /dev/video*` on the Jetson to confirm.
        width, height : int
            Capture resolution. The Logitech webcam supports 1280×720 at 30 fps
            in MJPEG mode. Lower resolutions reduce decode time but also reduce
            detection range for distant targets.
        fps : int
            Target frame rate. GStreamer will request this from the camera;
            actual rate depends on USB bandwidth and lighting conditions.
        """
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id: int = 0
        self._using_gstreamer: bool = False

    # ------------------------------------------------------------------
    # ICameraSource implementation
    # ------------------------------------------------------------------

    def open(self) -> bool:
        """Try GStreamer pipeline first, fall back to plain V4L2 if it fails."""
        pipeline = self._build_gstreamer_pipeline()
        logger.info("Opening camera — trying GStreamer pipeline...")

        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            self._cap = cap
            self._using_gstreamer = True
            logger.info(
                "Camera ready (GStreamer hardware decode): %dx%d @ %d fps",
                self.width, self.height, self.fps,
            )
            return True

        logger.warning(
            "GStreamer pipeline failed to open. "
            "Falling back to direct V4L2 (CPU JPEG decode — higher CPU usage). "
            "If this is unexpected, check that OpenCV was built with GStreamer support: "
            "python3 -c \"import cv2; print(cv2.getBuildInformation())\" | grep -i gstreamer"
        )
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if cap.isOpened():
            self._cap = cap
            self._using_gstreamer = False
            logger.info("Camera ready (V4L2 fallback): %s", self.device)
            return True

        logger.error(
            "Failed to open camera at %s. "
            "Check: (1) camera is plugged into the BLUE USB 3.0 port, "
            "(2) device exists: ls /dev/video*, "
            "(3) no other process has the device open.",
            self.device,
        )
        return False

    def read(self) -> Optional[Frame]:
        """Read the next frame. Returns None on disconnect or if not open."""
        if self._cap is None or not self._cap.isOpened():
            return None

        ret, image = self._cap.read()
        if not ret or image is None:
            logger.warning(
                "Camera read() returned no data — camera may have disconnected. "
                "Call release(), then open() again to reconnect."
            )
            return None

        self._frame_id += 1
        return Frame(
            image=image,
            frame_id=self._frame_id,
            timestamp_sec=time.time(),
            width=image.shape[1],
            height=image.shape[0],
        )

    def release(self) -> None:
        """Release the camera. Safe to call even if open() was never called."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released.")

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_gstreamer_pipeline(self) -> str:
        """
        Construct the GStreamer pipeline string.

        Do not change this without reading the module docstring first —
        the specific order of stages and the CPU videoconvert step are
        intentional workarounds for a JetPack 4.6.x hardware bug.
        """
        return (
            f"v4l2src device={self.device} io-mode=2 ! "
            f"image/jpeg, width={self.width}, height={self.height}, "
            f"framerate={self.fps}/1 ! "
            f"nvv4l2decoder mjpeg=1 ! "
            f"nvvidconv ! video/x-raw, format=I420 ! "
            f"videoconvert ! video/x-raw, format=BGR ! "
            f"appsink drop=1"
        )

    @property
    def using_gstreamer(self) -> bool:
        """True if hardware-accelerated GStreamer pipeline is active."""
        return self._using_gstreamer
