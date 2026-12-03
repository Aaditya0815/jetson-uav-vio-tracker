"""
ICameraSource — the camera interface contract.

WHY THIS FILE EXISTS (required reading before touching it):
The team lead has stated that hardware components must be swappable
without changing anything else in the system. This interface is what
makes that possible for the camera. The rest of the system (detector,
tracker, follow module) only ever sees an ICameraSource — they have
no idea whether the actual hardware is a USB webcam, a MIPI CSI-2
sensor, or an RTSP network stream.

To add a new camera type:
  1. Create a new .py file in perception/camera/
  2. Implement ICameraSource (all four methods)
  3. Update config/settings.yaml camera.driver key
  That is the ONLY change needed anywhere in the codebase.

See ARCHITECTURE.md for the full picture.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    """
    A single captured video frame plus the metadata that travels with it.

    Attributes
    ----------
    image : np.ndarray
        The pixel data, shape (H, W, 3), colour order BGR, dtype uint8.
        BGR (not RGB) because OpenCV — and therefore TensorRT preprocessing
        here — uses BGR by convention.
    frame_id : int
        Monotonically increasing counter, starts at 1. Lets the tracker
        correlate detections across calls without relying on wall-clock time.
    timestamp_sec : float
        time.time() at the moment the frame was captured. Used for velocity
        estimates in the tracker and for CSV log timestamps.
    width : int
        Pixel width of the image. Stored explicitly so callers don't have
        to inspect image.shape every time.
    height : int
        Pixel height of the image.
    """

    image: np.ndarray
    frame_id: int
    timestamp_sec: float
    width: int
    height: int


class ICameraSource(ABC):
    """
    Abstract interface that every camera implementation must satisfy.

    The four methods below are the complete contract. Nothing outside
    perception/camera/ should import a concrete camera class directly —
    always depend on this interface so the hardware can be swapped freely.
    """

    @abstractmethod
    def open(self) -> bool:
        """
        Open the camera and start the capture pipeline.

        Returns True if the camera is ready to read frames, False otherwise.
        Implementations should log a clear error message when returning False
        so the operator knows what went wrong.
        """

    @abstractmethod
    def read(self) -> "Frame | None":
        """
        Return the next frame from the camera.

        Returns None if the camera has disconnected or is not open yet.
        Callers must handle None — it is not an exception, it is a normal
        signal that the hardware needs attention (e.g. reconnect logic).
        """

    @abstractmethod
    def release(self) -> None:
        """
        Release all camera resources (device handle, GStreamer pipeline, etc.).

        Must be safe to call even if open() was never called or failed.
        Always call this before the process exits to avoid device lock-up.
        """

    @abstractmethod
    def is_open(self) -> bool:
        """
        Return True if the camera is currently open and streaming.

        Use this to check health without triggering a read — useful for
        the recovery loop in main.py when the camera disconnects mid-run.
        """
