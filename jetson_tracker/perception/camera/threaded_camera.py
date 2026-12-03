"""
threaded_camera.py — Background-thread wrapper for any ICameraSource.

WHY THIS EXISTS:
Without threading, the main pipeline loop is serial:
  [wait 33ms for camera] → [run inference 39ms] → repeat = 72ms = 13.7 FPS

With threading, camera capture runs continuously in the background:
  [inference 39ms] overlaps with [camera capturing 33ms]
  → pipeline limited by max(33, 39) = 39ms = ~25 FPS

This is the classic producer-consumer pattern. One thread (the camera thread)
continuously produces frames. One thread (the main loop) consumes them.

KEY DESIGN CHOICE — queue size of 1:
  We use a queue that holds exactly 1 frame. If the main loop is slower than
  the camera (which it is — 39ms vs 33ms), old frames are dropped. We always
  process the LATEST frame, not a stale one from 3 frames ago.

  This is the correct choice for a real-time tracking system. A drone acting
  on a 3-frame-old position will over-correct. "Latest frame only" keeps the
  control loop responding to present reality.

  This would be wrong for video recording (where you want all frames).
  It is right for real-time perception.

USAGE:
  # Wrap any ICameraSource with threading:
  base_cam = USBCamera(device="/dev/video0", ...)
  cam = ThreadedCamera(base_cam)
  cam.open()                    # starts background thread
  frame = cam.read()            # non-blocking — returns latest or None
  cam.release()                 # stops thread cleanly

  ThreadedCamera implements ICameraSource, so it can be used anywhere
  a plain camera is used — no other code changes.
"""

import logging
import queue
import threading
from typing import Optional

from perception.camera.interface import ICameraSource, Frame

logger = logging.getLogger(__name__)


class ThreadedCamera(ICameraSource):
    """
    Wraps any ICameraSource and runs frame capture in a daemon thread.

    The background thread continuously calls source.read() and puts
    frames into a queue of size 1 (always overwriting with the latest).
    The main thread calls read() and gets the latest frame instantly
    without waiting for the camera's hardware exposure cycle.
    """

    def __init__(self, source: ICameraSource):
        """
        Parameters
        ----------
        source : ICameraSource
            Any concrete camera implementation (USBCamera, CSICamera, etc.).
            This object is owned by ThreadedCamera after passing in.
        """
        self._source = source
        # Queue of size 1: drop old frames, keep only the latest.
        # This is intentional — see module docstring.
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._opened: bool = False

    # ------------------------------------------------------------------
    # ICameraSource implementation
    # ------------------------------------------------------------------

    def open(self) -> bool:
        """Open the underlying camera and start the capture thread."""
        if not self._source.open():
            logger.error("ThreadedCamera: underlying source failed to open.")
            return False

        self._running = True
        # daemon=True: thread dies automatically when the main process exits,
        # even if release() was not called explicitly (e.g. on crash).
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        self._opened = True
        logger.info("ThreadedCamera: capture thread started.")
        return True

    def read(self) -> Optional[Frame]:
        """
        Return the latest captured frame without blocking for camera timing.

        Returns None only if no frame has arrived yet (first few ms after open).
        At steady state this should always return a frame immediately.
        """
        try:
            return self._queue.get(timeout=0.1)
        except queue.Empty:
            return None

    def release(self) -> None:
        """Stop the capture thread and release the underlying camera."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                logger.warning("ThreadedCamera: capture thread did not stop cleanly.")
        self._source.release()
        self._opened = False
        logger.info("ThreadedCamera: released.")

    def is_open(self) -> bool:
        return self._opened and self._source.is_open()

    # ------------------------------------------------------------------
    # Background capture loop
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """
        Runs in a daemon thread. Continuously calls source.read() and
        keeps only the latest frame in the queue.

        When the queue is full (main loop is slower than camera), the
        old frame is discarded before inserting the new one.
        """
        while self._running:
            frame = self._source.read()

            if frame is None:
                # Camera returned None — brief disconnection or warmup.
                # Don't spin-wait at 100% CPU; small sleep and retry.
                import time
                time.sleep(0.005)
                continue

            # Drop the old frame if it hasn't been consumed yet.
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass   # rare race condition — harmless

            self._queue.put_nowait(frame)
