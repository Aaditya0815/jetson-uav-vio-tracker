"""
IDetector — the detection interface contract.

WHY THIS FILE EXISTS:
The team lead requires that the detection model can be swapped (e.g. stock
YOLOv8n → fine-tuned model → different architecture) without touching the
tracker, follow module, or main loop. This interface is what makes that
possible. Everything outside perception/detector/ only ever sees IDetector.

To swap the detection model:
  1. Build a new TensorRT engine from your new ONNX model (see tools/).
  2. Update config/settings.yaml: detector.model_path
  3. If the new model uses a completely different framework, create a new
     .py file implementing IDetector and update settings.yaml: detector.driver
  Nothing else in the system changes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

from perception.camera.interface import Frame


@dataclass
class Detection:
    """
    A single detected object in one frame.

    Attributes
    ----------
    bbox : Tuple[int, int, int, int]
        Bounding box as (x1, y1, x2, y2) pixel coordinates in the
        original frame (not the 640x640 model input). Top-left corner
        is (x1, y1), bottom-right is (x2, y2).
    confidence : float
        Model confidence score, 0.0–1.0. Detections below conf_threshold
        in settings.yaml are discarded before this object is created.
    class_id : int
        COCO class index (0 = person, 2 = car, etc.).
        Only IDs listed under detector.target_classes in settings.yaml
        will ever appear here — all others are filtered out.
    class_name : str
        Human-readable label corresponding to class_id (e.g. "person").
    """

    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


class IDetector(ABC):
    """
    Abstract interface every detector implementation must satisfy.

    The rest of the system (tracker, display, follow module) depends
    only on this interface. Concrete implementations live in the same
    folder (e.g. tensorrt_detector.py) and are never imported directly
    by code outside perception/detector/.
    """

    @abstractmethod
    def load(self) -> bool:
        """
        Load the model from disk and allocate GPU resources.

        Must be called once before detect(). Returns True on success.
        Logs a clear error and returns False if the model file is missing
        or GPU allocation fails — do not raise exceptions from here.
        """

    @abstractmethod
    def detect(self, frame: Frame) -> List[Detection]:
        """
        Run inference on one frame and return all matching detections.

        Only detections above conf_threshold AND in the target_classes
        list should be returned. The returned list may be empty.

        This method is called at the camera frame rate (~30 fps), so
        it must not allocate memory on each call — all buffers should
        be pre-allocated in load().
        """

    @abstractmethod
    def release(self) -> None:
        """
        Free GPU resources (CUDA buffers, engine, context).

        Safe to call even if load() was never called or failed.
        Must be called before the process exits.
        """

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if load() has succeeded and the model is ready."""
