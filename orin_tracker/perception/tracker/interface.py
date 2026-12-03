"""
ITracker — the tracking interface contract.

WHY THIS FILE EXISTS:
The team lead requires that the tracking algorithm can be swapped without
touching the follow module, display logic, or main loop. This interface
makes that possible. If the team later wants to upgrade from SORT to
ByteTrack or DeepSORT (which adds Re-ID appearance features), they write
a new file, implement ITracker, and update settings.yaml. Nothing else changes.

To add a new tracker:
  1. Create perception/tracker/bytetrack.py (or similar)
  2. Implement ITracker
  3. Update config/settings.yaml: tracker.driver
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from perception.detector.interface import Detection


class TrackState(Enum):
    """
    Lifecycle state of a tracked object.

    TENTATIVE  — just created, only seen in 1–2 frames. Not shown on display,
                 not sent to the follow module. We wait for more evidence
                 before committing to this being a real object.
    CONFIRMED  — seen consistently for min_hits frames. Shown on display,
                 eligible to be selected as the follow target.
    LOST       — was confirmed, but the detector didn't find it this frame.
                 The Kalman filter keeps predicting its position. If it comes
                 back within max_age frames it picks up the same track_id.
    DELETED    — lost for too long (> max_age frames). Removed from memory.
    """
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4


@dataclass
class Track:
    """
    A single tracked object across frames.

    Attributes
    ----------
    track_id : int
        Persistent identifier. Stays the same across frames as long as the
        tracker can match this object to incoming detections.
    bbox : Tuple[int, int, int, int]
        Current bounding box (x1, y1, x2, y2) in frame pixel coordinates.
        This is the Kalman filter's best estimate — it may differ slightly
        from the raw detection bbox.
    center : Tuple[int, int]
        (cx, cy) pixel center of the bbox. Convenient for distance calculations
        in the follow module.
    velocity : Tuple[float, float]
        (vx, vy) estimated velocity in pixels/frame from the Kalman filter.
        Positive vx = moving right. Positive vy = moving down.
    class_id : int
        COCO class ID from the detection that created/updated this track.
    class_name : str
        Human-readable label (e.g. "person", "car").
    confidence : float
        Detector confidence at last update. 0.0 if in LOST state.
    state : TrackState
        Current lifecycle state. Only CONFIRMED tracks should be followed.
    age : int
        Total frames since this track was first created (including LOST frames).
    hits : int
        Number of consecutive frames with a matched detection.
        Used to promote TENTATIVE → CONFIRMED once hits >= min_hits.
    """
    track_id: int
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    velocity: Tuple[float, float]
    class_id: int
    class_name: str
    confidence: float
    state: TrackState
    age: int
    hits: int


class ITracker(ABC):
    """
    Abstract interface every tracker implementation must satisfy.

    The tracker owns identity across time. The detector runs independently
    each frame; the tracker's job is to say "that 'person' detected this
    frame is the same person as track #7 from last frame."
    """

    @abstractmethod
    def update(
        self,
        detections: List[Detection],
        frame_id: int,
        timestamp_sec: float,
        image: Optional["np.ndarray"] = None,
    ) -> List[Track]:
        """
        Ingest new detections and return the current list of active tracks.

        Call this once per frame with all detections from IDetector.detect().
        Returns only CONFIRMED and LOST tracks — TENTATIVE and DELETED are
        internal implementation details that callers don't need to see.

        The returned list is a snapshot — do not mutate it.
        """

    @abstractmethod
    def reset(self) -> None:
        """
        Clear all tracks and reset the ID counter.

        Use this when the scene changes completely (e.g. camera switched)
        and old track IDs are no longer meaningful.
        """
