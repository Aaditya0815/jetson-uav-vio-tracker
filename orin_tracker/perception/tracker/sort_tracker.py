"""
SORTTracker — SORT (Simple Online and Realtime Tracking) implementation of ITracker.

SORT was published by Bewley et al. (2016). Despite its age it is still
excellent for real-time use because it is extremely fast (runs in microseconds
on CPU — no GPU needed) and handles the common case where objects move
smoothly between frames.

HOW SORT WORKS (read this before touching the code):

  Each frame, SORT does three things:

  1. PREDICT — for every existing track, run one Kalman filter prediction step.
     The Kalman filter maintains an 8-value state vector:
         [cx, cy, a, h, vx, vy, va, vh]
     where cx/cy = centre x/y, a = aspect ratio (w/h), h = height,
     and vx/vy/va/vh are their velocities.
     Prediction moves each track's estimated position forward by one frame
     using its current velocity — even before we see any new detections.

  2. MATCH — compute the "cost" of pairing each predicted track with each
     new detection using IoU (Intersection over Union). IoU = 0 means the
     boxes don't overlap at all; IoU = 1 means they overlap perfectly.
     We use 1 - IoU as the cost (so lower cost = better match).
     The Hungarian algorithm finds the globally optimal assignment between
     tracks and detections that minimises total cost.

  3. UPDATE — for matched pairs: update the Kalman filter with the real
     detection (corrects the prediction). For unmatched detections: create
     a new TENTATIVE track. For unmatched tracks: age them toward deletion.

  TRACK LIFECYCLE:
    Created        → TENTATIVE  (not shown yet — wait for evidence)
    TENTATIVE + hit → CONFIRMED  (once hits >= min_hits, shown on display)
    CONFIRMED + miss → LOST     (Kalman keeps predicting position)
    LOST for > max_age frames → DELETED (removed from memory)

ABOUT IoU:
  IoU measures how much two rectangles overlap:
      IoU = area_of_intersection / area_of_union
  A value of 0.3 means "at least 30% overlap required to consider this
  the same object." Too low → wrong objects get linked. Too high → correct
  objects miss each other when they move fast.

ABOUT THE HUNGARIAN ALGORITHM:
  Given a cost matrix (tracks × detections), find the assignment that
  minimises total cost. scipy.optimize.linear_sum_assignment does this
  in O(n³) time — fast enough for <100 tracks at 60 fps.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.detector.interface import Detection
from .interface import ITracker, Track, TrackState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kalman filter for one track
# ---------------------------------------------------------------------------

class _KalmanTrack:
    """
    A single tracked object with its own Kalman filter state.

    State vector: [cx, cy, a, h, vx, vy, va, vh]
      cx, cy — bounding box centre (pixels)
      a      — aspect ratio: width / height
      h      — height (pixels)
      vx, vy — velocity of cx, cy (pixels per frame)
      va, vh — velocity of a, h (usually near zero for rigid objects)

    We use a constant-velocity model: we assume each quantity changes
    linearly between frames. The Kalman filter handles uncertainty about
    how accurate that assumption is via the process noise matrix Q.
    """

    _id_counter = 0   # class-level counter; reset via SORTTracker.reset()

    def __init__(self, detection: Detection):
        _KalmanTrack._id_counter += 1
        self.track_id: int = _KalmanTrack._id_counter
        self.hist: Optional["np.ndarray"] = None

        # --- Kalman matrices (8-state, 4-measurement constant-velocity model) ---
        dt = 1.0   # one frame between measurements

        # State transition: x_{k} = F * x_{k-1}
        # Positions advance by velocity; velocities stay constant.
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = dt

        # Measurement matrix: z = H * x   (we observe only cx, cy, a, h)
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)

        # Process noise Q — how much we distrust the constant-velocity model.
        # TUNED FOR YOLOv8s AT 60 FPS / 640x640 INPUT (Orin):
        #   At 60 FPS, the time between frames is only ~16ms. People and vehicles
        #   do not change velocity drastically in 16ms, so our constant-velocity
        #   assumption is highly accurate frame-to-frame.
        #   We lower the process noise significantly compared to the 20 FPS Nano,
        #   which produces extremely smooth, glide-like velocity vectors.
        self.Q = np.zeros((8, 8))
        self.Q[0, 0] = 0.5    # cx: low position process noise at 60fps
        self.Q[1, 1] = 0.5    # cy: low position process noise at 60fps
        self.Q[2, 2] = 0.05   # a (aspect ratio): changes very slowly
        self.Q[3, 3] = 0.5    # h (height): low process noise
        self.Q[4, 4] = 1.0    # vx: moderate — humans still change direction
        self.Q[5, 5] = 1.0    # vy: moderate — humans still change direction
        self.Q[6, 6] = 0.005  # va: near-zero — aspect ratio velocity is tiny
        self.Q[7, 7] = 0.1    # vh: small — height velocity rarely large

        # Measurement noise R — how much we distrust detector bounding boxes.
        # TUNED FOR YOLOv8s AT 640x640 INPUT (Orin):
        #   At higher resolution, cx/cy have much less pixel uncertainty.
        #   Lower R(cx,cy) = 1.0 allows the filter to track the box tightly
        #   without lagging behind, as we don't need to smooth out as much jitter.
        self.R = np.zeros((4, 4))
        self.R[0, 0] = 1.0    # cx: low noise — 640-input bboxes are stable
        self.R[1, 1] = 1.0    # cy: low noise — 640-input bboxes are stable
        self.R[2, 2] = 10.0   # a (aspect ratio): less reliable than position
        self.R[3, 3] = 10.0   # h (height): less reliable than position

        # Covariance matrix P — initial state uncertainty.
        # High velocity uncertainty (1000.0): we have no velocity info on frame 1.
        self.P = np.zeros((8, 8))
        self.P[0, 0] = 10.0    # cx
        self.P[1, 1] = 10.0    # cy
        self.P[2, 2] = 10.0    # a
        self.P[3, 3] = 10.0    # h
        self.P[4, 4] = 1000.0  # vx — completely unknown at init
        self.P[5, 5] = 1000.0  # vy — completely unknown at init
        self.P[6, 6] = 100.0   # va
        self.P[7, 7] = 100.0   # vh

        # Initial state from first detection.
        cx, cy, a, h = self._bbox_to_state(detection.bbox)
        self.x = np.array([cx, cy, a, h, 0.0, 0.0, 0.0, 0.0])

        # Track metadata.
        self.hits: int = 1
        self.age: int = 1
        self.frames_since_update: int = 0
        self.state: TrackState = TrackState.TENTATIVE
        self.class_id: int = detection.class_id
        self.class_name: str = detection.class_name
        self.confidence: float = detection.confidence

    # ------------------------------------------------------------------
    # Public API used by SORTTracker
    # ------------------------------------------------------------------

    def predict(self) -> None:
        """
        Advance the Kalman filter by one time step (one frame).

        VELOCITY DAMPING FOR LOST TRACKS:
        A constant-velocity model is reasonable when a person is actively
        detected. But when a track goes LOST (person left frame), assuming
        constant velocity causes the grey box to fly off-screen indefinitely
        (e.g. 1200px after 3 seconds at 20px/frame), making re-acquisition
        impossible even with generous distance thresholds.

        Fix: decay velocity by 20% per missed frame when LOST. After 5 missed
        frames the velocity is ~33% of original; after 15 frames it's ~4%.
        The grey box decelerates and hovers near the frame edge — exactly
        where the person will re-enter — making ID re-acquisition reliable.

        Damping ONLY applies when frames_since_update > 0 (i.e. track has
        already missed at least one detection). First prediction uses the
        full velocity estimate, which is correct behaviour.

        DYNAMIC PROCESS NOISE (close-to-camera fix):
        Scale Q proportionally to the target's estimated height. A person
        at 400px tall moves 4× more pixels per frame than one at 100px.
        Without this, the Kalman filter rejects large displacements from
        close-to-camera targets as impossible, causing tracking lag and loss.
        """
        if self.frames_since_update > 0:
            # Decay velocity components toward zero each missed frame.
            _D = 0.80  # 20% decay per missed frame
            self.x[4] *= _D  # vx
            self.x[5] *= _D  # vy
            self.x[6] *= _D  # va (aspect ratio velocity)
            self.x[7] *= _D  # vh (height velocity)

        # Dynamic process noise: scale by target height.
        # Baseline = 200px tall person. A 400px person gets 4× noise.
        h = max(self.x[3], 1.0)
        scale = max(h / 200.0, 1.0)
        scale_sq = scale * scale

        Q_dynamic = self.Q.copy()
        Q_dynamic[0, 0] *= scale_sq  # cx position noise
        Q_dynamic[1, 1] *= scale_sq  # cy position noise
        Q_dynamic[4, 4] *= scale_sq  # vx velocity noise
        Q_dynamic[5, 5] *= scale_sq  # vy velocity noise

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q_dynamic
        self.age += 1
        self.frames_since_update += 1

    def predict_no_age(self) -> None:
        """
        Advance Kalman state WITHOUT counting this as a missed detection.

        Called on thermally-skipped frames. The track's predicted position
        moves forward smoothly, but frames_since_update is NOT incremented.
        This means a track will never go LOST just because we chose not to
        run the GPU detector on that particular frame — only genuine
        real-world occlusions or departures cause LOST state.
        No velocity damping here: the person is still in frame, we just
        skipped detection. Their velocity should be trusted fully.
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        # Intentionally NOT incrementing frames_since_update.

    def update(self, detection: Detection, hist: Optional["np.ndarray"] = None) -> None:
        """
        Correct the Kalman prediction with a real detection measurement.
        This is the standard Kalman update step (innovation + gain).

        DYNAMIC MEASUREMENT NOISE (close-to-camera fix):
        Scale R proportionally to the detection's bounding box height.
        Close-to-camera targets produce noisier bounding boxes in absolute
        pixel terms, but the Kalman filter should still trust them.
        """
        z = np.array(self._bbox_to_state(detection.bbox))

        # Dynamic measurement noise: scale by detection height.
        _, _, _, det_h = self._bbox_to_state(detection.bbox)
        scale = max(det_h / 200.0, 1.0)
        scale_sq = scale * scale

        R_dynamic = self.R.copy()
        R_dynamic[0, 0] *= scale_sq  # cx measurement noise
        R_dynamic[1, 1] *= scale_sq  # cy measurement noise

        # Innovation: difference between measurement and prediction.
        y = z - self.H @ self.x

        # Innovation covariance (using dynamic R).
        S = self.H @ self.P @ self.H.T + R_dynamic

        # Kalman gain: how much to trust measurement vs prediction.
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update state.
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.hits += 1
        self.frames_since_update = 0
        if self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED
            logger.debug("Track #%d restored from LOST → CONFIRMED", self.track_id)
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence
        
        # Update appearance histogram (Exponential Moving Average)
        if hist is not None:
            if self.hist is None:
                self.hist = hist
            else:
                self.hist = 0.8 * self.hist + 0.2 * hist

    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Return current estimated bbox as (x1, y1, x2, y2) pixel ints."""
        cx, cy, a, h = self.x[0], self.x[1], self.x[2], self.x[3]
        h = max(h, 1.0)              # guard against degenerate state
        a = max(a, 0.01)
        w = a * h
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return (x1, y1, x2, y2)

    def get_velocity(self) -> Tuple[float, float]:
        """Return (vx, vy) velocity estimate in pixels/frame."""
        return (float(self.x[4]), float(self.x[5]))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bbox_to_state(bbox: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
        """Convert (x1,y1,x2,y2) to Kalman state (cx, cy, a, h)."""
        x1, y1, x2, y2 = bbox
        w = float(x2 - x1)
        h = float(y2 - y1)
        h = max(h, 1.0)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        a = w / h
        return cx, cy, a, h


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou(box_a: Tuple, box_b: Tuple) -> float:
    """
    Compute Intersection over Union between two boxes (x1,y1,x2,y2).

    Returns a value in [0, 1]. 0 = no overlap. 1 = identical boxes.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _iou_matrix(
    tracks: List[_KalmanTrack], detections: List[Detection], det_hists: List[Optional["np.ndarray"]]
) -> np.ndarray:
    """
    Build the IoU + Velocity-Aware cost matrix: shape (n_tracks, n_detections).

    ANTI-ID-THEFT DESIGN:
    When two people cross paths, their bounding boxes overlap and IoU scores
    become near-identical for both possible pairings. Without additional
    signals, the Hungarian solver picks essentially at random — causing
    permanent ID swaps ("ID theft").

    We add three penalties on top of IoU to break these ties:

    1. DISTANCE PENALTY (strong):
       Euclidean distance between predicted track center and detection center,
       normalized by 500px with weight 1.5. A 100px offset adds 0.30 to cost.
       Old penalty was dist/1000 * 0.5 = 0.05 at 100px — far too weak.

    2. VELOCITY DIRECTION PENALTY (the key anti-swap signal):
       If the track's Kalman velocity says "moving right" (vx > 0) but the
       detection is to the LEFT of the track's predicted center, it's very
       likely the wrong person. We add a 0.4 penalty for this.
       At the crossing point, both tracks overlap both detections, but their
       velocities point in OPPOSITE directions — this penalty decisively
       routes each track to the correct detection.

    3. SIZE RATIO PENALTY:
       If the detection's bounding box area differs significantly from the
       track's predicted area, it's more likely a different object. Prevents
       a far-away small person from stealing a close-up large person's ID.
    """
    n_t = len(tracks)
    n_d = len(detections)
    cost = np.zeros((n_t, n_d), dtype=np.float32)

    for i, trk in enumerate(tracks):
        trk_bbox = trk.get_bbox()
        trk_cx = (trk_bbox[0] + trk_bbox[2]) / 2.0
        trk_cy = (trk_bbox[1] + trk_bbox[3]) / 2.0
        trk_w = float(trk_bbox[2] - trk_bbox[0])
        trk_h = float(trk_bbox[3] - trk_bbox[1])
        trk_area = max(trk_w * trk_h, 1.0)

        # Track velocity from Kalman state (pixels per frame).
        vx, vy = trk.get_velocity()

        for j, det in enumerate(detections):
            det_cx = (det.bbox[0] + det.bbox[2]) / 2.0
            det_cy = (det.bbox[1] + det.bbox[3]) / 2.0
            det_w = float(det.bbox[2] - det.bbox[0])
            det_h = float(det.bbox[3] - det.bbox[1])
            det_area = max(det_w * det_h, 1.0)

            # --- (1) IoU cost (baseline) ---
            iou_cost = 1.0 - _iou(trk_bbox, det.bbox)

            # --- (2) Distance penalty (strong) ---
            dx = trk_cx - det_cx
            dy = trk_cy - det_cy
            dist = (dx ** 2 + dy ** 2) ** 0.5
            dist_penalty = (dist / 500.0) * 1.5

            # --- (3) Velocity direction penalty ---
            # If velocity says "going right" (vx > 0) but detection is LEFT
            # of predicted center (dx > 0, meaning det is to the left),
            # penalize this pairing. Same logic for vertical axis.
            #
            # We check if the velocity vector and the track-to-detection
            # vector point in opposite directions. The dot product of
            # velocity and (det - trk) is negative when they oppose.
            vel_dot = vx * (-dx) + vy * (-dy)
            vel_speed = (vx ** 2 + vy ** 2) ** 0.5

            velocity_penalty = 0.0
            if vel_speed > 1.0:  # lower threshold at 60fps (smaller per-frame displacement)
                if vel_dot < 0:
                    # Detection is OPPOSITE to direction of travel
                    velocity_penalty = 0.4

            # --- (4) Size ratio penalty ---
            size_ratio = max(trk_area, det_area) / min(trk_area, det_area)
            size_penalty = 0.0
            if size_ratio > 2.0:
                size_penalty = min((size_ratio - 1.0) * 0.1, 0.3)

            # --- (5) Color Histogram penalty (DeepSORT-lite) ---
            # TUNED: activate earlier (0.2 vs 0.4) and weight stronger (3.0 vs 2.0)
            # to break ties during criss-crosses in crowded office scenes.
            # Even mild color differences between two people should push
            # the Hungarian solver toward the correct assignment.
            color_penalty = 0.0
            if trk.hist is not None and det_hists[j] is not None:
                import cv2
                hist_dist = cv2.compareHist(trk.hist, det_hists[j], cv2.HISTCMP_BHATTACHARYYA)
                # hist_dist is 0.0 for identical, 1.0 for complete mismatch
                if hist_dist > 0.2:  # activate earlier — even mild differences matter
                    color_penalty = hist_dist * 3.0  # adds up to 3.0 cost

            cost[i, j] = iou_cost + dist_penalty + velocity_penalty + size_penalty + color_penalty

    return cost


# ---------------------------------------------------------------------------
# SORT tracker
# ---------------------------------------------------------------------------

class SORTTracker(ITracker):
    """
    SORT tracker: Kalman filter per track + Hungarian IoU assignment.

    Instantiate from settings.yaml values:
        tracker = SORTTracker(max_age=90, min_hits=2, iou_threshold=0.2)
        tracks = tracker.update(detections, frame_id, timestamp)

    FOLLOW LOCK:
      When followed_track_id is set, that track gets special treatment:
      - It is never deleted (survives indefinitely when LOST)
      - When LOST and a new detection of the same class appears near the
        frame center or the predicted position, it auto-matches
      This makes the drone use-case robust: the followed target can leave
      the frame during a yaw and be re-acquired when it comes back.

    EDGE AWARENESS:
      Tracks whose predicted position is near or past the frame edge are
      given a longer survival time because they are likely just off-screen
      rather than truly gone.
    """

    def __init__(
        self,
        max_age: int = 90,
        min_hits: int = 2,
        iou_threshold: float = 0.2,
        frame_width: int = 1280,
        frame_height: int = 720,
    ):
        """
        Parameters
        ----------
        max_age : int
            A LOST track is deleted after this many frames without a detection.
            Higher → tracks survive longer occlusions but waste more memory.
        min_hits : int
            A new track is shown only after this many consecutive detections.
            Higher → less flickering from false positives, more lag on first appearance.
        iou_threshold : float
            Minimum IoU to consider a detection a match for a track.
            Below this → treated as a new object.
        frame_width : int
            Width of the camera frame (for edge-awareness calculation).
        frame_height : int
            Height of the camera frame (for edge-awareness calculation).
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: List[_KalmanTrack] = []

        # Follow Lock: the track ID that the drone is actively following.
        # Set externally via set_followed_id(). This track gets immortality.
        self.followed_track_id: Optional[int] = None

        # Frame dimensions for edge-awareness.
        self._frame_w = frame_width
        self._frame_h = frame_height
        # A track within this many pixels of the edge is considered "near edge".
        self._edge_margin = 50

    # ------------------------------------------------------------------
    # ITracker implementation
    # ------------------------------------------------------------------

    def predict_only(self) -> "List[Track]":
        """
        Run only the Kalman prediction step for all tracks.

        Called on inference-skipped frames (thermal protection). Keeps
        track bounding boxes smoothly updated on-screen without penalising
        tracks for a frame the AI deliberately skipped. Unlike update([]),
        this does NOT increment frames_since_update, so tracks cannot go
        LOST due to thermal frame skipping — only due to the person
        genuinely being absent from the camera's field of view.

        Returns the current confirmed + lost track list (same structure
        as update()) so the display loop works unchanged.
        """
        for trk in self._tracks:
            trk.predict_no_age()

        result: List[Track] = []
        for trk in self._tracks:
            if trk.state in (TrackState.CONFIRMED, TrackState.LOST):
                x1, y1, x2, y2 = trk.get_bbox()
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                vx, vy = trk.get_velocity()
                conf = trk.confidence if trk.state == TrackState.CONFIRMED else 0.0
                result.append(Track(
                    track_id=trk.track_id,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                    velocity=(vx, vy),
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                    confidence=conf,
                    state=trk.state,
                    age=trk.age,
                    hits=trk.hits,
                ))
        return result

    def set_followed_id(self, track_id: Optional[int]) -> None:
        """
        Set the track ID that the drone is following.

        FOLLOW LOCK: This track will never be deleted, even if it goes
        LOST for hundreds of frames. When it re-appears, it keeps its ID.
        Set to None to disable Follow Lock.
        """
        self.followed_track_id = track_id

    def _is_near_edge(self, trk: _KalmanTrack) -> bool:
        """
        Check if a track's predicted position is near or past the frame edge.

        Tracks near the edge are likely just off-screen during a camera
        pan or drone yaw, not truly gone. They get extended survival time.
        """
        bbox = trk.get_bbox()
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        m = self._edge_margin
        return (cx < m or cx > self._frame_w - m or
                cy < m or cy > self._frame_h - m)

    def update(
        self,
        detections: List[Detection],
        frame_id: int,
        timestamp_sec: float,
        image: Optional["np.ndarray"] = None,
    ) -> List[Track]:
        """
        Core SORT loop: predict → match → update tracks → return confirmed.

        Called once per frame. O(n²) in number of tracks × detections,
        which is fast enough for real-world scenes at 60 fps.

        Enhancements over vanilla SORT:
          - Follow Lock: the followed track is immortal.
          - Edge awareness: tracks near the frame boundary survive longer.
          - Follow re-acquisition: when the followed track is LOST and a
            same-class detection appears unmatched, force-match it.
        """
        
        # 0. EXTRACT FEATURES (DeepSORT-lite)
        det_hists = []
        if image is not None:
            import cv2
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                x1, y1 = max(0, int(x1)), max(0, int(y1))
                x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))
                if x2 - x1 > 5 and y2 - y1 > 5:
                    crop = image[y1:y2, x1:x2]
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                    det_hists.append(hist)
                else:
                    det_hists.append(None)
        else:
            det_hists = [None] * len(detections)

        # 1. PREDICT — move all existing tracks forward by one frame.
        for trk in self._tracks:
            trk.predict()

        # 2. MATCH — Hungarian assignment on IoU cost matrix.
        matched, unmatched_dets, unmatched_trks = self._assign(detections, det_hists)

        # 3. UPDATE matched tracks with real detections.
        for trk_idx, det_idx in matched:
            self._tracks[trk_idx].update(detections[det_idx], det_hists[det_idx])

        # 3b. FOLLOW RE-ACQUISITION (appearance-gated):
        #   If the followed track is LOST (unmatched) and there are unmatched
        #   detections of the same class, force-match the closest one — but
        #   ONLY if the appearance (color histogram) is a reasonable match.
        #   Without appearance gating, a different person entering from the
        #   same spot inherits the followed track's ID ("ghost stealing").
        if self.followed_track_id is not None and unmatched_trks and unmatched_dets:
            import cv2 as _cv2_reacq
            # Find the followed track in the unmatched list.
            followed_trk_idx = None
            for trk_idx in unmatched_trks:
                if self._tracks[trk_idx].track_id == self.followed_track_id:
                    followed_trk_idx = trk_idx
                    break

            if followed_trk_idx is not None:
                followed_trk = self._tracks[followed_trk_idx]
                # Look for an unmatched detection of the same class.
                best_det_idx = None
                best_dist = float('inf')
                trk_bbox = followed_trk.get_bbox()
                trk_cx = (trk_bbox[0] + trk_bbox[2]) / 2
                trk_cy = (trk_bbox[1] + trk_bbox[3]) / 2

                for det_idx in unmatched_dets:
                    det = detections[det_idx]
                    if det.class_id != followed_trk.class_id:
                        continue

                    # APPEARANCE GATE: reject re-acquisition if colors don't match.
                    # This prevents a different person from inheriting the
                    # followed track's ID when they enter from the same spot.
                    if followed_trk.hist is not None and det_hists[det_idx] is not None:
                        hist_dist = _cv2_reacq.compareHist(
                            followed_trk.hist, det_hists[det_idx],
                            _cv2_reacq.HISTCMP_BHATTACHARYYA
                        )
                        if hist_dist > 0.6:  # significant appearance mismatch
                            logger.debug(
                                "Follow Lock: rejected re-acquisition candidate for #%d "
                                "(appearance dist=%.2f > 0.6)",
                                self.followed_track_id, hist_dist,
                            )
                            continue  # skip this detection — wrong person

                    # Use Euclidean distance as fallback when IoU fails.
                    det_cx = (det.bbox[0] + det.bbox[2]) / 2
                    det_cy = (det.bbox[1] + det.bbox[3]) / 2
                    dist = ((trk_cx - det_cx) ** 2 + (trk_cy - det_cy) ** 2) ** 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_det_idx = det_idx

                # Accept the match if the detection is within a reasonable
                # distance. Tightened from diagonal/2 (~735px) to diagonal/4
                # (~368px) to avoid snatching distant detections.
                max_dist = ((self._frame_w ** 2 + self._frame_h ** 2) ** 0.5) / 4
                if best_det_idx is not None and best_dist < max_dist:
                    followed_trk.update(detections[best_det_idx], det_hists[best_det_idx])
                    unmatched_trks.remove(followed_trk_idx)
                    unmatched_dets.remove(best_det_idx)
                    logger.debug(
                        "Follow Lock: re-acquired track #%d (dist=%.0f px)",
                        self.followed_track_id, best_dist,
                    )

        # 4. Promote TENTATIVE → CONFIRMED.
        for trk in self._tracks:
            if (trk.state == TrackState.TENTATIVE
                    and trk.hits >= self.min_hits):
                trk.state = TrackState.CONFIRMED

        # 5. Mark unmatched confirmed/lost tracks as LOST.
        for trk_idx in unmatched_trks:
            trk = self._tracks[trk_idx]
            if trk.state != TrackState.TENTATIVE:
                trk.state = TrackState.LOST
            # Tentative tracks that weren't matched on their 2nd frame → delete.
            else:
                trk.state = TrackState.DELETED

        # 6. Create new TENTATIVE tracks for unmatched detections.
        for det_idx in unmatched_dets:
            new_trk = _KalmanTrack(detections[det_idx])
            if det_hists[det_idx] is not None:
                new_trk.hist = det_hists[det_idx]
            self._tracks.append(new_trk)

        # 7. Delete stale tracks — with Follow Lock and AGGRESSIVE edge deletion.
        #
        # GHOST PREVENTION: Tracks that have fully exited the frame (predicted
        # center is outside frame bounds by more than edge_margin) are deleted
        # immediately. This prevents "ghost" tracks from hovering at the edge
        # and stealing the identity of new people entering from the same spot.
        #
        # Only tracks whose center is still inside the frame get the extended
        # survival time (they might be partially occluded by the frame edge).
        surviving: List[_KalmanTrack] = []
        for t in self._tracks:
            # Never delete the followed track (Follow Lock immortality).
            if t.track_id == self.followed_track_id:
                surviving.append(t)
                continue

            # Always remove explicitly DELETED tracks.
            if t.state == TrackState.DELETED:
                continue

            # For LOST tracks: aggressive ghost deletion + edge awareness.
            if t.state == TrackState.LOST:
                bbox = t.get_bbox()
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2

                # Track has fully exited the frame → kill immediately.
                # This is the key fix for ghost ID re-entry stealing.
                m = self._edge_margin
                if cx < -m or cx > self._frame_w + m or \
                   cy < -m or cy > self._frame_h + m:
                    continue  # delete — fully off-screen ghost

                effective_max_age = self.max_age
                # Only extend survival if center is near-but-inside the frame.
                if self._is_near_edge(t) and 0 <= cx <= self._frame_w and 0 <= cy <= self._frame_h:
                    effective_max_age = int(self.max_age * 1.5)  # 1.5× (was 2×)

                if t.frames_since_update > effective_max_age:
                    continue  # delete this track

            surviving.append(t)
        self._tracks = surviving

        # 8. Build return list — only CONFIRMED and LOST (not TENTATIVE).
        result: List[Track] = []
        for trk in self._tracks:
            if trk.state in (TrackState.CONFIRMED, TrackState.LOST):
                x1, y1, x2, y2 = trk.get_bbox()
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                vx, vy = trk.get_velocity()
                conf = trk.confidence if trk.state == TrackState.CONFIRMED else 0.0
                result.append(Track(
                    track_id=trk.track_id,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                    velocity=(vx, vy),
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                    confidence=conf,
                    state=trk.state,
                    age=trk.age,
                    hits=trk.hits,
                ))
        return result

    def reset(self) -> None:
        """Clear all tracks and reset the ID counter."""
        self._tracks.clear()
        _KalmanTrack._id_counter = 0
        logger.info("Tracker reset.")

    # ------------------------------------------------------------------
    # Internal: Hungarian assignment
    # ------------------------------------------------------------------

    def _assign(
        self, detections: List[Detection], det_hists: List[Optional["np.ndarray"]]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Hungarian assignment: matches detections to tracks using the cost matrix.
        
        Returns
        -------
        matched       : list of (track_idx, det_idx) pairs
        unmatched_dets: detection indices not assigned to any track
        unmatched_trks: track indices not matched to any detection
        """
        if len(self._tracks) == 0 or len(detections) == 0:
            return [], list(range(len(detections))), list(range(len(self._tracks)))

        cost_matrix = _iou_matrix(self._tracks, detections, det_hists)

        # linear_sum_assignment minimises total cost (we use 1-IoU as cost).
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_trks = set(range(len(self._tracks)))
        unmatched_dets = set(range(len(detections)))
        
        # -------------------------------------------------------------
        # 1. GREEDY PRE-MATCH FOR THE FOLLOWED TARGET (appearance-gated)
        # The followed target gets absolute VIP priority and first pick
        # of the bounding boxes before the global Hungarian assignment.
        #
        # APPEARANCE GATING: When multiple detections overlap the followed
        # track (criss-cross scenario), we use color histogram similarity
        # as a strong tiebreaker. This prevents the VIP pre-match from
        # grabbing the wrong person during a crossing.
        # -------------------------------------------------------------
        if getattr(self, 'followed_track_id', None) is not None:
            import cv2 as _cv2_vip
            followed_idx = None
            for i, trk in enumerate(self._tracks):
                if trk.track_id == self.followed_track_id:
                    followed_idx = i
                    break
            
            if followed_idx is not None and unmatched_dets:
                followed_trk = self._tracks[followed_idx]
                vip_candidates = []
                for j in unmatched_dets:
                    # Only consider it if IoU is acceptable
                    if _iou(followed_trk.get_bbox(), detections[j].bbox) < self.iou_threshold:
                        continue
                    
                    # Start with the cost matrix score (IoU + dist + vel + size + color)
                    score = cost_matrix[followed_idx, j]
                    
                    # APPEARANCE BOOST: strongly penalize appearance mismatch
                    # so the VIP pre-match picks the visually correct detection
                    # during criss-crosses where IoU is ambiguous.
                    if followed_trk.hist is not None and det_hists[j] is not None:
                        appearance_dist = _cv2_vip.compareHist(
                            followed_trk.hist, det_hists[j],
                            _cv2_vip.HISTCMP_BHATTACHARYYA
                        )
                        if appearance_dist > 0.25:
                            score += appearance_dist * 3.0  # heavy penalty
                    
                    vip_candidates.append((score, j))
                
                if vip_candidates:
                    vip_candidates.sort(key=lambda x: x[0])
                    best_det_idx = vip_candidates[0][1]
                    matched.append((followed_idx, best_det_idx))
                    unmatched_trks.discard(followed_idx)
                    unmatched_dets.discard(best_det_idx)
                    logger.debug("Greedy VIP Match: Followed track #%d grabbed det %d (score=%.2f)", self.followed_track_id, best_det_idx, vip_candidates[0][0])

        # -------------------------------------------------------------
        # 2. GLOBAL MATCH FOR ALL OTHER TRACKS
        # -------------------------------------------------------------
        for r, c in zip(row_ind, col_ind):
            if r not in unmatched_trks or c not in unmatched_dets:
                continue  # Already handled by greedy pre-match
                
            # Reject weak matches (recalculate IoU because cost_matrix has distance penalties added)
            if _iou(self._tracks[r].get_bbox(), detections[c].bbox) < self.iou_threshold:
                continue
            matched.append((r, c))
            unmatched_trks.discard(r)
            unmatched_dets.discard(c)

        # --- Second pass: center-distance fallback ---
        # When a person turns, pauses, or the Kalman filter overshoots,
        # IoU drops below threshold even though it's clearly the same
        # person. This causes the dreaded "new ID + new color" problem.
        #
        # Fix: for any remaining unmatched tracks and detections, check
        # if they are the same class and their centers are close enough.
        #
        # TIGHTENED thresholds (was 250/400 — too generous, caused ID theft):
        #   In-frame tracks:  120px (person paused/turned — tight match)
        #   Off-screen tracks: 200px (genuine re-entry — more generous)
        #
        # VELOCITY CHECK: reject fallback matches where the detection is
        # in the opposite direction of the track's velocity. This prevents
        # ID theft during criss-crossing even in the fallback path.

        if unmatched_trks and unmatched_dets:
            import cv2 as _cv2_fallback
            fallback_candidates = []
            for trk_idx in unmatched_trks:
                trk = self._tracks[trk_idx]
                trk_bbox = trk.get_bbox()
                trk_cx = (trk_bbox[0] + trk_bbox[2]) / 2.0
                trk_cy = (trk_bbox[1] + trk_bbox[3]) / 2.0
                vx, vy = trk.get_velocity()
                vel_speed = (vx ** 2 + vy ** 2) ** 0.5

                # Is this track's predicted position off-screen?
                off_screen = (
                    trk_bbox[0] < 0 or trk_bbox[2] > self._frame_w or
                    trk_bbox[1] < 0 or trk_bbox[3] > self._frame_h
                )
                threshold = 200.0 if off_screen else 120.0

                for det_idx in unmatched_dets:
                    det = detections[det_idx]
                    if det.class_id != trk.class_id:
                        continue
                    det_cx = (det.bbox[0] + det.bbox[2]) / 2.0
                    det_cy = (det.bbox[1] + det.bbox[3]) / 2.0

                    dx = trk_cx - det_cx
                    dy = trk_cy - det_cy
                    dist = (dx ** 2 + dy ** 2) ** 0.5

                    if dist >= threshold:
                        continue

                    # Velocity direction check: reject if detection is
                    # opposite to the track's direction of travel.
                    # (Same anti-swap logic as the main cost matrix.)
                    if vel_speed > 1.0:  # matches lowered threshold for 60fps
                        vel_dot = vx * (-dx) + vy * (-dy)
                        if vel_dot < 0:
                            continue  # wrong direction — skip this match

                    # APPEARANCE GATE: reject fallback match if colors diverge.
                    # This prevents ID theft during criss-crosses in the
                    # fallback path (IoU failed, but distance is close).
                    if trk.hist is not None and det_hists[det_idx] is not None:
                        hist_dist = _cv2_fallback.compareHist(
                            trk.hist, det_hists[det_idx],
                            _cv2_fallback.HISTCMP_BHATTACHARYYA
                        )
                        if hist_dist > 0.5:  # appearance mismatch
                            continue  # don't fallback-match — wrong person

                    fallback_candidates.append((dist, trk_idx, det_idx))

            # Greedily match closest pairs first.
            fallback_candidates.sort(key=lambda x: x[0])
            used_trks = set()
            used_dets = set()
            for dist, trk_idx, det_idx in fallback_candidates:
                if trk_idx in used_trks or det_idx in used_dets:
                    continue
                matched.append((trk_idx, det_idx))
                unmatched_trks.discard(trk_idx)
                unmatched_dets.discard(det_idx)
                used_trks.add(trk_idx)
                used_dets.add(det_idx)
                logger.debug(
                    "Center-distance fallback: track #%d matched det (dist=%.0f px)",
                    self._tracks[trk_idx].track_id, dist,
                )

        return matched, list(unmatched_dets), list(unmatched_trks)
