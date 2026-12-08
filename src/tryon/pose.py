"""PoseTracker (Phase 1): MediaPipe PoseLandmarker (Tasks API) behind a small interface.

Contract (see docs/01 and docs/06):
    process(frame_rgb, timestamp_ms) -> PoseResult | None
PoseResult holds image landmarks (normalized), world landmarks (meters), visibility and an optional
segmentation mask. Only this module and segmentation.py (model wrappers) may import mediapipe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from tryon.config import PROJECT_ROOT

log = logging.getLogger(__name__)

NUM_LANDMARKS = 33


@dataclass(frozen=True)
class PoseResult:
    """Single-person pose detection output in raw MediaPipe coordinates.

    Attributes:
        timestamp_ms: Monotonic capture timestamp in milliseconds.
        image_landmarks: Shape (33, 3) float32 normalized image coords [0..1] (x right, y down).
        world_landmarks: Shape (33, 3) float32 metric coords in meters (origin at hip center, y down).
        visibility: Shape (33,) float32 landmark visibility probabilities in [0..1].
        segmentation_mask: Optional shape (H, W) uint8 person mask in [0..255] at inference resolution.
    """

    timestamp_ms: int
    image_landmarks: np.ndarray
    world_landmarks: np.ndarray
    visibility: np.ndarray
    segmentation_mask: np.ndarray | None = None


class PoseTracker(Protocol):
    """Minimal pose-tracking interface so the backend can be swapped without changing callers."""

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> PoseResult | None:
        """Run pose estimation on an RGB uint8 frame (H, W, 3) at `timestamp_ms` (ms)."""
        ...

    def close(self) -> None:
        """Release underlying inference resources."""
        ...


def compute_inference_size(width: int, height: int, max_dim: int) -> tuple[int, int]:
    """Return scaled (width, height) in pixels so max(w, h) == max_dim without upscaling."""
    if width <= 0 or height <= 0 or max_dim <= 0:
        raise ValueError(f"Dimensions must be positive, got ({width}, {height}), max_dim={max_dim}")
    longest = max(width, height)
    if longest <= max_dim:
        return width, height
    scale = max_dim / longest
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _extract_landmarks(landmarks: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert MediaPipe landmark sequence to (33, 3) coords and (33,) visibility arrays."""
    coords = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
    vis = np.empty((NUM_LANDMARKS,), dtype=np.float32)
    for i, lm in enumerate(landmarks[:NUM_LANDMARKS]):
        coords[i, 0] = lm.x
        coords[i, 1] = lm.y
        coords[i, 2] = lm.z
        vis[i] = float(lm.visibility) if lm.visibility is not None else 1.0
    return coords, vis


def _extract_mask(raw_masks: list[Any] | None) -> np.ndarray | None:
    """Convert MediaPipe segmentation mask image to a contiguous uint8 (H, W) array."""
    if not raw_masks:
        return None
    arr = np.asarray(raw_masks[0].numpy_view())
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.dtype == np.uint8:
        return arr.copy()
    return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)


class MediaPipePoseTracker:
    """MediaPipe Tasks PoseLandmarker wrapper (VIDEO running mode, CPU-friendly)."""

    def __init__(
        self,
        model_path: str | Path,
        inference_width: int = 256,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        segmentation: bool = True,
    ) -> None:
        resolved = Path(model_path)
        if not resolved.is_absolute():
            resolved = PROJECT_ROOT / resolved
        if not resolved.exists():
            raise FileNotFoundError(
                f"Pose model not found at {resolved}. Run: python scripts/download_models.py"
            )

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._inference_width = inference_width
        self._last_ts_ms = -1
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=segmentation,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        log.info("Loaded MediaPipe PoseLandmarker from %s (infer_width=%d)", resolved, inference_width)

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> PoseResult | None:
        """Detect a single pose in an RGB frame (H, W, 3) at `timestamp_ms` (ms)."""
        if self._landmarker is None:
            raise RuntimeError("MediaPipePoseTracker has been closed")
        h, w = frame_rgb.shape[:2]
        target_w, target_h = compute_inference_size(w, h, self._inference_width)
        if target_w != w or target_h != h:
            resized = cv2.resize(frame_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_rgb
        if not resized.flags["C_CONTIGUOUS"]:
            resized = np.ascontiguousarray(resized)

        ts_ms = timestamp_ms if timestamp_ms > self._last_ts_ms else self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=resized)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.pose_landmarks or not result.pose_world_landmarks:
            return None

        img_lm, img_vis = _extract_landmarks(result.pose_landmarks[0])
        world_lm, world_vis = _extract_landmarks(result.pose_world_landmarks[0])
        visibility = np.minimum(img_vis, world_vis)
        mask = _extract_mask(result.segmentation_masks)
        return PoseResult(
            timestamp_ms=ts_ms,
            image_landmarks=img_lm,
            world_landmarks=world_lm,
            visibility=visibility,
            segmentation_mask=mask,
        )

    def close(self) -> None:
        """Close the underlying MediaPipe landmarker."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> MediaPipePoseTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def create_pose_tracker(cfg: dict[str, Any]) -> MediaPipePoseTracker:
    """Construct a MediaPipePoseTracker from the merged YAML config dict."""
    pose_cfg = cfg["pose"]
    return MediaPipePoseTracker(
        model_path=pose_cfg["model"],
        inference_width=int(pose_cfg["inference_width"]),
        min_detection_confidence=float(pose_cfg["min_detection_confidence"]),
        min_tracking_confidence=float(pose_cfg["min_tracking_confidence"]),
        segmentation=bool(pose_cfg["segmentation"]),
    )
