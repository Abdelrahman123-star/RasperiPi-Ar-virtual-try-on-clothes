"""Body segmentation: multiclass person classes + pose-guided body-part regions (phase 7a, Stage 1).

Two different things live here, on purpose:

1. `MediaPipeMulticlassSegmenter` wraps MediaPipe's `selfie_multiclass_256x256` model (Apache-2.0).
   It labels pixels as background / hair / body-skin / face-skin / clothes / others. It does NOT know
   which pixels are the torso, an upper arm, a forearm or a hand.
2. `BodyPartLabeler` ESTIMATES body-part regions (torso, upper arms, forearms, hands, neck, head, legs)
   by combining the pose model's person mask, 2D bone geometry, per-landmark depth and, optionally, the
   multiclass classes as a hint. This is not true part segmentation: every pixel gets a confidence, and
   pixels that cannot be assigned reliably are labelled UNKNOWN instead of being forced into a part.

Segmentation is never used as a depth map. When two parts overlap in the image (crossed arms, an arm in
front of the chest), the front part is chosen from pose landmark depth (MediaPipe world z in meters,
where smaller z = closer to the camera).

Threading (measured 2026-12-08 on the laptop CPU): the multiclass model costs ~90 ms per call regardless
of input size, about 8x the pose model. It therefore runs either in its own latest-frame-wins
`SegmentationWorker` thread (`schedule: thread`) or inline every N pose frames (`schedule: inline`).
Its result is always older than the pose, so it is used only as an age- and motion-weighted hint. Part
labelling itself runs on every pose frame using the fresh pose and the pose model's own person mask.

Left/right names follow MediaPipe's landmark naming (the person's anatomical side). Frames are mirrored
before inference, so LEFT_* parts appear on the screen-right side when the person faces the camera.

Pixel convention: a normalized landmark x in [0, 1] maps to pixel-index space as `x * W - 0.5`, so the
integer coordinate (col, row) is the centre of that pixel. Masks and landmarks share this convention.
"""

from __future__ import annotations

import collections
import logging
import math
import threading
import time
from dataclasses import dataclass, fields
from enum import IntEnum
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from tryon.body import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from tryon.config import PROJECT_ROOT
from tryon.pose import PoseResult

log = logging.getLogger(__name__)

MOUTH_LEFT = 9
MOUTH_RIGHT = 10


class SegClass(IntEnum):
    """Output classes of `selfie_multiclass_256x256` (order verified against the model's labels)."""

    BACKGROUND = 0
    HAIR = 1
    BODY_SKIN = 2
    FACE_SKIN = 3
    CLOTHES = 4
    OTHERS = 5


NUM_SEG_CLASSES = 6
CLASS_NO_DATA = 255  # pixel outside the region the class model looked at (gives no hint)
EXPECTED_MODEL_LABELS: tuple[str, ...] = ("background", "hair", "body-skin", "face-skin", "clothes", "others")


class BodyPart(IntEnum):
    """Inferred body-part label per pixel (an estimate, see module docstring)."""

    NONE = 0  # not a person pixel
    TORSO = 1
    LEFT_UPPER_ARM = 2
    RIGHT_UPPER_ARM = 3
    LEFT_FOREARM = 4
    RIGHT_FOREARM = 5
    LEFT_HAND = 6
    RIGHT_HAND = 7
    NECK = 8
    HEAD = 9
    LEGS = 10
    UNKNOWN = 11  # person pixel with no confident part (missing landmarks, loose clothing, ambiguity)


NUM_BODY_PARTS = 12
_SCORED_PARTS: tuple[BodyPart, ...] = tuple(BodyPart(i) for i in range(1, 11))  # TORSO..LEGS
_PART_ROW: dict[BodyPart, int] = {part: i for i, part in enumerate(_SCORED_PARTS)}
_PART_ROW_LUT = np.full(256, -1, dtype=np.int64)  # label value -> cost row (-1 = not a scored part)
for _part, _row in _PART_ROW.items():
    _PART_ROW_LUT[int(_part)] = _row
_ARM_HAND_PARTS = frozenset(
    {
        BodyPart.LEFT_UPPER_ARM,
        BodyPart.RIGHT_UPPER_ARM,
        BodyPart.LEFT_FOREARM,
        BodyPart.RIGHT_FOREARM,
        BodyPart.LEFT_HAND,
        BodyPart.RIGHT_HAND,
    }
)

# BGR debug colours.
CLASS_COLORS_BGR = np.array(
    [
        [0, 0, 0],  # background
        [40, 60, 140],  # hair
        [120, 170, 240],  # body-skin
        [60, 120, 255],  # face-skin
        [200, 130, 40],  # clothes
        [180, 60, 180],  # others
    ],
    dtype=np.uint8,
)
PART_COLORS_BGR = np.array(
    [
        [0, 0, 0],  # none
        [180, 120, 30],  # torso
        [60, 200, 60],  # left upper arm
        [60, 60, 230],  # right upper arm
        [140, 255, 140],  # left forearm
        [140, 140, 255],  # right forearm
        [40, 255, 255],  # left hand
        [255, 80, 255],  # right hand
        [200, 200, 0],  # neck
        [0, 160, 255],  # head
        [120, 120, 120],  # legs
        [255, 255, 255],  # unknown
    ],
    dtype=np.uint8,
)


# --------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SegmentationConfig:
    """Settings from the `segmentation:` YAML section (see config/default.yaml for meaning)."""

    enabled: bool = False
    model: str = "models/selfie_multiclass_256x256.tflite"
    use_class_model: bool = True
    schedule: str = "thread"
    inline_every_n: int = 3
    person_threshold: float = 0.5
    min_part_visibility: float = 0.2
    full_part_visibility: float = 0.6
    low_visibility_penalty: float = 0.5
    max_part_cost: float = 1.6
    margin_scale: float = 0.5
    depth_weight: float = 0.6
    depth_separation_m: float = 0.08
    label_hysteresis: float = 0.1
    class_max_age_s: float = 0.4
    class_age_tau_s: float = 0.2
    class_motion_scale_px: float = 6.0
    roi_crop: bool = True
    roi_size: int = 256
    roi_pad: float = 0.30

    @classmethod
    def from_dict(cls, section: dict[str, Any] | None) -> SegmentationConfig:
        section = section or {}
        known = {f.name: f.type for f in fields(cls)}
        unknown = set(section) - set(known)
        if unknown:
            raise ValueError(f"Unknown segmentation config keys: {sorted(unknown)}")
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for name in known:
            if name not in section:
                continue
            default_value = getattr(defaults, name)
            kwargs[name] = type(default_value)(section[name])
        cfg = cls(**kwargs)
        if cfg.schedule not in ("thread", "inline"):
            raise ValueError(f"segmentation.schedule must be 'thread' or 'inline', got {cfg.schedule!r}")
        if cfg.inline_every_n < 1:
            raise ValueError("segmentation.inline_every_n must be >= 1")
        if cfg.roi_size < 64:
            raise ValueError("segmentation.roi_size must be >= 64")
        return cfg


# --------------------------------------------------------------------------------------------- classes
@dataclass(frozen=True)
class SegmentationResult:
    """Multiclass segmentation of one frame.

    Attributes:
        timestamp_ms: Timestamp of the frame this mask was computed from.
        class_mask: (H, W) uint8 `SegClass` per pixel, same size as the input frame.
        class_confidence: (H, W) float32 probability of the winning class in [0..1].
        infer_ms: Model inference time in milliseconds.
    """

    timestamp_ms: int
    class_mask: np.ndarray
    class_confidence: np.ndarray
    infer_ms: float


def result_from_probabilities(probs: np.ndarray, timestamp_ms: int, infer_ms: float) -> SegmentationResult:
    """Build a `SegmentationResult` from per-class probabilities shaped (NUM_SEG_CLASSES, H, W)."""
    if probs.ndim != 3 or probs.shape[0] != NUM_SEG_CLASSES:
        raise ValueError(f"Expected ({NUM_SEG_CLASSES}, H, W) probabilities, got {probs.shape}")
    class_mask = np.argmax(probs, axis=0).astype(np.uint8)
    confidence = np.clip(np.max(probs, axis=0), 0.0, 1.0).astype(np.float32)
    return SegmentationResult(int(timestamp_ms), class_mask, confidence, float(infer_ms))


RoiMapping = tuple[tuple[int, int, int, int], tuple[int, int], tuple[int, int]]
"""(crop box x0, y0, x1, y1 in full-frame pixels, full frame (W, H), output mask shape (h, w))."""


def person_roi(
    image_landmarks: np.ndarray,
    visibility: np.ndarray,
    frame_w: int,
    frame_h: int,
    pad: float = 0.30,
    min_visibility: float = 0.3,
    min_side_px: int = 96,
) -> tuple[int, int, int, int] | None:
    """Square crop box (x0, y0, x1, y1) in full-frame pixels around the visible person, clamped to the frame.

    The class model was trained on selfies, so at mirror distance the person is too small in a downscaled
    full frame. Cropping around the pose first gives it far more pixels per body part.
    """
    ok = visibility >= min_visibility
    if int(np.count_nonzero(ok)) < 4:
        return None
    xs = np.clip(image_landmarks[ok, 0], 0.0, 1.0) * frame_w
    ys = np.clip(image_landmarks[ok, 1], 0.0, 1.0) * frame_h
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    # Landmarks stop at the eyes/ears: leave room for hair or a head covering (head height ~ shoulder width).
    head_room = 0.15 * (y1 - y0)
    if min(visibility[LEFT_SHOULDER], visibility[RIGHT_SHOULDER]) >= min_visibility:
        sw_px = abs(float(image_landmarks[LEFT_SHOULDER, 0] - image_landmarks[RIGHT_SHOULDER, 0])) * frame_w
        head_room = max(head_room, 1.2 * sw_px)
    y0 -= head_room
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    side = max(side, float(min_side_px))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def _span(centre: float, length: float, limit: int) -> tuple[int, int]:
        if length >= limit:
            return 0, limit
        lo = int(round(min(max(centre - 0.5 * length, 0.0), limit - length)))
        return lo, int(round(lo + length))

    bx0, bx1 = _span(cx, side, frame_w)
    by0, by1 = _span(cy, side, frame_h)
    if bx1 - bx0 < 2 or by1 - by0 < 2:
        return None
    return bx0, by0, bx1, by1


def roi_affine(mapping: RoiMapping, crop_shape: tuple[int, int]) -> np.ndarray:
    """2x3 affine from crop-mask pixel indices to output-mask pixel indices (pixel centres at integers)."""
    (x0, y0, x1, y1), (full_w, full_h), (out_h, out_w) = mapping
    crop_h, crop_w = crop_shape
    kx, ky = out_w / float(full_w), out_h / float(full_h)
    sx = (x1 - x0) / float(crop_w) * kx
    sy = (y1 - y0) / float(crop_h) * ky
    tx = x0 * kx + 0.5 * sx - 0.5
    ty = y0 * ky + 0.5 * sy - 0.5
    return np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)


def map_roi_result(result: SegmentationResult, mapping: RoiMapping) -> SegmentationResult:
    """Map a crop-space result into the output mask grid; pixels outside the crop become CLASS_NO_DATA."""
    out_h, out_w = mapping[2]
    m = roi_affine(mapping, result.class_mask.shape[:2])
    classes = cv2.warpAffine(
        result.class_mask,
        m,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=CLASS_NO_DATA,
    )
    conf = cv2.warpAffine(
        result.class_confidence,
        m,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return SegmentationResult(result.timestamp_ms, classes, conf, result.infer_ms)


class PersonSegmenter(Protocol):
    """Minimal multiclass-segmentation interface so the backend can be swapped."""

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> SegmentationResult | None: ...

    def close(self) -> None: ...


class MediaPipeMulticlassSegmenter:
    """MediaPipe Tasks ImageSegmenter running `selfie_multiclass_256x256` in VIDEO mode."""

    def __init__(self, model_path: str | Path) -> None:
        resolved = Path(model_path)
        if not resolved.is_absolute():
            resolved = PROJECT_ROOT / resolved
        if not resolved.exists():
            raise FileNotFoundError(
                f"Segmentation model not found at {resolved}. "
                "Run: python scripts/download_models.py --model segmenter"
            )
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._last_ts_ms = -1
        t0 = time.perf_counter()
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
            running_mode=vision.RunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        labels = tuple(str(label) for label in getattr(self._segmenter, "labels", ()))
        if labels != EXPECTED_MODEL_LABELS:
            self._segmenter.close()
            raise ValueError(f"Unexpected segmentation labels {labels}; expected {EXPECTED_MODEL_LABELS}")
        log.info("Loaded multiclass segmenter from %s in %.0f ms", resolved, self.init_ms)

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> SegmentationResult | None:
        """Segment an RGB uint8 frame (H, W, 3); the output masks have the same (H, W)."""
        if self._segmenter is None:
            raise RuntimeError("MediaPipeMulticlassSegmenter has been closed")
        if not frame_rgb.flags["C_CONTIGUOUS"]:
            frame_rgb = np.ascontiguousarray(frame_rgb)
        h, w = frame_rgb.shape[:2]
        ts_ms = timestamp_ms if timestamp_ms > self._last_ts_ms else self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        t0 = time.perf_counter()
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._segmenter.segment_for_video(image, ts_ms)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        masks = result.confidence_masks
        if not masks or len(masks) != NUM_SEG_CLASSES:
            return None
        probs = np.stack([np.asarray(m.numpy_view(), dtype=np.float32).reshape(h, w) for m in masks])
        return result_from_probabilities(probs, ts_ms, infer_ms)

    def close(self) -> None:
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None


def _percentiles(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    return ordered[len(ordered) // 2], ordered[int(0.95 * (len(ordered) - 1))]


class SegmentationWorker:
    """Background thread running a `PersonSegmenter` on the newest submitted frame only.

    There is a single pending slot: a new frame overwrites an unprocessed one (counted as `dropped`), so
    stale frames never accumulate.
    """

    def __init__(self, segmenter: PersonSegmenter) -> None:
        self._segmenter = segmenter
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[np.ndarray, int, RoiMapping | None] | None = None
        self._latest: SegmentationResult | None = None
        self._infer_ms: collections.deque[float] = collections.deque(maxlen=240)
        self._thread: threading.Thread | None = None
        self.processed = 0
        self.dropped = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="segmentation", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._new_frame.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def submit(self, frame_rgb: np.ndarray, timestamp_ms: int, mapping: RoiMapping | None = None) -> None:
        """Queue `frame_rgb` (a person crop when `mapping` is given) replacing any unprocessed frame."""
        with self._lock:
            if self._pending is not None:
                self.dropped += 1
            self._pending = (frame_rgb, int(timestamp_ms), mapping)
        self._new_frame.set()

    def latest(self) -> SegmentationResult | None:
        with self._lock:
            return self._latest

    def stats(self) -> tuple[float, float]:
        with self._lock:
            return _percentiles(list(self._infer_ms))

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._new_frame.wait(timeout=0.05):
                continue
            self._new_frame.clear()
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue
            try:
                result = self._segmenter.process(item[0], item[1])
                if result is not None and item[2] is not None:
                    result = map_roi_result(result, item[2])
            except Exception as exc:  # noqa: BLE001 - never crash the worker on one bad frame
                log.warning("Segmentation failed on frame: %s", exc)
                continue
            with self._lock:
                self.processed += 1
                if result is not None:
                    self._latest = result
                    self._infer_ms.append(result.infer_ms)


# --------------------------------------------------------------------------------------------- parts
@dataclass(frozen=True)
class BodyPartMap:
    """Estimated body-part regions for one pose frame.

    Attributes:
        timestamp_ms: Pose frame timestamp.
        labels: (H, W) uint8 `BodyPart` per pixel.
        confidence: (H, W) float32 in [0..1]; 0 for NONE and UNKNOWN pixels.
        part_visibility: (NUM_BODY_PARTS,) float32 landmark visibility per part; 0 = part unavailable.
        valid: False when the torso could not be located (all person pixels are UNKNOWN).
        class_weight: Weight the multiclass hint received in [0..1] (0 = not used).
        class_age_ms: Age of the multiclass mask relative to this pose frame, or None.
        label_ms: Time spent labelling in milliseconds.
    """

    timestamp_ms: int
    labels: np.ndarray
    confidence: np.ndarray
    part_visibility: np.ndarray
    valid: bool
    class_weight: float = 0.0
    class_age_ms: float | None = None
    label_ms: float = 0.0


def landmarks_to_pixels(image_landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map normalized (N, >=2) landmarks to pixel-index coordinates (pixel centres at integers)."""
    out = np.empty((image_landmarks.shape[0], 2), dtype=np.float32)
    out[:, 0] = image_landmarks[:, 0] * float(width) - 0.5
    out[:, 1] = image_landmarks[:, 1] * float(height) - 0.5
    return out


@dataclass(frozen=True)
class _LimbSpec:
    part: BodyPart
    segments: tuple[tuple[int, int], ...]  # landmark index pairs
    radius_scale: float
    vis_indices: tuple[int, ...]


_LIMB_SPECS: tuple[_LimbSpec, ...] = (
    _LimbSpec(BodyPart.LEFT_UPPER_ARM, ((LEFT_SHOULDER, LEFT_ELBOW),), 0.16, (LEFT_SHOULDER, LEFT_ELBOW)),
    _LimbSpec(
        BodyPart.RIGHT_UPPER_ARM, ((RIGHT_SHOULDER, RIGHT_ELBOW),), 0.16, (RIGHT_SHOULDER, RIGHT_ELBOW)
    ),
    _LimbSpec(BodyPart.LEFT_FOREARM, ((LEFT_ELBOW, LEFT_WRIST),), 0.13, (LEFT_ELBOW, LEFT_WRIST)),
    _LimbSpec(BodyPart.RIGHT_FOREARM, ((RIGHT_ELBOW, RIGHT_WRIST),), 0.13, (RIGHT_ELBOW, RIGHT_WRIST)),
    _LimbSpec(
        BodyPart.LEGS,
        (
            (LEFT_HIP, LEFT_KNEE),
            (RIGHT_HIP, RIGHT_KNEE),
            (LEFT_KNEE, LEFT_ANKLE),
            (RIGHT_KNEE, RIGHT_ANKLE),
        ),
        0.20,
        (LEFT_KNEE, RIGHT_KNEE),
    ),
)


class BodyPartLabeler:
    """Confidence-aware, pose-guided body-part labelling of person-mask pixels.

    Per person pixel and per available part, a cost is computed:
        cost = normalized distance to the part's 2D bone capsule
             + depth term (a limb behind the torso costs more, a limb in front costs less)
             + optional multiclass hints (face/hair -> head, skin -> not torso, ...)
             - hysteresis bonus for last frame's label at that pixel.
    The cheapest part wins; confidence comes from the margin to the second-cheapest part, the part's
    landmark visibility and the person-mask probability. Pixels whose best cost exceeds `max_part_cost`
    become UNKNOWN. Parts whose landmarks are not visible are excluded instead of guessed.
    """

    TORSO_INSIDE_COST = 0.55

    def __init__(self, config: SegmentationConfig | None = None) -> None:
        self.cfg = config or SegmentationConfig()
        self._prev_labels: np.ndarray | None = None
        self._poly_buf: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_labels = None

    def label(
        self,
        person_mask: np.ndarray,
        landmarks_px: np.ndarray,
        visibility: np.ndarray,
        depth_m: np.ndarray,
        class_mask: np.ndarray | None = None,
        class_weight: float = 0.0,
        timestamp_ms: int = 0,
        class_age_ms: float | None = None,
    ) -> BodyPartMap:
        """Label person pixels.

        Args:
            person_mask: (H, W) uint8 person probability in [0..255] (pose model's mask).
            landmarks_px: (33, 2) landmark positions in this mask's pixel-index coordinates.
            visibility: (33,) landmark visibility in [0..1].
            depth_m: (33,) per-landmark depth, smaller = closer to the camera (MediaPipe world z).
            class_mask: Optional (H, W) uint8 `SegClass` mask (may be older than the pose).
            class_weight: Trust in `class_mask` in [0..1]; 0 disables class hints.
        """
        t0 = time.perf_counter()
        if person_mask.ndim != 2:
            raise ValueError(f"person_mask must be 2D, got {person_mask.shape}")
        h, w = person_mask.shape
        labels = np.zeros((h, w), dtype=np.uint8)
        confidence = np.zeros((h, w), dtype=np.float32)
        part_vis = np.zeros((NUM_BODY_PARTS,), dtype=np.float32)
        cfg = self.cfg

        person_prob = person_mask.astype(np.float32).ravel() * (1.0 / 255.0)
        idx = np.flatnonzero(person_prob >= cfg.person_threshold)
        if idx.size == 0:
            self._prev_labels = labels
            return BodyPartMap(timestamp_ms, labels, confidence, part_vis, False, 0.0, class_age_ms, _ms(t0))

        lm = np.asarray(landmarks_px, dtype=np.float32)
        vis = np.asarray(visibility, dtype=np.float32)
        z = np.asarray(depth_m, dtype=np.float32)
        scale = self._body_scale(lm, vis)
        if scale is None:
            labels.ravel()[idx] = BodyPart.UNKNOWN
            self._prev_labels = labels
            return BodyPartMap(timestamp_ms, labels, confidence, part_vis, False, 0.0, class_age_ms, _ms(t0))

        py = (idx // w).astype(np.float32)
        px = (idx % w).astype(np.float32)
        n = idx.size
        costs = np.full((len(_SCORED_PARTS), n), np.inf, dtype=np.float32)
        row = _PART_ROW

        # --- torso: signed distance to the shoulder/hip quad.
        ls, rs, lh, rh = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER], lm[LEFT_HIP], lm[RIGHT_HIP]
        sw = float(np.linalg.norm(ls - rs))
        torso_out = np.minimum(self._torso_outside_distance(h, w, (ls, rs, rh, lh)).ravel()[idx], 1e4)
        side_widen = max(0.0, 0.5 * scale - 0.5 * sw)  # polygon collapses when turned sideways
        costs[row[BodyPart.TORSO]] = self.TORSO_INSIDE_COST + np.maximum(torso_out - side_widen, 0.0) / (
            0.12 * scale
        )
        part_vis[BodyPart.TORSO] = min(vis[LEFT_SHOULDER], vis[RIGHT_SHOULDER])

        # --- all capsules in ONE broadcast batch. Few large numpy calls instead of many small ones
        # matters: in the live app the render thread competes for the GIL (measured 2026-12-08).
        caps = self._capsules(lm, vis, z, scale, part_vis)
        a = np.array([c[1] for c in caps], dtype=np.float32)  # (K, 2)
        b = np.array([c[2] for c in caps], dtype=np.float32)
        ab = b - a
        denom = np.maximum(np.sum(ab * ab, axis=1), 1e-9)[:, None]
        tt = np.clip(
            ((px[None, :] - a[:, :1]) * ab[:, :1] + (py[None, :] - a[:, 1:]) * ab[:, 1:]) / denom, 0.0, 1.0
        )
        dist = np.hypot(px[None, :] - (a[:, :1] + tt * ab[:, :1]), py[None, :] - (a[:, 1:] + tt * ab[:, 1:]))

        # Rows 0 and 1 are the torso axes (shoulder line, spine) used only for torso-surface depth.
        u, v = tt[0], tt[1]
        z_top = z[RIGHT_SHOULDER] + u * (z[LEFT_SHOULDER] - z[RIGHT_SHOULDER])
        z_bot = z[RIGHT_HIP] + u * (z[LEFT_HIP] - z[RIGHT_HIP])
        z_torso = z_top + v * (z_bot - z_top)

        if len(caps) > 2:
            body = caps[2:]
            za = np.array([c[3] for c in body], dtype=np.float32)[:, None]
            zb = np.array([c[4] for c in body], dtype=np.float32)[:, None]
            radius = np.array([c[5] for c in body], dtype=np.float32)[:, None]
            extra = np.array([c[6] for c in body], dtype=np.float32)[:, None]
            depth_w = np.array([c[7] for c in body], dtype=np.float32)[:, None]
            z_seg = za + tt[2:] * (zb - za)
            rel = np.clip((z_seg - z_torso[None, :]) / self.cfg.depth_separation_m, -1.0, 1.0)
            cap_cost = dist[2:] / radius + extra + depth_w * rel
            rows = [c[0] for c in body]  # grouped by part, so reduceat takes the min per part
            starts = [i for i, r in enumerate(rows) if i == 0 or rows[i - 1] != r]
            per_part = np.minimum.reduceat(cap_cost, starts, axis=0)
            costs[[rows[s] for s in starts]] = per_part

        # --- multiclass hints (already age/motion weighted by the caller).
        if class_mask is not None and class_weight > 0.0 and class_mask.shape == person_mask.shape:
            self._apply_class_hints(costs, row, class_mask.ravel()[idx], class_weight)
            bg = class_mask.ravel()[idx] == SegClass.BACKGROUND
            person_prob_px = person_prob[idx] * np.where(bg, 1.0 - 0.5 * class_weight, 1.0)
        else:
            class_weight = 0.0
            person_prob_px = person_prob[idx]

        # --- hysteresis: prefer last frame's label where costs are nearly tied.
        if cfg.label_hysteresis > 0.0 and self._prev_labels is not None and self._prev_labels.shape == (h, w):
            prev_rows = _PART_ROW_LUT[self._prev_labels.ravel()[idx]]
            hit = np.flatnonzero(prev_rows >= 0)
            costs[prev_rows[hit], hit] -= cfg.label_hysteresis

        # --- assignment with margin-based confidence.
        best_row = np.argmin(costs, axis=0)
        cols = np.arange(n)
        best = costs[best_row, cols]
        if costs.shape[0] > 1:
            second = np.partition(costs, 1, axis=0)[1]
        else:
            second = np.full(n, np.inf, dtype=np.float32)
        margin = np.where(np.isfinite(second), second - best, cfg.margin_scale)
        part_ids = np.asarray([int(p) for p in _SCORED_PARTS], dtype=np.uint8)[best_row]
        conf = np.clip(margin / cfg.margin_scale, 0.0, 1.0) * part_vis[part_ids] * person_prob_px
        unknown = ~np.isfinite(best) | (best > cfg.max_part_cost)
        part_ids = np.where(unknown, np.uint8(BodyPart.UNKNOWN), part_ids)
        conf = np.where(unknown, 0.0, conf)

        labels.ravel()[idx] = part_ids
        confidence.ravel()[idx] = conf.astype(np.float32)
        self._prev_labels = labels
        return BodyPartMap(
            timestamp_ms, labels, confidence, part_vis, True, float(class_weight), class_age_ms, _ms(t0)
        )

    # ------------------------------------------------------------------ helpers
    def _capsules(
        self, lm: np.ndarray, vis: np.ndarray, z: np.ndarray, scale: float, part_vis: np.ndarray
    ) -> list[tuple[int, np.ndarray, np.ndarray, float, float, float, float, float]]:
        """Capsule table: (cost row, a, b, z_a, z_b, radius, extra cost, depth weight) per segment.

        The first two entries are the torso axes (shoulder line, spine) used for torso depth only.
        Segments of the same part are adjacent. Also fills `part_vis` for available parts.
        """
        cfg = self.cfg
        rs, ls, rh, lh = lm[RIGHT_SHOULDER], lm[LEFT_SHOULDER], lm[RIGHT_HIP], lm[LEFT_HIP]
        shoulder_mid = 0.5 * (ls + rs)
        caps: list[tuple[int, np.ndarray, np.ndarray, float, float, float, float, float]] = [
            (-1, rs, ls, 0.0, 0.0, 1.0, 0.0, 0.0),
            (-1, shoulder_mid, 0.5 * (rh + lh), 0.0, 0.0, 1.0, 0.0, 0.0),
        ]
        dw = cfg.depth_weight
        for spec in _LIMB_SPECS:
            pv = float(np.min(vis[list(spec.vis_indices)]))
            if pv < cfg.min_part_visibility:
                continue
            part_vis[spec.part] = pv
            for i_a, i_b in spec.segments:
                caps.append(
                    (
                        _PART_ROW[spec.part],
                        lm[i_a],
                        lm[i_b],
                        float(z[i_a]),
                        float(z[i_b]),
                        spec.radius_scale * scale,
                        self._vis_penalty(pv),
                        dw,
                    )
                )
        for part, wrist, index, pinky in (
            (BodyPart.LEFT_HAND, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY),
            (BodyPart.RIGHT_HAND, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY),
        ):
            pv = float(min(vis[wrist], 0.5 * (vis[index] + vis[pinky])))
            if pv < cfg.min_part_visibility:
                continue
            part_vis[part] = pv
            knuckles = 0.5 * (lm[index] + lm[pinky])
            tip = lm[wrist] + 1.4 * (knuckles - lm[wrist])
            radius = max(0.07 * scale, 0.8 * float(np.linalg.norm(knuckles - lm[wrist])))
            z_tip = float(z[wrist] + 1.4 * (0.5 * (z[index] + z[pinky]) - z[wrist]))
            caps.append(
                (_PART_ROW[part], lm[wrist], tip, float(z[wrist]), z_tip, radius, self._vis_penalty(pv), dw)
            )
        if min(vis[MOUTH_LEFT], vis[MOUTH_RIGHT]) >= cfg.min_part_visibility:
            mouth = 0.5 * (lm[MOUTH_LEFT] + lm[MOUTH_RIGHT])
            part_vis[BodyPart.NECK] = min(vis[MOUTH_LEFT], vis[MOUTH_RIGHT])
            caps.append((_PART_ROW[BodyPart.NECK], shoulder_mid, mouth, 0.0, 0.0, 0.16 * scale, 0.0, 0.0))
        head = self._head_center(lm, vis)
        if head is not None:
            centre, hv = head
            up = centre - shoulder_mid
            up_len = float(np.linalg.norm(up))
            top = centre + (up / up_len) * 0.25 * scale if up_len > 1e-3 else centre
            part_vis[BodyPart.HEAD] = hv
            caps.append((_PART_ROW[BodyPart.HEAD], centre, top, 0.0, 0.0, 0.28 * scale, 0.0, 0.0))
        return caps

    def _body_scale(self, lm: np.ndarray, vis: np.ndarray) -> float | None:
        """Reference body size in pixels that does not collapse when the person turns sideways."""
        if min(vis[LEFT_SHOULDER], vis[RIGHT_SHOULDER]) < self.cfg.min_part_visibility:
            return None
        sw = float(np.linalg.norm(lm[LEFT_SHOULDER] - lm[RIGHT_SHOULDER]))
        torso_len = float(
            np.linalg.norm(
                0.5 * (lm[LEFT_SHOULDER] + lm[RIGHT_SHOULDER]) - 0.5 * (lm[LEFT_HIP] + lm[RIGHT_HIP])
            )
        )
        hips_ok = min(vis[LEFT_HIP], vis[RIGHT_HIP]) >= 0.3
        scale = max(sw, 0.62 * torso_len) if hips_ok else sw
        if scale < 4.0:
            ears = float(np.linalg.norm(lm[LEFT_EAR] - lm[RIGHT_EAR]))
            scale = max(scale, 2.5 * ears)
        return scale if scale >= 4.0 else None

    def _torso_outside_distance(self, h: int, w: int, quad: tuple[np.ndarray, ...]) -> np.ndarray:
        if self._poly_buf is None or self._poly_buf.shape != (h, w):
            self._poly_buf = np.zeros((h, w), dtype=np.uint8)
        buf = self._poly_buf
        buf.fill(255)
        pts = np.round(np.stack(quad)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(buf, [pts], 0)
        return cv2.distanceTransform(buf, cv2.DIST_L2, 3)

    def _vis_penalty(self, visibility: float) -> float:
        """Extra cost for weakly visible parts: they may only claim pixels close to their bone."""
        lo, hi = self.cfg.min_part_visibility, self.cfg.full_part_visibility
        if visibility >= hi or hi <= lo:
            return 0.0
        return self.cfg.low_visibility_penalty * (hi - visibility) / (hi - lo)

    def _head_center(self, lm: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, float] | None:
        thr = self.cfg.min_part_visibility
        if min(vis[LEFT_EAR], vis[RIGHT_EAR]) >= thr:
            return 0.5 * (lm[LEFT_EAR] + lm[RIGHT_EAR]), float(min(vis[LEFT_EAR], vis[RIGHT_EAR]))
        if vis[NOSE] >= thr:
            return lm[NOSE].copy(), float(vis[NOSE])
        return None

    @staticmethod
    def _apply_class_hints(
        costs: np.ndarray, row: dict[BodyPart, int], cls: np.ndarray, weight: float
    ) -> None:
        face_or_hair = ((cls == SegClass.HAIR) | (cls == SegClass.FACE_SKIN)).astype(np.float32)
        skin = (cls == SegClass.BODY_SKIN).astype(np.float32)
        clothes = (cls == SegClass.CLOTHES).astype(np.float32)
        head, neck = row[BodyPart.HEAD], row[BodyPart.NECK]
        # Face/hair pixels are expensive for every part except head and neck.
        costs += (1.5 * weight) * face_or_hair[None, :]
        costs[[head, neck]] -= (1.5 * weight) * face_or_hair[None, :]
        # No "clothes -> not head" rule: headscarves, hoods and hats are clothes ON the head
        # (measured on the Stage 0 recording: that rule turned a headscarf into UNKNOWN pixels).
        costs[head] += weight * (0.6 * skin - 0.4 * face_or_hair)
        costs[row[BodyPart.TORSO]] += 0.35 * weight * skin
        costs[[row[BodyPart.LEFT_HAND], row[BodyPart.RIGHT_HAND]]] += (0.5 * weight) * clothes[None, :]


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# --------------------------------------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class SegmentationSnapshot:
    """Latest outputs for consumers on other threads (renderer, debug view, evaluation)."""

    parts: BodyPartMap | None
    classes: SegmentationResult | None
    frame_rgb: np.ndarray | None  # the inference-resolution frame the part map was computed on
    person_mask: np.ndarray | None = None  # pose model's person mask for the same frame
    landmarks_px: np.ndarray | None = None  # (33, 2) landmarks in mask pixel coordinates


class SegmentationPipeline:
    """Runs class segmentation (async) and part labelling (per pose frame) from the inference thread."""

    _MOTION_JOINTS = (
        NOSE,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_ELBOW,
        RIGHT_ELBOW,
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_HIP,
        RIGHT_HIP,
    )

    def __init__(self, config: SegmentationConfig, segmenter: PersonSegmenter | None) -> None:
        self.cfg = config
        self.labeler = BodyPartLabeler(config)
        self._segmenter = segmenter
        self._worker = SegmentationWorker(segmenter) if (segmenter and config.schedule == "thread") else None
        self._inline_latest: SegmentationResult | None = None
        self._inline_ms: collections.deque[float] = collections.deque(maxlen=240)
        self._frame_counter = 0
        self._history: collections.deque[tuple[int, np.ndarray, np.ndarray]] = collections.deque(maxlen=24)
        self._lock = threading.Lock()
        self._snapshot = SegmentationSnapshot(None, None, None)
        self._label_ms: collections.deque[float] = collections.deque(maxlen=240)

    @property
    def schedule(self) -> str:
        return "geometry-only" if self._segmenter is None else self.cfg.schedule

    def start(self) -> None:
        if self._worker is not None:
            self._worker.start()

    def close(self) -> None:
        if self._worker is not None:
            self._worker.stop()
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None

    def reset(self) -> None:
        self.labeler.reset()
        self._history.clear()

    def process(
        self,
        frame_rgb: np.ndarray,
        pose: PoseResult | None,
        timestamp_ms: int,
        full_frame_bgr: np.ndarray | None = None,
    ) -> BodyPartMap | None:
        """Called by the inference thread after pose estimation on the same `frame_rgb`.

        `full_frame_bgr` (the capture-resolution frame) enables the person crop for the class model.
        """
        classes = self._update_classes(frame_rgb, pose, timestamp_ms, full_frame_bgr)
        parts: BodyPartMap | None = None
        lm_px: np.ndarray | None = None
        mask: np.ndarray | None = None
        if pose is not None and pose.segmentation_mask is not None:
            mask = pose.segmentation_mask
            h, w = mask.shape[:2]
            lm_px = landmarks_to_pixels(pose.image_landmarks, w, h)
            self._history.append((int(timestamp_ms), lm_px, pose.visibility))
            class_mask, weight, age_ms = self._class_hint(
                classes, timestamp_ms, lm_px, pose.visibility, (h, w)
            )
            parts = self.labeler.label(
                mask,
                lm_px,
                pose.visibility,
                pose.world_landmarks[:, 2],
                class_mask=class_mask,
                class_weight=weight,
                timestamp_ms=int(timestamp_ms),
                class_age_ms=age_ms,
            )
            self._label_ms.append(parts.label_ms)
        with self._lock:
            self._snapshot = SegmentationSnapshot(parts, classes, frame_rgb, mask, lm_px)
        return parts

    def snapshot(self) -> SegmentationSnapshot:
        with self._lock:
            return self._snapshot

    def stats(self) -> dict[str, float]:
        """Timing and scheduling counters (milliseconds / counts)."""
        if self._worker is not None:
            seg_p50, seg_p95 = self._worker.stats()
            processed, dropped = self._worker.processed, self._worker.dropped
        else:
            seg_p50, seg_p95 = _percentiles(list(self._inline_ms))
            processed, dropped = len(self._inline_ms), 0
        lab_p50, lab_p95 = _percentiles(list(self._label_ms))
        return {
            "seg_p50_ms": seg_p50,
            "seg_p95_ms": seg_p95,
            "seg_processed": float(processed),
            "seg_dropped": float(dropped),
            "label_p50_ms": lab_p50,
            "label_p95_ms": lab_p95,
        }

    def class_input(
        self, frame_rgb: np.ndarray, pose: PoseResult, full_frame_bgr: np.ndarray | None
    ) -> tuple[np.ndarray, RoiMapping | None]:
        """Image for the class model: a person crop from the full frame, or the inference frame."""
        if not self.cfg.roi_crop or full_frame_bgr is None:
            return frame_rgb, None
        full_h, full_w = full_frame_bgr.shape[:2]
        box = person_roi(pose.image_landmarks, pose.visibility, full_w, full_h, pad=self.cfg.roi_pad)
        if box is None:
            return frame_rgb, None
        x0, y0, x1, y1 = box
        size = self.cfg.roi_size
        crop = cv2.resize(full_frame_bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (box, (full_w, full_h), frame_rgb.shape[:2])

    def _update_classes(
        self,
        frame_rgb: np.ndarray,
        pose: PoseResult | None,
        timestamp_ms: int,
        full_frame_bgr: np.ndarray | None,
    ) -> SegmentationResult | None:
        if self._segmenter is None:
            return None
        if pose is not None:  # no pose -> no part map, so the expensive class model is skipped
            image, mapping = self.class_input(frame_rgb, pose, full_frame_bgr)
            if self._worker is not None:
                self._worker.submit(image, timestamp_ms, mapping)
            else:
                self._frame_counter += 1
                if (self._frame_counter - 1) % self.cfg.inline_every_n == 0:
                    result = self._segmenter.process(image, timestamp_ms)
                    if result is not None:
                        self._inline_ms.append(result.infer_ms)
                        self._inline_latest = map_roi_result(result, mapping) if mapping else result
        if self._worker is not None:
            return self._worker.latest()
        return self._inline_latest

    def _class_hint(
        self,
        classes: SegmentationResult | None,
        timestamp_ms: int,
        lm_px: np.ndarray,
        visibility: np.ndarray,
        shape: tuple[int, int],
    ) -> tuple[np.ndarray | None, float, float | None]:
        """Return (class mask, trust weight, age ms); trust decays with age and body motion since then."""
        if classes is None:
            return None, 0.0, None
        age_ms = float(timestamp_ms - classes.timestamp_ms)
        weight = class_hint_weight(
            age_ms, self._motion_since(classes.timestamp_ms, lm_px, visibility), self.cfg
        )
        mask = classes.class_mask
        if mask.shape != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return mask, weight, age_ms

    def _motion_since(self, then_ms: int, lm_now: np.ndarray, vis_now: np.ndarray) -> float | None:
        """Largest 2D displacement (pixels) of key joints between the class frame and now."""
        for ts, lm_then, vis_then in reversed(self._history):
            if abs(ts - then_ms) <= 2:
                joints = list(self._MOTION_JOINTS)
                ok = np.minimum(vis_now[joints], vis_then[joints]) >= self.cfg.min_part_visibility
                if not np.any(ok):
                    return None
                disp = np.linalg.norm(lm_now[joints] - lm_then[joints], axis=1)
                return float(np.max(disp[ok]))
        return None


def class_hint_weight(age_ms: float, motion_px: float | None, cfg: SegmentationConfig) -> float:
    """Trust in a (possibly stale) class mask: decays with age and with body motion since its frame."""
    if age_ms < 0.0 or age_ms > cfg.class_max_age_s * 1000.0 or motion_px is None:
        return 0.0
    w_age = math.exp(-(age_ms / 1000.0) / max(cfg.class_age_tau_s, 1e-3))
    w_motion = math.exp(-motion_px / max(cfg.class_motion_scale_px, 1e-3))
    return float(np.clip(w_age * w_motion, 0.0, 1.0))


def create_segmentation_pipeline(cfg: dict[str, Any]) -> SegmentationPipeline | None:
    """Build the pipeline from the merged config, or None when `segmentation.enabled` is false."""
    seg_cfg = SegmentationConfig.from_dict(cfg.get("segmentation"))
    if not seg_cfg.enabled:
        return None
    if not bool(cfg.get("pose", {}).get("segmentation", False)):
        raise ValueError("segmentation.enabled requires pose.segmentation: true (the person mask)")
    segmenter = MediaPipeMulticlassSegmenter(seg_cfg.model) if seg_cfg.use_class_model else None
    return SegmentationPipeline(seg_cfg, segmenter)


# --------------------------------------------------------------------------------------------- debug
def colorize_classes(class_mask: np.ndarray) -> np.ndarray:
    """(H, W) SegClass mask -> (H, W, 3) BGR debug image."""
    img = CLASS_COLORS_BGR[np.clip(class_mask, 0, NUM_SEG_CLASSES - 1)]
    img[class_mask == CLASS_NO_DATA] = 0
    return img


def colorize_parts(labels: np.ndarray, confidence: np.ndarray | None = None) -> np.ndarray:
    """(H, W) BodyPart labels -> BGR debug image; brightness follows confidence when given."""
    img = PART_COLORS_BGR[np.clip(labels, 0, NUM_BODY_PARTS - 1)].astype(np.float32)
    if confidence is not None:
        shade = 0.25 + 0.75 * np.clip(confidence, 0.0, 1.0)
        shade = np.where(labels == BodyPart.UNKNOWN, 1.0, shade)
        img *= shade[..., None]
    return img.astype(np.uint8)


def arm_hand_mask(parts: BodyPartMap, min_confidence: float = 0.5) -> np.ndarray:
    """(H, W) bool: pixels confidently labelled as an arm or hand (for later occlusion stages)."""
    ids = np.isin(parts.labels, [int(p) for p in _ARM_HAND_PARTS])
    return ids & (parts.confidence >= min_confidence)


def _put_label(img: np.ndarray, text: str, y: int = 18) -> None:
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def compose_debug_panels(snapshot: SegmentationSnapshot, scale: int = 2) -> np.ndarray | None:
    """2x2 BGR debug grid: webcam | BEFORE person mask | AFTER classes | AFTER body parts."""
    if snapshot.frame_rgb is None:
        return None
    frame = cv2.cvtColor(snapshot.frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]
    size = (w * scale, h * scale)

    def up(img: np.ndarray, nearest: bool = True) -> np.ndarray:
        return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

    cam = up(frame, nearest=False)
    if snapshot.landmarks_px is not None:
        for x, y in snapshot.landmarks_px[:25]:
            cv2.circle(cam, (int((x + 0.5) * scale), int((y + 0.5) * scale)), 3, (0, 255, 255), -1)
    _put_label(cam, "webcam (inference res) + landmarks")

    before = (up(frame, nearest=False) * 0.35).astype(np.uint8)
    if snapshot.person_mask is not None:
        m = up(snapshot.person_mask, nearest=False).astype(np.float32)[..., None] / 255.0
        before = (before * (1.0 - m) + np.array([60, 200, 60], np.float32) * m).astype(np.uint8)
        _put_label(before, "BEFORE: pose person mask (1 class)")
    else:
        _put_label(before, "BEFORE: no person mask")

    if snapshot.classes is not None:
        classes = cv2.addWeighted(
            up(frame, False), 0.35, up(colorize_classes(snapshot.classes.class_mask)), 0.65, 0
        )
        age = ""
        if snapshot.parts is not None and snapshot.parts.class_age_ms is not None:
            age = f" age {snapshot.parts.class_age_ms:.0f}ms w={snapshot.parts.class_weight:.2f}"
        _put_label(classes, "AFTER: multiclass" + age)
    else:
        classes = (up(frame, False) * 0.35).astype(np.uint8)
        _put_label(classes, "AFTER: multiclass OFF / not ready")
    _put_label(classes, "hair skin face clothes other", y=size[1] - 8)

    if snapshot.parts is not None:
        parts_img = colorize_parts(snapshot.parts.labels, snapshot.parts.confidence)
        person = (snapshot.parts.labels != BodyPart.NONE)[..., None]
        blend = np.where(person, parts_img, (frame * 0.35).astype(np.uint8))
        parts_up = up(blend)
        person_px = int(np.count_nonzero(person))
        unknown = int(np.count_nonzero(snapshot.parts.labels == BodyPart.UNKNOWN))
        _put_label(parts_up, f"AFTER: body parts (unknown {100.0 * unknown / max(person_px, 1):.0f}%)")
    else:
        parts_up = (up(frame, False) * 0.35).astype(np.uint8)
        _put_label(parts_up, "AFTER: body parts - no pose")
    _put_label(parts_up, "torso armL armR foreL foreR handL handR neck head legs ?", y=size[1] - 8)
    return np.vstack([np.hstack([cam, before]), np.hstack([classes, parts_up])])
