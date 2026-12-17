"""BodyModel (Phase 1): converts raw MediaPipe landmarks into the project's coordinate system.

Conventions (see docs/06 and .agents/rules/30-geometry-conventions.md):
- Frames are horizontally flipped ONCE in FrameSource (mirror space) before inference.
- Project world space: meters, right-handed, +X = screen right, +Y = up, +Z = toward camera.
- MediaPipe world space: meters, hip-center origin, +X = screen right, +Y = down, +Z = away.
  Converting via (x, -y, -z) maps to project space while preserving right-handedness (det = +1).
- In mirror space facing the camera, MediaPipe index 12 (RIGHT_SHOULDER) sits on screen-left
  (-X) and index 11 (LEFT_SHOULDER) sits on screen-right (+X).
- Yaw is rotation about +Y in radians: 0 = facing camera, positive = turned toward screen right.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tryon.filters import OneEuroFilter
from tryon.pose import PoseResult

log = logging.getLogger(__name__)

# MediaPipe Pose landmark indices used by this project.
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
)

# Calibration needs only the shoulders (a laptop camera often sees no hips, wrists or knees). Every
# other segment is measured only in frames where its joints are really visible; segments never seen
# are estimated in proportion to the measured shoulder width (D-040).
_CALIBRATION_REQUIRED = (LEFT_SHOULDER, RIGHT_SHOULDER)
# limb segments: (field, ((joint_a, joint_b) per side)); a side counts when both its joints are visible
_LIMB_SEGMENTS = (
    ("upper_arm_m", ((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW))),
    ("forearm_m", ((LEFT_ELBOW, LEFT_WRIST), (RIGHT_ELBOW, RIGHT_WRIST))),
    ("thigh_m", ((LEFT_HIP, LEFT_KNEE), (RIGHT_HIP, RIGHT_KNEE))),
    ("shin_m", ((LEFT_KNEE, LEFT_ANKLE), (RIGHT_KNEE, RIGHT_ANKLE))),
)
# Average adult proportions used when nothing is calibrated (also garments.skeleton's default body).
DEFAULT_BODY_SEGMENTS_M = {
    "shoulder_width_m": 0.38,
    "hip_width_m": 0.30,
    "torso_length_m": 0.50,
    "upper_arm_m": 0.28,
    "forearm_m": 0.25,
    "thigh_m": 0.43,
    "shin_m": 0.41,
}
MIN_SEGMENT_SAMPLES = 5  # frames a segment must be seen in to count as measured
# Plausibility guards (D-040). MediaPipe's metric world landmarks can be scaled wrong as a whole when
# the person sits close to the camera (measured live: shoulders 0.21 m, hips 0.12 m, every segment
# ~0.6x). Proportions stay right, so all measured lengths are rescaled together into this range.
SHOULDER_SPAN_RANGE_M = (0.28, 0.46)  # adult shoulder-joint span
# torso outline width at chest height / shoulder-joint span; outside = arms merged or bad mask
CHEST_RATIO_RANGE = (0.85, 1.35)
# outline hip width / hip-joint span; seated, the hip-level outline includes arms/lap (2.6 measured)
HIP_WIDTH_RATIO_RANGE = (1.0, 2.0)
# Generous adult limits per segment. Outside them the number is a tracking error (seen live: torso
# 1.63 m, thigh 1.22 m when calibrating with the body partly out of view).
SEGMENT_RANGE_M = {
    "shoulder_width_m": (0.27, 0.47),
    "hip_width_m": (0.15, 0.45),
    "torso_length_m": (0.35, 0.70),
    "upper_arm_m": (0.20, 0.42),
    "forearm_m": (0.18, 0.36),
    "thigh_m": (0.30, 0.60),
    "shin_m": (0.28, 0.55),
}


def impossible_segments(values: dict[str, float]) -> list[str]:
    """Segments whose length no adult has (NaN = not measured, which is fine)."""
    return [
        f
        for f, (lo, hi) in SEGMENT_RANGE_M.items()
        if np.isfinite(values.get(f, math.nan)) and not lo <= values[f] <= hi
    ]


ASSUMED_HALF_DEPTH_M = 0.10  # used only while the chest depth could not be measured
WAIST_ROW = 0.65  # the waist is measured this fraction of the way from the shoulders to the hips
_DEPTH_FIELDS = (
    "chest_half_width_m",
    "waist_half_width_m",
    "hip_half_width_m",
    "neck_width_m",
    "chest_half_depth_m",
    "upper_arm_radius_m",
    "shoulder_rise_m",
)


@dataclass(frozen=True)
class BodyProfile:
    """Calibrated body segment lengths in meters (saved locally under data/cache/)."""

    shoulder_width_m: float
    hip_width_m: float
    torso_length_m: float
    upper_arm_m: float
    forearm_m: float
    thigh_m: float
    shin_m: float
    chest_width_ratio: float = 1.0  # measured mask chest width / shoulder joint span (backward-compatible)
    hip_width_ratio: float = 1.0  # measured outline hip width / hip-joint span; 1.0 = not measured
    # Read with the depth sensor (tryon.depth_body); 0 = not measured, then a proportion is assumed.
    chest_half_width_m: float = 0.0
    waist_half_width_m: float = 0.0
    hip_half_width_m: float = 0.0
    neck_width_m: float = 0.0
    chest_half_depth_m: float = 0.0
    upper_arm_radius_m: float = 0.0
    shoulder_rise_m: float = 0.0  # top of the shoulder above the shoulder joint

    def save(self, path: Path) -> None:
        """Persist calibrated measurements as JSON (local only)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BodyProfile | None:
        """Load calibrated measurements from JSON, or return None if absent/invalid."""
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            req = (
                "shoulder_width_m",
                "hip_width_m",
                "torso_length_m",
                "upper_arm_m",
                "forearm_m",
                "thigh_m",
                "shin_m",
            )
            kwargs = {k: float(data[k]) for k in req}
            bad = impossible_segments(kwargs)
            if bad:
                found = ", ".join(f"{f.removesuffix('_m')} {kwargs[f]:.2f} m" for f in bad)
                log.warning("Ignoring saved body profile %s: impossible %s. Press C again.", path, found)
                return None
            if "chest_width_ratio" in data:
                kwargs["chest_width_ratio"] = float(np.clip(float(data["chest_width_ratio"]), 0.85, 1.35))
            if "hip_width_ratio" in data:
                kwargs["hip_width_ratio"] = float(np.clip(float(data["hip_width_ratio"]), 1.0, 2.6))
            for name in _DEPTH_FIELDS:
                if name in data:
                    kwargs[name] = float(np.clip(float(data[name]), 0.0, 0.3))
            return cls(**kwargs)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            log.warning("Could not load body profile %s: %s", path, exc)
            return None


@dataclass(frozen=True)
class BodyShape:
    """Confidence-weighted live garment-fit scales derived from the tracked body."""

    chest_scale: float = 1.0
    waist_scale: float = 1.0
    hip_scale: float = 1.0
    shoulder_scale: float = 1.0
    confidence: float = 0.0
    arm_scale: float = 1.0
    leg_scale: float = 1.0


@dataclass(frozen=True)
class BodyMeasurements:
    """Confidence-weighted live body measurements in meters."""

    shoulder_width_m: float = 0.40
    chest_width_m: float = 0.44
    waist_width_m: float = 0.36
    hip_width_m: float = 0.30
    upper_arm_width_m: float = 0.11
    forearm_width_m: float = 0.09
    arm_length_m: float = 0.55
    thigh_width_m: float = 0.18
    calf_width_m: float = 0.12
    leg_length_m: float = 0.85
    confidence: float = 0.0


@dataclass(frozen=True)
class BodyState:
    """Smoothed, metric body state in project coordinates."""

    t: float  # seconds
    joints: np.ndarray  # (33, 3) float32 meters, project convention, smoothed
    visibility: np.ndarray  # (33,) float32 in [0..1]
    yaw: float  # radians, 0 = facing camera, + = turned toward screen right
    facing_front: bool
    root_screen_px: tuple[float, float]  # (x, y) pixels of hip center
    depth_m: float  # estimated distance from camera in meters
    mask: np.ndarray | None  # person segmentation mask (H, W) uint8 or None
    image_joints_px: np.ndarray  # (33, 2) float32 smoothed pixel coordinates
    hip_center: np.ndarray  # (3,) float32 meters
    shoulder_center: np.ndarray  # (3,) float32 meters
    neck: np.ndarray  # (3,) float32 meters
    spine: np.ndarray  # (3,) float32 meters
    tracking_confidence: float = 1.0  # 1.0 tracked/held, fades to 0.0 on loss
    shape: BodyShape = BodyShape()
    measurements: BodyMeasurements = BodyMeasurements()
    frame_size_px: tuple[int, int] = (0, 0)  # (width, height) of the frame image_joints_px refer to
    sensor_depth_m: float = 0.0  # torso distance read by the depth sensor; 0 = not available


def mp_world_to_project(world_landmarks: np.ndarray) -> np.ndarray:
    """Convert MediaPipe world coords (Y-down, +Z away) to project coords (Y-up, +Z toward camera)."""
    arr = np.asarray(world_landmarks, dtype=np.float32)
    out = arr.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def compute_focal_px(image_width_px: int, fov_horizontal_deg: float) -> float:
    """Compute horizontal pinhole focal length in pixels from image width and FOV (degrees)."""
    half_fov_rad = math.radians(fov_horizontal_deg) * 0.5
    return (image_width_px * 0.5) / math.tan(half_fov_rad)


def estimate_depth_m(
    shoulder_width_px: float,
    real_shoulder_width_m: float,
    focal_px: float,
    yaw_rad: float = 0.0,
    min_depth_m: float = 0.5,
    max_depth_m: float = 6.0,
) -> float:
    """Estimate approximate camera-to-body depth in meters with yaw foreshortening compensation."""
    if shoulder_width_px <= 1e-3:
        return max_depth_m
    cos_factor = max(abs(math.cos(yaw_rad)), 0.35)
    raw_z = focal_px * (real_shoulder_width_m * cos_factor) / shoulder_width_px
    return float(np.clip(raw_z, min_depth_m, max_depth_m))


def _point_in_frame(pt_px: np.ndarray, width_px: int, height_px: int, margin: float = 8.0) -> bool:
    return margin <= float(pt_px[0]) <= width_px - margin and margin <= float(pt_px[1]) <= height_px - margin


def estimate_depth_from_segments(
    joints_m: np.ndarray,
    img_px: np.ndarray,
    visibility: np.ndarray,
    focal_px: float,
    frame_w: int,
    frame_h: int,
    min_depth_m: float = 0.5,
    max_depth_m: float = 6.0,
) -> float | None:
    """Estimate yaw-invariant depth (m) from all visible, non-foreshortened body segments.

    Using vertical segments (torso, upper arms, thighs) alongside shoulders prevents depth from
    spiking when shoulders overlap during a 90-degree side turn.
    """
    hip_m = 0.5 * (joints_m[LEFT_HIP] + joints_m[RIGHT_HIP])
    sh_m = 0.5 * (joints_m[LEFT_SHOULDER] + joints_m[RIGHT_SHOULDER])
    hip_px = 0.5 * (img_px[LEFT_HIP] + img_px[RIGHT_HIP])
    sh_px = 0.5 * (img_px[LEFT_SHOULDER] + img_px[RIGHT_SHOULDER])
    torso_vis = min(
        float(visibility[LEFT_SHOULDER]),
        float(visibility[RIGHT_SHOULDER]),
        float(visibility[LEFT_HIP]),
        float(visibility[RIGHT_HIP]),
    )

    candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = [
        (sh_m, hip_m, sh_px, hip_px, torso_vis),
        (
            joints_m[LEFT_SHOULDER],
            joints_m[RIGHT_SHOULDER],
            img_px[LEFT_SHOULDER],
            img_px[RIGHT_SHOULDER],
            min(float(visibility[LEFT_SHOULDER]), float(visibility[RIGHT_SHOULDER])),
        ),
    ]
    for a, b in (
        (LEFT_SHOULDER, LEFT_ELBOW),
        (RIGHT_SHOULDER, RIGHT_ELBOW),
        (LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_ELBOW, RIGHT_WRIST),
        (LEFT_HIP, LEFT_KNEE),
        (RIGHT_HIP, RIGHT_KNEE),
    ):
        candidates.append(
            (joints_m[a], joints_m[b], img_px[a], img_px[b], min(float(visibility[a]), float(visibility[b])))
        )

    num_m = 0.0
    den_px = 0.0
    for a_m, b_m, a_px, b_px, vis in candidates:
        if vis < 0.40:
            continue
        if not (_point_in_frame(a_px, frame_w, frame_h) and _point_in_frame(b_px, frame_w, frame_h)):
            continue
        len_xy_m = math.hypot(float(a_m[0] - b_m[0]), float(a_m[1] - b_m[1]))
        len_px = math.hypot(float(a_px[0] - b_px[0]), float(a_px[1] - b_px[1]))
        # Skip foreshortened segments (e.g., overlapping shoulders at 90 deg).
        if len_xy_m < 0.08 or len_px < 12.0:
            continue
        weight = vis * (len_xy_m * len_xy_m)
        num_m += weight * len_xy_m
        den_px += weight * len_px

    if den_px <= 1e-3:
        return None
    raw_z = focal_px * (num_m / den_px)
    return float(np.clip(raw_z, min_depth_m, max_depth_m))


def compute_raw_yaw(
    joints_m: np.ndarray,
    visibility: np.ndarray,
    hip_blend_width_m: float = 0.12,
) -> float:
    """Compute raw yaw (radians) in [-pi, pi] from shoulder vector, blended with hips near 90 deg."""
    sh_vec = joints_m[LEFT_SHOULDER] - joints_m[RIGHT_SHOULDER]
    hip_vec = joints_m[LEFT_HIP] - joints_m[RIGHT_HIP]
    sh_yaw = math.atan2(-float(sh_vec[2]), float(sh_vec[0]))
    hip_yaw = math.atan2(-float(hip_vec[2]), float(hip_vec[0]))

    sh_vis = min(float(visibility[LEFT_SHOULDER]), float(visibility[RIGHT_SHOULDER]))
    hip_vis = min(float(visibility[LEFT_HIP]), float(visibility[RIGHT_HIP]))
    span_factor = min(abs(float(sh_vec[0])) / max(hip_blend_width_m, 1e-3), 1.0)
    w_sh = max(sh_vis * (0.35 + 0.65 * span_factor), 1e-3)
    w_hip = max(hip_vis * (1.0 - 0.7 * span_factor), 0.0)

    sin_sum = w_sh * math.sin(sh_yaw) + w_hip * math.sin(hip_yaw)
    cos_sum = w_sh * math.cos(sh_yaw) + w_hip * math.cos(hip_yaw)
    return math.atan2(sin_sum, cos_sum)


def unwrap_angle(angle_rad: float, ref_rad: float) -> float:
    """Shift `angle_rad` by multiples of 2*pi so it is closest to `ref_rad`."""
    delta = (angle_rad - ref_rad + math.pi) % (2.0 * math.pi) - math.pi
    return ref_rad + delta


def _derived_joints(joints_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute hip_center, shoulder_center, neck, and spine positions in meters."""
    hip_center = 0.5 * (joints_m[LEFT_HIP] + joints_m[RIGHT_HIP])
    shoulder_center = 0.5 * (joints_m[LEFT_SHOULDER] + joints_m[RIGHT_SHOULDER])
    spine = 0.5 * (hip_center + shoulder_center)
    neck = shoulder_center + 0.25 * (joints_m[NOSE] - shoulder_center)
    return (
        hip_center.astype(np.float32),
        shoulder_center.astype(np.float32),
        neck.astype(np.float32),
        spine.astype(np.float32),
    )


def _mask_scale(state: BodyState) -> tuple[float, float] | None:
    """(sx, sy): frame pixel -> mask pixel. MediaPipe returns the mask at inference resolution
    (e.g. 256 px wide) while image_joints_px are full-frame pixels."""
    if state.mask is None or state.mask.size == 0:
        return None
    mh, mw = state.mask.shape[:2]
    fw, fh = state.frame_size_px
    if fw > 0 and fh > 0:
        return mw / float(fw), mh / float(fh)
    # frame size unknown: only safe when the joints already fit inside the mask
    if float(np.max(state.image_joints_px[:, 0])) <= mw and float(np.max(state.image_joints_px[:, 1])) <= mh:
        return 1.0, 1.0
    return None


def _measure_mask_chest_ratio(state: BodyState) -> float | None:
    """Estimate actual torso width / shoulder-joint span from the segmentation mask."""
    if state.mask is None or state.mask.size == 0:
        return None
    mh, mw = state.mask.shape[:2]
    sh_l = state.image_joints_px[LEFT_SHOULDER]
    sh_r = state.image_joints_px[RIGHT_SHOULDER]
    hip_l = state.image_joints_px[LEFT_HIP]
    hip_r = state.image_joints_px[RIGHT_HIP]
    sh_span_px = abs(float(sh_l[0] - sh_r[0]))
    if sh_span_px < 20.0:
        return None
    # Sample mask width at chest level (30% down from shoulders toward hips).
    sh_y = 0.5 * (float(sh_l[1]) + float(sh_r[1]))
    hip_y = 0.5 * (float(hip_l[1]) + float(hip_r[1]))
    chest_y = sh_y + 0.30 * max(hip_y - sh_y, 60.0)
    scale = _mask_scale(state)
    if scale is None:
        return None
    scale_x, scale_y = scale
    row = int(np.clip(chest_y * scale_y, 0, mh - 1))
    # Torso only: the continuous outline run that contains the body centre. Arms held away from the
    # body are separate runs and are ignored; arms pressed against it make the run too wide, which is
    # rejected below instead of being clipped (a clipped 1.35 made T-shirts ~35 % too wide, D-041).
    on = state.mask[row] > 127
    cx = int(np.clip(0.5 * (float(sh_l[0]) + float(sh_r[0])) * scale_x, 0, mw - 1))
    if not on[cx]:
        return None
    left = cx - int(np.argmin(on[cx::-1])) + 1 if not on[: cx + 1].all() else 0
    right = cx + int(np.argmin(on[cx:])) - 1 if not on[cx:].all() else mw - 1
    if right - left < 10:
        return None
    ratio = (float(right - left) / max(scale_x, 1e-4)) / sh_span_px
    return ratio if CHEST_RATIO_RANGE[0] <= ratio <= CHEST_RATIO_RANGE[1] else None


def _measure_mask_hip_ratio(state: BodyState) -> float | None:
    """Real hip width (person outline) / hip-joint span. Only the outline piece that contains the
    hip centre is measured, so hands hanging beside the hips are not counted."""
    if state.mask is None or state.mask.size == 0:
        return None
    mh, mw = state.mask.shape[:2]
    hip_l = state.image_joints_px[LEFT_HIP]
    hip_r = state.image_joints_px[RIGHT_HIP]
    span_px = abs(float(hip_l[0] - hip_r[0]))
    if span_px < 15.0:
        return None
    scale = _mask_scale(state)
    if scale is None:
        return None
    sx, sy = scale
    cx = 0.5 * (float(hip_l[0]) + float(hip_r[0])) * sx
    row = int(np.clip(0.5 * (float(hip_l[1]) + float(hip_r[1])) * sy, 0, mh - 1))
    on = state.mask[row] > 127
    x = int(np.clip(round(cx), 0, mw - 1))
    if not on[x]:
        return None
    left = x
    while left > 0 and on[left - 1]:
        left -= 1
    right = x
    while right < mw - 1 and on[right + 1]:
        right += 1
    if left == 0 or right == mw - 1:
        return None  # outline leaves the frame: width unknown
    width_px = float(right - left) / max(sx, 1e-4)
    return float(np.clip(width_px / span_px, 1.0, 2.6))


def _mask_width_px_at_y(mask: np.ndarray, y_px: float, frame_w: int, frame_h: int) -> float | None:
    """Return the widest person-mask span at a full-frame y coordinate, in pixels."""
    if mask.ndim != 2 or mask.size == 0 or frame_w <= 0 or frame_h <= 0:
        return None
    mh, mw = mask.shape
    row = int(np.clip(round(y_px * mh / frame_h), 0, mh - 1))
    rows = mask[max(0, row - 1) : min(mh, row + 2)] > 127
    widths: list[float] = []
    for row_mask in rows:
        cols = np.flatnonzero(row_mask)
        if len(cols) >= 8:
            widths.append(float(cols[-1] - cols[0]) * frame_w / max(mw - 1, 1))
    return float(np.median(widths)) if widths else None


def estimate_body_shape(
    joints_m: np.ndarray,
    image_joints_px: np.ndarray,
    mask: np.ndarray | None,
    depth_m: float,
    frame_width_px: int,
    frame_height_px: int,
    focal_px: float,
    profile: BodyProfile | None,
) -> BodyShape:
    """Estimate live torso width scales without changing the cached garment mesh."""
    if profile is None:
        profile = BodyProfile(0.40, 0.30, 0.55, 0.30, 0.25, 0.40, 0.40)
    shoulder_m = float(np.linalg.norm(joints_m[LEFT_SHOULDER] - joints_m[RIGHT_SHOULDER]))
    hip_m = float(np.linalg.norm(joints_m[LEFT_HIP] - joints_m[RIGHT_HIP]))
    shoulder_scale = float(np.clip(shoulder_m / max(profile.shoulder_width_m, 1e-3), 0.75, 1.35))
    hip_scale = float(np.clip(hip_m / max(profile.hip_width_m, 1e-3), 0.75, 1.35))
    arm_scale = float(
        np.clip(
            0.5
            * (
                np.linalg.norm(joints_m[LEFT_SHOULDER] - joints_m[LEFT_WRIST])
                + np.linalg.norm(joints_m[RIGHT_SHOULDER] - joints_m[RIGHT_WRIST])
            )
            / max(profile.upper_arm_m + profile.forearm_m, 1e-3),
            0.80,
            1.25,
        )
    )
    leg_scale = float(
        np.clip(
            0.5
            * (
                np.linalg.norm(joints_m[LEFT_HIP] - joints_m[LEFT_ANKLE])
                + np.linalg.norm(joints_m[RIGHT_HIP] - joints_m[RIGHT_ANKLE])
            )
            / max(profile.thigh_m + profile.shin_m, 1e-3),
            0.80,
            1.25,
        )
    )
    fallback = BodyShape(
        chest_scale=shoulder_scale,
        waist_scale=0.5 * (shoulder_scale + hip_scale),
        hip_scale=hip_scale,
        shoulder_scale=shoulder_scale,
        confidence=0.25,
        arm_scale=arm_scale,
        leg_scale=leg_scale,
    )
    if mask is None or image_joints_px.shape[0] <= RIGHT_HIP or depth_m <= 0.0:
        return fallback

    sh_y = float(0.5 * (image_joints_px[LEFT_SHOULDER, 1] + image_joints_px[RIGHT_SHOULDER, 1]))
    hip_y = float(0.5 * (image_joints_px[LEFT_HIP, 1] + image_joints_px[RIGHT_HIP, 1]))
    torso_px = max(hip_y - sh_y, 30.0)
    widths_px = [
        _mask_width_px_at_y(mask, sh_y + torso_px * 0.30, frame_width_px, frame_height_px),
        _mask_width_px_at_y(mask, sh_y + torso_px * 0.55, frame_width_px, frame_height_px),
        _mask_width_px_at_y(mask, sh_y + torso_px * 0.82, frame_width_px, frame_height_px),
    ]
    if any(width is None or width < 12.0 for width in widths_px):
        return fallback
    chest_m, waist_m, hip_mask_m = [float(width) * depth_m / max(focal_px, 1e-3) for width in widths_px]
    return BodyShape(
        chest_scale=float(np.clip(chest_m / max(1.12 * profile.shoulder_width_m, 1e-3), 0.75, 1.35)),
        waist_scale=float(np.clip(waist_m / max(0.94 * profile.hip_width_m, 1e-3), 0.75, 1.35)),
        hip_scale=float(np.clip(hip_mask_m / max(profile.hip_width_m, 1e-3), 0.75, 1.35)),
        shoulder_scale=shoulder_scale,
        confidence=0.85,
        arm_scale=arm_scale,
        leg_scale=leg_scale,
    )


def predict_body_state(
    prev: BodyState | None,
    cur: BodyState | None,
    target_t_s: float,
    max_lead_s: float = 0.045,
) -> BodyState | None:
    """Gently extrapolate `cur` forward by up to `max_lead_s` seconds to compensate for pose latency."""
    if cur is None or prev is None or max_lead_s <= 0.0 or cur.tracking_confidence < 0.99:
        return cur
    dt_pose = cur.t - prev.t
    lead = target_t_s - cur.t
    if dt_pose < 0.005 or dt_pose > 0.25 or lead <= 0.001:
        return cur
    lead = min(lead, max_lead_s)
    frac = lead / dt_pose

    # Clamp per-joint velocity so sudden landmark noise never overshoots.
    dj = np.clip(cur.joints - prev.joints, -0.15, 0.15)
    dpx = np.clip(cur.image_joints_px - prev.image_joints_px, -60.0, 60.0)
    joints = (cur.joints + dj * frac).astype(np.float32)
    img_px = (cur.image_joints_px + dpx * frac).astype(np.float32)
    hip_c, sh_c, neck, spine = _derived_joints(joints)
    root_px_arr = 0.5 * (img_px[LEFT_HIP] + img_px[RIGHT_HIP])
    return BodyState(
        t=cur.t + lead,
        joints=joints,
        visibility=cur.visibility,
        yaw=cur.yaw + float(np.clip(cur.yaw - prev.yaw, -0.35, 0.35)) * frac,
        facing_front=cur.facing_front,
        root_screen_px=(float(root_px_arr[0]), float(root_px_arr[1])),
        depth_m=cur.depth_m + float(np.clip(cur.depth_m - prev.depth_m, -0.15, 0.15)) * frac,
        mask=cur.mask,
        image_joints_px=img_px,
        hip_center=hip_c,
        shoulder_center=sh_c,
        neck=neck,
        spine=spine,
        tracking_confidence=cur.tracking_confidence,
        shape=cur.shape,
        measurements=cur.measurements,
        frame_size_px=cur.frame_size_px,
    )


def blend_body_states(
    displayed: BodyState | None, target: BodyState | None, alpha: float
) -> BodyState | None:
    """Smoothly glide `displayed` toward `target` at 60 Hz (eliminates 30 Hz stair-stepping/jitter)."""
    if target is None:
        return None
    if displayed is None or alpha >= 0.999:
        return target
    a = float(np.clip(alpha, 0.01, 1.0))
    joints = ((1.0 - a) * displayed.joints + a * target.joints).astype(np.float32)
    img_px = ((1.0 - a) * displayed.image_joints_px + a * target.image_joints_px).astype(np.float32)
    hip_c, sh_c, neck, spine = _derived_joints(joints)
    root_px = 0.5 * (img_px[LEFT_HIP] + img_px[RIGHT_HIP])
    return BodyState(
        t=target.t,
        joints=joints,
        visibility=target.visibility,
        yaw=(1.0 - a) * displayed.yaw + a * target.yaw,
        facing_front=target.facing_front,
        root_screen_px=(float(root_px[0]), float(root_px[1])),
        depth_m=(1.0 - a) * displayed.depth_m + a * target.depth_m,
        mask=target.mask,
        image_joints_px=img_px,
        hip_center=hip_c,
        shoulder_center=sh_c,
        neck=neck,
        spine=spine,
        tracking_confidence=(1.0 - a) * displayed.tracking_confidence + a * target.tracking_confidence,
        shape=target.shape,
        measurements=target.measurements,
        frame_size_px=target.frame_size_px,
    )


def _segment_len(joints_m: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(joints_m[a] - joints_m[b]))


def measure_sample(joints_m: np.ndarray) -> dict[str, float]:
    """Measure key body segment lengths (meters) from a single frame of project-space joints."""
    hip_center = 0.5 * (joints_m[LEFT_HIP] + joints_m[RIGHT_HIP])
    shoulder_center = 0.5 * (joints_m[LEFT_SHOULDER] + joints_m[RIGHT_SHOULDER])
    return {
        "shoulder_width_m": _segment_len(joints_m, LEFT_SHOULDER, RIGHT_SHOULDER),
        "hip_width_m": _segment_len(joints_m, LEFT_HIP, RIGHT_HIP),
        "torso_length_m": float(np.linalg.norm(shoulder_center - hip_center)),
        "upper_arm_m": 0.5
        * (
            _segment_len(joints_m, LEFT_SHOULDER, LEFT_ELBOW)
            + _segment_len(joints_m, RIGHT_SHOULDER, RIGHT_ELBOW)
        ),
        "forearm_m": 0.5
        * (_segment_len(joints_m, LEFT_ELBOW, LEFT_WRIST) + _segment_len(joints_m, RIGHT_ELBOW, RIGHT_WRIST)),
        "thigh_m": 0.5
        * (_segment_len(joints_m, LEFT_HIP, LEFT_KNEE) + _segment_len(joints_m, RIGHT_HIP, RIGHT_KNEE)),
        "shin_m": 0.5
        * (_segment_len(joints_m, LEFT_KNEE, LEFT_ANKLE) + _segment_len(joints_m, RIGHT_KNEE, RIGHT_ANKLE)),
    }


def measure_visible_sample(joints_m: np.ndarray, visibility: np.ndarray, min_vis: float) -> dict[str, float]:
    """Like measure_sample, but a segment whose joints are not visible is NaN (not guessed).

    Shoulders are assumed visible (calibration requires them). Limbs use the visible side(s)."""

    def seen(*idx: int) -> bool:
        return bool(np.all(visibility[list(idx)] >= min_vis))

    hips = seen(LEFT_HIP, RIGHT_HIP)
    sh_c = 0.5 * (joints_m[LEFT_SHOULDER] + joints_m[RIGHT_SHOULDER])
    hip_c = 0.5 * (joints_m[LEFT_HIP] + joints_m[RIGHT_HIP])
    out = {
        "shoulder_width_m": _segment_len(joints_m, LEFT_SHOULDER, RIGHT_SHOULDER),
        "hip_width_m": _segment_len(joints_m, LEFT_HIP, RIGHT_HIP) if hips else math.nan,
        "torso_length_m": float(np.linalg.norm(sh_c - hip_c)) if hips else math.nan,
    }
    for field, sides in _LIMB_SEGMENTS:
        lens = [_segment_len(joints_m, a, b) for a, b in sides if seen(a, b)]
        out[field] = float(np.mean(lens)) if lens else math.nan
    return out


def estimate_body_measurements(
    joints_m: np.ndarray,
    visibility: np.ndarray,
    profile: BodyProfile | None = None,
    chest_width_ratio: float = 1.10,
) -> BodyMeasurements:
    """Estimate width and segment measurements for category-aware garment fitting."""
    p = profile or BodyProfile(0.40, 0.30, 0.55, 0.30, 0.25, 0.40, 0.40)
    sample = measure_sample(joints_m)
    groups = (
        (LEFT_SHOULDER, RIGHT_SHOULDER),
        (LEFT_HIP, RIGHT_HIP),
        (LEFT_SHOULDER, LEFT_ELBOW, RIGHT_SHOULDER, RIGHT_ELBOW),
        (LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST),
        (LEFT_HIP, LEFT_KNEE, RIGHT_HIP, RIGHT_KNEE),
        (LEFT_KNEE, LEFT_ANKLE, RIGHT_KNEE, RIGHT_ANKLE),
    )
    confidence = float(np.clip(np.mean([float(np.min(visibility[list(g)])) for g in groups]), 0.0, 1.0))
    shoulder_ratio = sample["shoulder_width_m"] / max(p.shoulder_width_m, 1e-3)
    hip_ratio = sample["hip_width_m"] / max(p.hip_width_m, 1e-3)
    return BodyMeasurements(
        shoulder_width_m=sample["shoulder_width_m"],
        chest_width_m=chest_width_ratio * p.shoulder_width_m * shoulder_ratio,
        waist_width_m=0.5 * (p.shoulder_width_m * shoulder_ratio + p.hip_width_m * hip_ratio),
        hip_width_m=sample["hip_width_m"],
        upper_arm_width_m=0.18 * sample["upper_arm_m"],
        forearm_width_m=0.16 * sample["forearm_m"],
        arm_length_m=sample["upper_arm_m"] + sample["forearm_m"],
        thigh_width_m=0.46 * sample["hip_width_m"],
        calf_width_m=0.31 * sample["hip_width_m"],
        leg_length_m=sample["thigh_m"] + sample["shin_m"],
        confidence=confidence,
    )


def smooth_body_measurements(
    previous: BodyMeasurements | None, current: BodyMeasurements, alpha: float = 0.22
) -> BodyMeasurements:
    """Temporally smooth measurements independently from pose-joint filtering."""
    if previous is None:
        return current
    a = float(np.clip(alpha, 0.02, 1.0))
    values = {
        name: (1.0 - a) * float(getattr(previous, name)) + a * float(getattr(current, name))
        for name in BodyMeasurements.__dataclass_fields__
    }
    return BodyMeasurements(**values)


def depth_joints(
    image_px: np.ndarray,
    depth_mm: np.ndarray,
    frame_size: tuple[int, int],
    focal_px: float,
    mask: np.ndarray | None = None,
    behind_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Real 3D joint positions (metres) from the depth picture.

    depth_mm covers the same view as the frame (any size, 0 = no reading). Only readings that belong
    to the person (mask) count, so a joint at the body's edge does not pick up the wall behind.
    behind_m: joints sit this far behind the skin the sensor sees.
    Returns ((33, 3) points, (33,) bool "this joint had a reading").
    """
    w, h = frame_size
    dh, dw = depth_mm.shape
    body = depth_mm > 0
    if mask is not None:
        mh, mw = mask.shape
        body &= mask[np.arange(dh) * mh // dh][:, np.arange(dw) * mw // dw] > 127
    points = np.zeros((len(image_px), 3), np.float32)
    ok = np.zeros(len(image_px), bool)
    for i, (u, v) in enumerate(image_px):
        x, y = int(u * dw / w), int(v * dh / h)
        if not (0 <= x < dw and 0 <= y < dh):
            continue
        window = (slice(max(y - 3, 0), y + 4), slice(max(x - 3, 0), x + 4))
        read = depth_mm[window][body[window]]
        if read.size < 5:
            continue
        z = float(np.median(read)) / 1000.0 + behind_m
        points[i] = ((u - w / 2) * z / focal_px, (h / 2 - v) * z / focal_px, -z)
        ok[i] = True
    return points, ok


class BodyCalibrator:
    """Collects ~3 seconds of front-facing frames and computes a median BodyProfile."""

    def __init__(
        self,
        duration_s: float = 3.0,
        min_samples: int = 20,
        min_visibility: float = 0.6,
        max_yaw_deg: float = 20.0,
    ) -> None:
        self.duration_s = duration_s
        self.min_samples = min_samples
        self.min_visibility = min_visibility
        self.max_yaw_rad = math.radians(max_yaw_deg)
        self._start_t: float | None = None
        self._samples: list[dict[str, float]] = []
        self._depth_samples: list[dict[str, float]] = []
        self._rejects: dict[str, int] = {}  # why frames were not used, for the failure message
        self._reject_turns: list[float] = []  # degrees, frames rejected as turned
        self.used_depth = False
        self.used_outline = False  # body widths read from the person outline (no depth sensor)
        self.result: BodyProfile | None = None
        self.status_message: str = "Press C to calibrate"

    @property
    def active(self) -> bool:
        return self._start_t is not None

    def progress(self, now_s: float) -> float:
        """Return calibration progress in [0.0, 1.0]."""
        if self._start_t is None or self.duration_s <= 0:
            return 0.0
        return float(np.clip((now_s - self._start_t) / self.duration_s, 0.0, 1.0))

    def start(self, now_s: float) -> None:
        """Begin a new calibration window starting at `now_s` (seconds)."""
        self._start_t = now_s
        self._samples.clear()
        self._depth_samples.clear()
        self._rejects.clear()
        self._reject_turns.clear()
        self.used_depth = False
        self.used_outline = False
        self.result = None
        self.status_message = "Stand facing camera, arms slightly away..."

    def pause(self, seconds: float) -> None:
        """Do not count `seconds` towards the measuring time (the person is not in a usable pose)."""
        if self._start_t is not None:
            self._start_t += seconds

    def cancel(self) -> None:
        """Drop a running calibration (the person moved away)."""
        self._start_t = None

    def update(
        self, state: BodyState, depth_mm: np.ndarray | None = None, focal_px: float = 0.0
    ) -> BodyProfile | None:
        """Ingest one BodyState frame; returns BodyProfile once calibration succeeds.

        With a depth picture the lengths are real distances; the pose estimate is the fallback.
        Without one, body widths, shoulder height and neck come from the person outline (focal_px > 0).
        """
        if self._start_t is None:
            return None
        from tryon.depth_body import OUTLINE_UNRELIABLE, measure_body, outline_depth_mm  # imports this module

        vis_ok = float(np.min(state.visibility[list(_CALIBRATION_REQUIRED)])) >= self.min_visibility
        # state.yaw is unwrapped (one full turn reads 360 deg); facing the mirror is any multiple of 360.
        turn = abs(math.atan2(math.sin(state.yaw), math.cos(state.yaw)))
        yaw_ok = state.facing_front and turn <= self.max_yaw_rad
        conf_ok = state.tracking_confidence >= 0.99
        if not vis_ok:
            self._rejects["shoulders hidden"] = self._rejects.get("shoulders hidden", 0) + 1
        elif not yaw_ok:
            self._rejects["turned"] = self._rejects.get("turned", 0) + 1
            self._reject_turns.append(math.degrees(turn))
        elif not conf_ok:
            self._rejects["tracking just started"] = self._rejects.get("tracking just started", 0) + 1
        if vis_ok and yaw_ok and conf_ok:
            sample = measure_visible_sample(state.joints, state.visibility, self.min_visibility)
            ratio = _measure_mask_chest_ratio(state)
            sample["chest_width_ratio"] = ratio if ratio is not None else math.nan
            hip_ratio = _measure_mask_hip_ratio(state)
            sample["hip_width_ratio"] = hip_ratio if hip_ratio is not None else float("nan")
            self._samples.append(sample)
            if depth_mm is not None and focal_px > 0 and state.frame_size_px[0] > 0:
                body = measure_body(
                    depth_mm, state.image_joints_px, state.visibility, state.frame_size_px, focal_px
                )
                half_depth = body["chest_half_depth_m"]
                points, ok = depth_joints(
                    state.image_joints_px,
                    depth_mm,
                    state.frame_size_px,
                    focal_px,
                    state.mask,
                    behind_m=half_depth if math.isfinite(half_depth) else ASSUMED_HALF_DEPTH_M,
                )
                if ok[LEFT_SHOULDER] and ok[RIGHT_SHOULDER]:
                    real = measure_visible_sample(
                        points, np.where(ok, state.visibility, 0.0), self.min_visibility
                    )
                    real["chest_width_ratio"] = sample["chest_width_ratio"]
                    real["hip_width_ratio"] = sample["hip_width_ratio"]
                    real.update(body)
                    self._depth_samples.append(real)
            elif focal_px > 0 and (outline := outline_depth_mm(state, focal_px)) is not None:
                body = measure_body(
                    outline, state.image_joints_px, state.visibility, state.frame_size_px, focal_px
                )
                sample.update({k: v for k, v in body.items() if k not in OUTLINE_UNRELIABLE})
                self.used_outline = True

        if state.t - self._start_t < self.duration_s:
            return None

        self._start_t = None
        if len(self._samples) < self.min_samples:
            why = ", ".join(f"{name} {n}" for name, n in self._rejects.items())
            if self._reject_turns:
                limit = math.degrees(self.max_yaw_rad)
                why += f" (turned {np.median(self._reject_turns):.0f} deg, limit {limit:.0f})"
            self.status_message = (
                f"Calibration failed ({len(self._samples)}/{self.min_samples} valid frames"
                + (f"; rejected: {why}" if why else "")
                + "); press C to retry"
            )
            return None

        self.used_depth = len(self._depth_samples) >= self.min_samples
        samples = self._depth_samples if self.used_depth else self._samples
        self.result, measured, estimated = profile_from_samples(samples)
        self.status_message = (
            f"Calibrated (shoulder {self.result.shoulder_width_m:.2f} m); measured: {', '.join(measured)}"
            + (f"; estimated from shoulders (not visible): {', '.join(estimated)}" if estimated else "")
        )
        return self.result


def profile_from_samples(samples: list[dict[str, float]]) -> tuple[BodyProfile, list[str], list[str]]:
    """Median BodyProfile; segments seen in < MIN_SEGMENT_SAMPLES frames are scaled defaults.

    Returns (profile, measured segment names, estimated segment names)."""

    def median_of(key: str) -> float:
        vals = [s[key] for s in samples if np.isfinite(s.get(key, math.nan))]
        return float(np.median(vals)) if len(vals) >= MIN_SEGMENT_SAMPLES else math.nan

    values = {k: median_of(k) for k in DEFAULT_BODY_SEGMENTS_M}
    measured = [f.removesuffix("_m") for f, v in values.items() if np.isfinite(v)]
    estimated = [f.removesuffix("_m") for f, v in values.items() if not np.isfinite(v)]
    sh = values["shoulder_width_m"]
    if np.isfinite(sh) and not SHOULDER_SPAN_RANGE_M[0] <= sh <= SHOULDER_SPAN_RANGE_M[1]:
        scale = float(np.clip(sh, *SHOULDER_SPAN_RANGE_M)) / sh
        values = {f: v * scale for f, v in values.items()}  # NaN stays NaN
        measured.append(f"scale corrected x{scale:.2f} (shoulder span {sh:.2f} m is not an adult size)")
    for f in impossible_segments(values):  # estimate it like a segment that was not seen
        measured.remove(f.removesuffix("_m"))
        estimated.append(f"{f.removesuffix('_m')} (measured {values[f]:.2f} m is impossible)")
        values[f] = math.nan
    # body proportions: unseen segments follow the measured shoulder width
    k = values["shoulder_width_m"] / DEFAULT_BODY_SEGMENTS_M["shoulder_width_m"]
    k = float(np.clip(k, 0.75, 1.3)) if np.isfinite(k) else 1.0
    for f, v in values.items():
        if not np.isfinite(v):
            values[f] = DEFAULT_BODY_SEGMENTS_M[f] * k
    chest = median_of("chest_width_ratio")
    hip_ratio = median_of("hip_width_ratio")
    if np.isfinite(hip_ratio) and not HIP_WIDTH_RATIO_RANGE[0] <= hip_ratio <= HIP_WIDTH_RATIO_RANGE[1]:
        hip_ratio = math.nan  # not a hip outline (arms, lap, chair): use the plain joint span
    profile = BodyProfile(
        **values,
        chest_width_ratio=chest if np.isfinite(chest) else 1.0,
        hip_width_ratio=hip_ratio if np.isfinite(hip_ratio) else 1.0,
        **{name: value for name in _DEPTH_FIELDS if np.isfinite(value := median_of(name))},
    )
    return profile, measured, estimated


class BodyModel:
    """Transforms raw PoseResult frames into smoothed, metric BodyState objects."""

    def __init__(
        self,
        fov_horizontal_deg: float = 70.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        default_shoulder_width_m: float = 0.40,
        min_depth_m: float = 0.5,
        max_depth_m: float = 6.0,
        facing_enter_vis: float = 0.60,
        facing_exit_vis: float = 0.40,
        facing_back_yaw_deg: float = 105.0,
        facing_front_yaw_deg: float = 80.0,
        max_yaw_rate_rad_s: float = 6.0,
        hip_blend_width_m: float = 0.09,
        hold_timeout_s: float = 0.30,
        fade_duration_s: float = 0.30,
        fade_in_duration_s: float = 0.20,
        observation_max_world_step_m: float = 0.35,
        observation_max_image_step_px: float = 180.0,
        low_visibility_hold: float = 0.28,
        profile: BodyProfile | None = None,
    ) -> None:
        self.fov_horizontal_deg = fov_horizontal_deg
        self.default_shoulder_width_m = default_shoulder_width_m
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.facing_enter_vis = facing_enter_vis
        self.facing_exit_vis = facing_exit_vis
        self.facing_back_yaw_deg = facing_back_yaw_deg
        self.facing_front_yaw_deg = facing_front_yaw_deg
        self.max_yaw_rate_rad_s = max_yaw_rate_rad_s
        self.hip_blend_width_m = hip_blend_width_m
        self.hold_timeout_s = hold_timeout_s
        self.fade_duration_s = fade_duration_s
        self.fade_in_duration_s = fade_in_duration_s
        self.observation_max_world_step_m = observation_max_world_step_m
        self.observation_max_image_step_px = observation_max_image_step_px
        self.low_visibility_hold = low_visibility_hold
        self.profile = profile

        self._joints_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._img_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._yaw_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._depth_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)

        self._facing_front = True
        self._last_yaw: float | None = None
        self._last_t: float | None = None
        self._last_state: BodyState | None = None
        self._was_lost = False
        self._reacquire_start_t: float | None = None

    def reset(self) -> None:
        """Reset smoothing filters and temporal tracking state."""
        self._joints_filter.reset()
        self._img_filter.reset()
        self._yaw_filter.reset()
        self._depth_filter.reset()
        self._facing_front = True
        self._last_yaw = None
        self._last_t = None
        self._last_state = None
        self._was_lost = False
        self._reacquire_start_t = None

    def _update_facing(self, joints_m: np.ndarray, visibility: np.ndarray, yaw_rad: float) -> bool:
        face_vis = float(np.mean(visibility[[NOSE, LEFT_EYE, RIGHT_EYE]]))
        abs_yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
        sh_c = 0.5 * (joints_m[LEFT_SHOULDER] + joints_m[RIGHT_SHOULDER])
        nose_behind = float(joints_m[NOSE, 2] - sh_c[2]) < -0.02

        if self._facing_front:
            if (
                face_vis < self.facing_exit_vis
                or abs_yaw_deg > self.facing_back_yaw_deg
                or (abs_yaw_deg > 85.0 and nose_behind)
            ):
                self._facing_front = False
        elif face_vis > self.facing_enter_vis and abs_yaw_deg < self.facing_front_yaw_deg and not nose_behind:
            self._facing_front = True
        return self._facing_front

    def _update_yaw(self, joints_m: np.ndarray, visibility: np.ndarray, t_s: float) -> float:
        raw_yaw = compute_raw_yaw(joints_m, visibility, self.hip_blend_width_m)
        if self._last_yaw is None or self._last_t is None:
            unwrapped = raw_yaw
        else:
            unwrapped = unwrap_angle(raw_yaw, self._last_yaw)
            dt = max(t_s - self._last_t, 1e-3)
            max_step = self.max_yaw_rate_rad_s * dt
            unwrapped = float(np.clip(unwrapped, self._last_yaw - max_step, self._last_yaw + max_step))
        smoothed = float(self._yaw_filter(np.array([unwrapped], dtype=np.float32), t_s)[0])
        self._last_yaw = smoothed
        return smoothed

    def _stabilize_observation(
        self,
        joints_m: np.ndarray,
        img_px: np.ndarray,
        visibility: np.ndarray,
        t_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Limit implausible single-frame landmark jumps before temporal filtering."""
        if self._last_state is None or self._last_t is None:
            return joints_m, img_px
        dt = float(np.clip(t_s - self._last_t, 1e-3, 0.25))
        world_limit = max(self.observation_max_world_step_m, 0.01) * max(1.0, dt * 30.0)
        image_limit = max(self.observation_max_image_step_px, 1.0) * max(1.0, dt * 30.0)
        joints = joints_m.copy()
        pixels = img_px.copy()
        for idx, vis in enumerate(visibility):
            if float(vis) < self.low_visibility_hold:
                joints[idx] = self._last_state.joints[idx]
                pixels[idx] = self._last_state.image_joints_px[idx]
                continue
            world_delta = joints[idx] - self._last_state.joints[idx]
            world_len = float(np.linalg.norm(world_delta))
            if world_len > world_limit:
                joints[idx] = self._last_state.joints[idx] + world_delta * (world_limit / world_len)
            image_delta = pixels[idx] - self._last_state.image_joints_px[idx]
            image_len = float(np.linalg.norm(image_delta))
            if image_len > image_limit:
                pixels[idx] = self._last_state.image_joints_px[idx] + image_delta * (image_limit / image_len)
        return joints, pixels

    def _handle_missing(self, t_s: float) -> BodyState | None:
        if self._last_state is None or self._last_t is None:
            return None
        elapsed = max(0.0, t_s - self._last_t)
        if elapsed <= self.hold_timeout_s:
            return self._last_state
        if self.fade_duration_s <= 0 or elapsed >= self.hold_timeout_s + self.fade_duration_s:
            self._was_lost = True
            self._reacquire_start_t = None
            return None
        conf = 1.0 - (elapsed - self.hold_timeout_s) / self.fade_duration_s
        s = self._last_state
        return BodyState(
            t=t_s,
            joints=s.joints,
            visibility=s.visibility,
            yaw=s.yaw,
            facing_front=s.facing_front,
            root_screen_px=s.root_screen_px,
            depth_m=s.depth_m,
            mask=s.mask,
            image_joints_px=s.image_joints_px,
            hip_center=s.hip_center,
            shoulder_center=s.shoulder_center,
            neck=s.neck,
            spine=s.spine,
            tracking_confidence=float(np.clip(conf, 0.0, 1.0)),
            shape=s.shape,
            measurements=s.measurements,
            frame_size_px=s.frame_size_px,
        )

    def update(
        self,
        pose: PoseResult | None,
        frame_width_px: int,
        frame_height_px: int,
        t_s: float,
    ) -> BodyState | None:
        """Update smoothed BodyState from `pose` at time `t_s` (seconds)."""
        if pose is None:
            return self._handle_missing(t_s)

        world_proj = mp_world_to_project(pose.world_landmarks)

        img_px = np.empty((pose.image_landmarks.shape[0], 2), dtype=np.float32)
        img_px[:, 0] = pose.image_landmarks[:, 0] * float(frame_width_px)
        img_px[:, 1] = pose.image_landmarks[:, 1] * float(frame_height_px)
        world_proj, img_px = self._stabilize_observation(world_proj, img_px, pose.visibility, t_s)
        joints = self._joints_filter(world_proj, t_s)
        img_px_smooth = self._img_filter(img_px, t_s)

        yaw = self._update_yaw(joints, pose.visibility, t_s)
        facing_front = self._update_facing(joints, pose.visibility, yaw)

        if self._was_lost:
            self._was_lost = False
            self._reacquire_start_t = t_s if self.fade_in_duration_s > 0 else None
        if self._reacquire_start_t is not None:
            elapsed_in = max(0.0, t_s - self._reacquire_start_t)
            conf = float(np.clip(0.05 + 0.95 * (elapsed_in / max(self.fade_in_duration_s, 1e-3)), 0.05, 1.0))
            if conf >= 0.999:
                self._reacquire_start_t = None
        else:
            conf = 1.0

        focal_px = compute_focal_px(frame_width_px, self.fov_horizontal_deg)
        raw_depth = estimate_depth_from_segments(
            joints,
            img_px_smooth,
            pose.visibility,
            focal_px,
            frame_width_px,
            frame_height_px,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
        )
        if raw_depth is None:
            if self._last_state is not None:
                raw_depth = self._last_state.depth_m
            else:
                sh_px = float(np.linalg.norm(img_px_smooth[LEFT_SHOULDER] - img_px_smooth[RIGHT_SHOULDER]))
                sh_m = self.profile.shoulder_width_m if self.profile else self.default_shoulder_width_m
                raw_depth = estimate_depth_m(
                    sh_px,
                    sh_m,
                    focal_px,
                    yaw_rad=yaw,
                    min_depth_m=self.min_depth_m,
                    max_depth_m=self.max_depth_m,
                )
        depth_m = float(self._depth_filter(np.array([raw_depth], dtype=np.float32), t_s)[0])

        hip_c, sh_c, neck, spine = _derived_joints(joints)
        root_px_arr = 0.5 * (img_px_smooth[LEFT_HIP] + img_px_smooth[RIGHT_HIP])
        measurements = smooth_body_measurements(
            self._last_state.measurements if self._last_state is not None else None,
            estimate_body_measurements(
                joints,
                pose.visibility,
                self.profile,
                chest_width_ratio=(self.profile.chest_width_ratio if self.profile else 1.10),
            ),
        )
        state = BodyState(
            t=t_s,
            joints=joints,
            visibility=pose.visibility,
            yaw=yaw,
            facing_front=facing_front,
            root_screen_px=(float(root_px_arr[0]), float(root_px_arr[1])),
            depth_m=depth_m,
            mask=pose.segmentation_mask,
            image_joints_px=img_px_smooth,
            hip_center=hip_c,
            shoulder_center=sh_c,
            neck=neck,
            spine=spine,
            tracking_confidence=conf,
            frame_size_px=(int(frame_width_px), int(frame_height_px)),
        )
        state = BodyState(
            t=state.t,
            joints=state.joints,
            visibility=state.visibility,
            yaw=state.yaw,
            facing_front=state.facing_front,
            root_screen_px=state.root_screen_px,
            depth_m=state.depth_m,
            mask=state.mask,
            image_joints_px=state.image_joints_px,
            hip_center=state.hip_center,
            shoulder_center=state.shoulder_center,
            neck=state.neck,
            spine=state.spine,
            tracking_confidence=state.tracking_confidence,
            shape=estimate_body_shape(
                joints,
                img_px_smooth,
                pose.segmentation_mask,
                depth_m,
                frame_width_px,
                frame_height_px,
                focal_px,
                self.profile,
            ),
            measurements=measurements,
            frame_size_px=state.frame_size_px,
        )
        self._last_t = t_s
        self._last_state = state
        return state


def create_body_model(cfg: dict[str, Any], profile: BodyProfile | None = None) -> BodyModel:
    """Build a BodyModel from the merged YAML config dict."""
    sm, bd = cfg["smoothing"], cfg["body"]
    return BodyModel(
        fov_horizontal_deg=float(cfg["camera"]["fov_horizontal_deg"]),
        min_cutoff=float(sm["min_cutoff"]),
        beta=float(sm["beta"]),
        d_cutoff=float(sm["d_cutoff"]),
        default_shoulder_width_m=float(bd["default_shoulder_width_m"]),
        min_depth_m=float(bd["min_depth_m"]),
        max_depth_m=float(bd["max_depth_m"]),
        facing_enter_vis=float(bd["facing_enter_vis"]),
        facing_exit_vis=float(bd["facing_exit_vis"]),
        facing_back_yaw_deg=float(bd.get("facing_back_yaw_deg", 105.0)),
        facing_front_yaw_deg=float(bd.get("facing_front_yaw_deg", 80.0)),
        max_yaw_rate_rad_s=float(bd["max_yaw_rate_rad_s"]),
        hip_blend_width_m=float(bd["hip_blend_width_m"]),
        hold_timeout_s=float(bd["hold_timeout_s"]),
        fade_duration_s=float(bd["fade_duration_s"]),
        fade_in_duration_s=float(bd.get("fade_in_duration_s", 0.20)),
        observation_max_world_step_m=float(bd.get("observation_max_world_step_m", 0.35)),
        observation_max_image_step_px=float(bd.get("observation_max_image_step_px", 180.0)),
        low_visibility_hold=float(bd.get("low_visibility_hold", 0.28)),
        profile=profile,
    )


def create_calibrator(cfg: dict[str, Any]) -> BodyCalibrator:
    """Build a BodyCalibrator from the merged YAML config dict."""
    cal = cfg["calibration"]
    return BodyCalibrator(
        duration_s=float(cal["duration_s"]),
        min_samples=int(cal["min_samples"]),
        min_visibility=float(cal["min_visibility"]),
        max_yaw_deg=float(cal["max_yaw_deg"]),
    )
