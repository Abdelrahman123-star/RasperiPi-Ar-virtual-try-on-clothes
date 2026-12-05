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

_CALIBRATION_JOINTS = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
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
            if "chest_width_ratio" in data:
                kwargs["chest_width_ratio"] = float(np.clip(float(data["chest_width_ratio"]), 0.85, 1.35))
            return cls(**kwargs)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            log.warning("Could not load body profile %s: %s", path, exc)
            return None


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
    # Normalize against full frame using shoulder midpoint ratio if mask is smaller than frame.
    max_x = max(float(np.max(state.image_joints_px[:, 0])), 1.0)
    max_y = max(float(np.max(state.image_joints_px[:, 1])), 1.0)
    scale_x = mw / max(max_x, float(mw)) if max_x > mw else 1.0
    scale_y = mh / max(max_y, float(mh)) if max_y > mh else 1.0
    row = int(np.clip(chest_y * scale_y, 0, mh - 1))
    cols = np.flatnonzero(state.mask[row] > 127)
    if len(cols) < 10:
        return None
    mask_w_px = float(cols[-1] - cols[0]) / max(scale_x, 1e-4)
    return float(np.clip(mask_w_px / sh_span_px, 0.85, 1.35))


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
        self.result = None
        self.status_message = "Stand facing camera, arms slightly away..."

    def update(self, state: BodyState) -> BodyProfile | None:
        """Ingest one BodyState frame; returns BodyProfile once calibration succeeds."""
        if self._start_t is None:
            return None
        vis_ok = float(np.min(state.visibility[list(_CALIBRATION_JOINTS)])) >= self.min_visibility
        yaw_ok = state.facing_front and abs(state.yaw) <= self.max_yaw_rad
        if vis_ok and yaw_ok and state.tracking_confidence >= 0.99:
            sample = measure_sample(state.joints)
            ratio = _measure_mask_chest_ratio(state)
            sample["chest_width_ratio"] = ratio if ratio is not None else 1.0
            self._samples.append(sample)

        if state.t - self._start_t < self.duration_s:
            return None

        self._start_t = None
        if len(self._samples) < self.min_samples:
            self.status_message = (
                f"Calibration failed ({len(self._samples)}/{self.min_samples} valid frames); press C to retry"
            )
            return None

        medians = {k: float(np.median([s[k] for s in self._samples])) for k in self._samples[0]}
        self.result = BodyProfile(**medians)
        self.status_message = f"Calibrated (shoulder {self.result.shoulder_width_m:.2f} m)"
        return self.result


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
        joints = self._joints_filter(world_proj, t_s)

        img_px = np.empty((pose.image_landmarks.shape[0], 2), dtype=np.float32)
        img_px[:, 0] = pose.image_landmarks[:, 0] * float(frame_width_px)
        img_px[:, 1] = pose.image_landmarks[:, 1] * float(frame_height_px)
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
