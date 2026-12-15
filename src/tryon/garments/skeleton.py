"""11-bone garment rig and Linear Blend Skinning (LBS) matrix computation.

Bone list matches docs/07_GARMENT_PIPELINE.md (<= 24 bones, <= 2 bones per vertex):
    0 pelvis, 1 spine, 2 neck,
    3 l_upper_arm, 4 l_forearm, 5 r_upper_arm, 6 r_forearm,
    7 l_thigh, 8 l_shin, 9 r_thigh, 10 r_shin.

All coordinates are meters, right-handed, +X screen right, +Y up, +Z toward camera.
"""

from __future__ import annotations

import math

import numpy as np

from tryon.body import (
    DEFAULT_BODY_SEGMENTS_M,
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyProfile,
)
from tryon.pose import NUM_LANDMARKS

BONE_PELVIS = 0
BONE_SPINE = 1
BONE_NECK = 2
BONE_L_UPPER_ARM = 3
BONE_L_FOREARM = 4
BONE_R_UPPER_ARM = 5
BONE_R_FOREARM = 6
BONE_L_THIGH = 7
BONE_L_SHIN = 8
BONE_R_THIGH = 9
BONE_R_SHIN = 10

BONE_NAMES: tuple[str, ...] = (
    "pelvis",
    "spine",
    "neck",
    "l_upper_arm",
    "l_forearm",
    "r_upper_arm",
    "r_forearm",
    "l_thigh",
    "l_shin",
    "r_thigh",
    "r_shin",
)
NUM_BONES = len(BONE_NAMES)
MAX_SHADER_BONES = 16


def default_body_profile() -> BodyProfile:
    """Fallback metric body measurements (meters) when no calibration file exists yet."""
    return BodyProfile(**DEFAULT_BODY_SEGMENTS_M)


def build_bind_joints(profile: BodyProfile, arm_angle_deg: float = 17.5) -> np.ndarray:
    """Build canonical A-pose joint positions (33, 3) in meters with hip_center at origin."""
    j = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    half_sh = max(profile.shoulder_width_m * 0.5, 0.12)
    half_hip = max(profile.hip_width_m * 0.5, 0.10)
    torso = max(profile.torso_length_m, 0.30)
    u_arm = max(profile.upper_arm_m, 0.18)
    f_arm = max(profile.forearm_m, 0.16)
    thigh = max(profile.thigh_m, 0.28)
    shin = max(profile.shin_m, 0.26)

    j[LEFT_HIP] = [half_hip, 0.0, 0.0]
    j[RIGHT_HIP] = [-half_hip, 0.0, 0.0]
    j[LEFT_SHOULDER] = [half_sh, torso, 0.0]
    j[RIGHT_SHOULDER] = [-half_sh, torso, 0.0]
    j[NOSE] = [0.0, torso + 0.18, 0.05]

    # Relaxed A-pose angle matches the garment's native sleeve hang angle.
    sin_a, cos_a = math.sin(math.radians(arm_angle_deg)), math.cos(math.radians(arm_angle_deg))
    dir_l = np.array([sin_a, -cos_a, 0.0], dtype=np.float32)
    dir_r = np.array([-sin_a, -cos_a, 0.0], dtype=np.float32)
    j[LEFT_ELBOW] = j[LEFT_SHOULDER] + u_arm * dir_l
    j[LEFT_WRIST] = j[LEFT_ELBOW] + f_arm * dir_l
    j[RIGHT_ELBOW] = j[RIGHT_SHOULDER] + u_arm * dir_r
    j[RIGHT_WRIST] = j[RIGHT_ELBOW] + f_arm * dir_r

    # Natural slight outward leg stance.
    j[LEFT_KNEE] = j[LEFT_HIP] + np.array([0.015, -thigh, 0.0], dtype=np.float32)
    j[LEFT_ANKLE] = j[LEFT_KNEE] + np.array([0.010, -shin, 0.0], dtype=np.float32)
    j[RIGHT_KNEE] = j[RIGHT_HIP] + np.array([-0.015, -thigh, 0.0], dtype=np.float32)
    j[RIGHT_ANKLE] = j[RIGHT_KNEE] + np.array([-0.010, -shin, 0.0], dtype=np.float32)
    return j


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3-vector cross product; np.cross costs several times more and this runs every frame."""
    ax, ay, az = a.tolist()
    bx, by, bz = b.tolist()
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dtype=np.float32)


def _safe_unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if not math.isfinite(n) or n < 1e-5:
        return fallback.copy()
    return (vec / n).astype(np.float32)


def _frame_from_y_and_x_hint(
    origin: np.ndarray,
    target: np.ndarray,
    x_hint: np.ndarray,
    scale_y: float = 1.0,
    scale_x: float = 1.0,
) -> np.ndarray:
    y_axis = _safe_unit(target - origin, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    proj_x = x_hint - float(np.dot(x_hint, y_axis)) * y_axis
    x_axis = _safe_unit(proj_x, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    z_axis = _safe_unit(_cross(x_axis, y_axis), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    x_axis = _safe_unit(_cross(y_axis, z_axis), x_axis)

    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = x_axis * float(scale_x)
    m[:3, 1] = y_axis * float(scale_y)
    m[:3, 2] = z_axis * float(scale_x)
    m[:3, 3] = origin
    return m


def _frame_from_y_and_z_hint(
    origin: np.ndarray,
    target: np.ndarray,
    z_hint: np.ndarray,
    fallback_z: np.ndarray,
    scale_y: float = 1.0,
) -> np.ndarray:
    y_axis = _safe_unit(target - origin, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    proj_z = z_hint - float(np.dot(z_hint, y_axis)) * y_axis
    if float(np.linalg.norm(proj_z)) < 1e-3:
        proj_z = fallback_z - float(np.dot(fallback_z, y_axis)) * y_axis
    z_axis = _safe_unit(proj_z, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    x_axis = _safe_unit(_cross(y_axis, z_axis), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    z_axis = _safe_unit(_cross(x_axis, y_axis), z_axis)

    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = x_axis
    m[:3, 1] = y_axis * float(scale_y)
    m[:3, 2] = z_axis
    m[:3, 3] = origin
    return m


def _swing(vec: np.ndarray, from_dir: np.ndarray, to_dir: np.ndarray) -> np.ndarray:
    """Rotate vec by the shortest rotation that takes unit from_dir onto unit to_dir.

    Used for arm roll: it changes smoothly with the arm, unlike projecting a fixed forward vector,
    which spun the sleeve when the arm pointed at the camera.
    """
    w = _cross(from_dir, to_dir)
    c = float(np.dot(from_dir, to_dir))
    return vec + _cross(w, vec) + _cross(w, _cross(w, vec)) / max(1.0 + c, 1e-3)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Unit direction a fraction t of the angle from unit a to unit b."""
    angle = math.acos(min(max(float(np.dot(a, b)), -1.0), 1.0))
    if angle < 1e-4:
        return b
    return _safe_unit(math.sin((1.0 - t) * angle) * a + math.sin(t * angle) * b, b)


def _blend_dir(a: np.ndarray, b: np.ndarray, t: float, side: np.ndarray) -> np.ndarray:
    """Part-way (t) from unit a to unit b, bending through `side` the more the two oppose.

    The bend point moves smoothly with b, so an arm held straight up cannot flip between two routes.
    """
    bend = max(-float(np.dot(a, b)), 0.0)
    mid = _safe_unit(0.5 * (a + b) + bend * side, side)
    return _slerp(a, mid, 2.0 * t) if t < 0.5 else _slerp(mid, b, 2.0 * t - 1.0)


def _bone_endpoints(joints: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    hip_c = 0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP])
    sh_c = 0.5 * (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER])
    spine_c = 0.5 * (hip_c + sh_c)
    return [
        (hip_c, spine_c),  # 0 pelvis
        (spine_c, sh_c),  # 1 spine
        (sh_c, joints[NOSE]),  # 2 neck
        (joints[LEFT_SHOULDER], joints[LEFT_ELBOW]),  # 3 l_upper_arm
        (joints[LEFT_ELBOW], joints[LEFT_WRIST]),  # 4 l_forearm
        (joints[RIGHT_SHOULDER], joints[RIGHT_ELBOW]),  # 5 r_upper_arm
        (joints[RIGHT_ELBOW], joints[RIGHT_WRIST]),  # 6 r_forearm
        (joints[LEFT_HIP], joints[LEFT_KNEE]),  # 7 l_thigh
        (joints[LEFT_KNEE], joints[LEFT_ANKLE]),  # 8 l_shin
        (joints[RIGHT_HIP], joints[RIGHT_KNEE]),  # 9 r_thigh
        (joints[RIGHT_KNEE], joints[RIGHT_ANKLE]),  # 10 r_shin
    ]


def compute_bone_frames(
    joints: np.ndarray,
    bind_lengths: np.ndarray | None = None,
    bind_shoulder_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (11, 4, 4) row-major bone transforms and (11,) bone lengths (meters)."""
    endpoints = _bone_endpoints(joints)
    lengths = np.array(
        [max(float(np.linalg.norm(b - a)), 1e-4) for a, b in endpoints],
        dtype=np.float32,
    )

    sh_vec = joints[LEFT_SHOULDER] - joints[RIGHT_SHOULDER]
    hip_vec = joints[LEFT_HIP] - joints[RIGHT_HIP]
    hip_c, spine_c = endpoints[BONE_PELVIS]
    _, sh_c = endpoints[BONE_SPINE]

    torso_up = _safe_unit(sh_c - hip_c, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    torso_right = _safe_unit(sh_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    # Torso forward vector (+Z when facing camera) keeps limb frames twist-free during 90 deg turns.
    torso_fwd = _safe_unit(_cross(torso_right, torso_up), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    scale_x = 1.0
    if bind_shoulder_width is not None and bind_shoulder_width > 1e-3:
        live_sh = float(np.linalg.norm(sh_vec))
        scale_x = float(np.clip(live_sh / bind_shoulder_width, 0.80, 1.25))

    def _sy(idx: int) -> float:
        if bind_lengths is None:
            return 1.0
        lo = 0.58 if idx in (BONE_L_UPPER_ARM, BONE_L_FOREARM, BONE_R_UPPER_ARM, BONE_R_FOREARM) else 0.72
        hi = 1.48 if idx in (BONE_L_UPPER_ARM, BONE_L_FOREARM, BONE_R_UPPER_ARM, BONE_R_FOREARM) else 1.38
        return float(np.clip(lengths[idx] / max(float(bind_lengths[idx]), 1e-3), lo, hi))

    frames = np.zeros((NUM_BONES, 4, 4), dtype=np.float32)
    frames[BONE_PELVIS] = _frame_from_y_and_x_hint(
        *endpoints[BONE_PELVIS], hip_vec, _sy(BONE_PELVIS), scale_x
    )
    frames[BONE_SPINE] = _frame_from_y_and_x_hint(*endpoints[BONE_SPINE], sh_vec, _sy(BONE_SPINE), scale_x)
    if bind_lengths is not None:
        # Live pose: pin the spine bone's top end on the shoulders, so the chest, shoulder seams and
        # collar land on the real shoulders even when the torso stretch is clamped. (The bind
        # skeleton is unchanged: same rest pose for Blender garments.)
        frames[BONE_SPINE, :3, 3] = sh_c - frames[BONE_SPINE, :3, 1] * float(bind_lengths[BONE_SPINE])
    frames[BONE_NECK] = _frame_from_y_and_x_hint(*endpoints[BONE_NECK], sh_vec, _sy(BONE_NECK), 1.0)

    # Arms: roll the upper arm from a sideways reference (its opposite points through the chest, which
    # no arm does) and the forearm from the upper arm (an elbow never folds a full 180 degrees).
    outward = _safe_unit(_cross(torso_up, torso_fwd), torso_right)
    for upper, lower, sign in (
        (BONE_L_UPPER_ARM, BONE_L_FOREARM, 1.0),
        (BONE_R_UPPER_ARM, BONE_R_FOREARM, -1.0),
    ):
        roll_ref, dir_ref = torso_fwd, sign * outward
        for idx in (upper, lower):
            a, b = endpoints[idx]
            direction = _safe_unit(b - a, -torso_up)
            roll_ref = _swing(roll_ref, dir_ref, direction)
            frames[idx] = _frame_from_y_and_z_hint(a, b, roll_ref, torso_up, _sy(idx))
            dir_ref = direction

    for limb_idx in range(BONE_R_FOREARM + 1, NUM_BONES):
        a, b = endpoints[limb_idx]
        frames[limb_idx] = _frame_from_y_and_z_hint(a, b, torso_fwd, torso_up, _sy(limb_idx))

    return frames, lengths


ARM_VIS_FADE = (0.25, 0.65)  # elbow/wrist confidence: hanging pose below, fully tracked above


def _trust(visibility: float) -> float:
    lo, hi = ARM_VIS_FADE
    u = min(max((visibility - lo) / (hi - lo), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


HIP_MIN_VISIBILITY = 0.5  # below this the hip landmarks are guessed and the torso length is ignored


class GarmentRig:
    """Precomputes inverse bind-pose bone transforms for fast per-frame LBS skinning (<0.1 ms)."""

    def __init__(self, profile: BodyProfile, bind_arm_angle_deg: float = 17.5) -> None:
        self.profile = profile
        self.bind_arm_angle_deg = bind_arm_angle_deg
        self.bind_joints = build_bind_joints(profile, arm_angle_deg=bind_arm_angle_deg)
        self.bind_frames, self.bind_lengths = compute_bone_frames(self.bind_joints)
        self.inv_bind_frames = np.linalg.inv(self.bind_frames).astype(np.float32)
        self.bind_shoulder_width = float(
            np.linalg.norm(self.bind_joints[LEFT_SHOULDER] - self.bind_joints[RIGHT_SHOULDER])
        )

    def _sanitize_low_vis_limbs(self, joints_cam: np.ndarray, visibility: np.ndarray | None) -> np.ndarray:
        """Keep off-screen/low-visibility limbs in a natural hanging pose instead of spiking."""
        if visibility is None:
            return joints_cam
        out = joints_cam.copy()
        hip_c = 0.5 * (out[LEFT_HIP] + out[RIGHT_HIP])
        sh_c = 0.5 * (out[LEFT_SHOULDER] + out[RIGHT_SHOULDER])
        up = _safe_unit(sh_c - hip_c, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        if min(float(visibility[LEFT_HIP]), float(visibility[RIGHT_HIP])) < HIP_MIN_VISIBILITY:
            # Hips off-screen (sitting at a laptop): their position is only a guess, so keep the
            # torso direction but use the calibrated torso length below the visible shoulders.
            new_hip_c = sh_c - float(self.profile.torso_length_m) * up
            out[LEFT_HIP] += new_hip_c - hip_c
            out[RIGHT_HIP] += new_hip_c - hip_c
        right = _safe_unit(
            out[LEFT_SHOULDER] - out[RIGHT_SHOULDER], np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        sa, ca = math.sin(math.radians(15.0)), math.cos(math.radians(15.0))
        for sh_i, el_i, wr_i, sign in (
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, 1.0),
            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, -1.0),
        ):
            hang_dir = _safe_unit(sign * sa * right - ca * up, np.array([0.0, -1.0, 0.0], dtype=np.float32))
            # Fade from the hanging pose to the tracked one as confidence rises; a hard switch made
            # the sleeve jump whenever the value flickered around the threshold.
            if min(float(visibility[el_i]), float(visibility[wr_i])) >= ARM_VIS_FADE[1]:
                continue  # clearly tracked: nothing to blend (the usual case)
            side = sign * right
            upper = out[el_i] - out[sh_i]
            fore = out[wr_i] - out[el_i]
            upper_dir = _safe_unit(upper, hang_dir)
            fore_dir = _safe_unit(fore, upper_dir)
            t_el = _trust(float(visibility[el_i]))
            upper_dir = _blend_dir(hang_dir, upper_dir, t_el, side)
            upper_len = (1.0 - t_el) * float(self.profile.upper_arm_m) + t_el * float(np.linalg.norm(upper))
            t_wr = t_el * _trust(float(visibility[wr_i]))
            fore_dir = _blend_dir(upper_dir, fore_dir, t_wr, side)
            fore_len = (1.0 - t_wr) * float(self.profile.forearm_m) + t_wr * float(np.linalg.norm(fore))
            out[el_i] = out[sh_i] + upper_len * upper_dir
            out[wr_i] = out[el_i] + fore_len * fore_dir

        # Keep off-screen knees/ankles hanging naturally downward so pants never spike upward.
        for hip_i, kn_i, an_i, sign in (
            (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, 1.0),
            (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, -1.0),
        ):
            leg_dir = _safe_unit(sign * 0.04 * right - up, np.array([0.0, -1.0, 0.0], dtype=np.float32))
            knee_above_hip = float(np.dot(out[kn_i] - out[hip_i], up)) > 0.05
            if float(visibility[kn_i]) < 0.50 or knee_above_hip:
                out[kn_i] = out[hip_i] + float(self.profile.thigh_m) * leg_dir
                out[an_i] = out[kn_i] + float(self.profile.shin_m) * leg_dir
            else:
                ankle_above_knee = float(np.dot(out[an_i] - out[kn_i], up)) > 0.05
                if float(visibility[an_i]) < 0.50 or ankle_above_knee:
                    thigh_dir = _safe_unit(out[kn_i] - out[hip_i], leg_dir)
                    out[an_i] = out[kn_i] + float(self.profile.shin_m) * thigh_dir
        return out

    def compute_skin_matrices(
        self, joints_cam: np.ndarray, visibility: np.ndarray | None = None
    ) -> np.ndarray:
        """Return (11, 4, 4) row-major float32 skinning matrices M_i = C_i @ inv(B_i)."""
        safe_joints = self._sanitize_low_vis_limbs(joints_cam, visibility)
        cur_frames, _ = compute_bone_frames(
            safe_joints,
            bind_lengths=self.bind_lengths,
            bind_shoulder_width=self.bind_shoulder_width,
        )
        skin = cur_frames @ self.inv_bind_frames
        if not np.all(np.isfinite(skin)):
            return np.broadcast_to(np.eye(4, dtype=np.float32), (NUM_BONES, 4, 4)).copy()
        return skin.astype(np.float32)


def compute_skin_matrices(joints_cam: np.ndarray, profile: BodyProfile) -> np.ndarray:
    """Convenience function returning (11, 4, 4) LBS skinning matrices for `joints_cam`."""
    return GarmentRig(profile).compute_skin_matrices(joints_cam)


def sleeve_end_fraction(
    positions: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    profile: BodyProfile,
    bind_arm_angle_deg: float,
) -> float:
    """How far down the arm the sleeve reaches, in upper-arm lengths from the shoulder joint.

    0 = sleeveless, 1 = the elbow, about 2 = the wrist. Read from the garment's bind-pose vertices.
    """
    joints = build_bind_joints(profile, arm_angle_deg=bind_arm_angle_deg)
    end = 0.0
    for shoulder, elbow, bones in (
        (LEFT_SHOULDER, LEFT_ELBOW, (BONE_L_UPPER_ARM, BONE_L_FOREARM)),
        (RIGHT_SHOULDER, RIGHT_ELBOW, (BONE_R_UPPER_ARM, BONE_R_FOREARM)),
    ):
        weight = np.where(np.isin(bone_ids, bones), bone_weights, 0.0).sum(axis=1)
        sleeve = positions[weight > 0.3]
        if not len(sleeve):
            continue
        axis = joints[elbow] - joints[shoulder]
        along = (sleeve - joints[shoulder]) @ axis / float(axis @ axis)
        end = max(end, float(along.max()))
    return end
