"""Pure-numpy 3D camera projection and body-placement math (no GPU required).

Conventions (see .agents/rules/30-geometry-conventions.md):
- Camera sits at origin looking down -Z (+X screen right, +Y up, +Z toward camera).
- Matrices on CPU are row-major float32; convert via `to_gl_matrix()` (column-major bytes)
  when uploading to OpenGL uniforms.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyState,
    compute_focal_px,
)

_ANCHOR_JOINTS = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
_PIXEL_SNAP_ARM_JOINTS = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
)


def perspective_matrix(
    fov_horizontal_deg: float,
    aspect: float,
    near_m: float = 0.1,
    far_m: float = 20.0,
) -> np.ndarray:
    """Build a right-handed OpenGL 4x4 perspective matrix (row-major float32).

    Args:
        fov_horizontal_deg: Horizontal field of view in degrees.
        aspect: Width / height ratio (use the video frame aspect so 3D overlays stay glued to video).
        near_m, far_m: Positive clipping plane distances in meters (0 < near_m < far_m).
    """
    if fov_horizontal_deg <= 0.0 or fov_horizontal_deg >= 180.0:
        raise ValueError(f"fov_horizontal_deg must be in (0, 180), got {fov_horizontal_deg}")
    if aspect <= 0.0 or near_m <= 0.0 or far_m <= near_m:
        raise ValueError(f"Invalid projection params: aspect={aspect}, near={near_m}, far={far_m}")

    fx = 1.0 / math.tan(math.radians(fov_horizontal_deg) * 0.5)
    fy = fx * aspect
    inv_range = 1.0 / (far_m - near_m)

    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = fx
    m[1, 1] = fy
    m[2, 2] = -(far_m + near_m) * inv_range
    m[2, 3] = -(2.0 * far_m * near_m) * inv_range
    m[3, 2] = -1.0
    return m


def to_gl_matrix(mat4: np.ndarray) -> bytes:
    """Convert a row-major (4, 4) float32 matrix to column-major bytes for OpenGL."""
    arr = np.asarray(mat4, dtype=np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) matrix, got {arr.shape}")
    return np.ascontiguousarray(arr.T, dtype=np.float32).tobytes()


def to_gl_matrix_array(mats: np.ndarray, pad_to: int = 16) -> bytes:
    """Convert (N, 4, 4) row-major float32 matrices to padded column-major bytes for GLSL mat4[]."""
    arr = np.asarray(mats, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"Expected (N, 4, 4) matrix array, got {arr.shape}")
    n = arr.shape[0]
    if n > pad_to:
        raise ValueError(f"Too many matrices ({n} > {pad_to})")
    out = np.broadcast_to(np.eye(4, dtype=np.float32), (pad_to, 4, 4)).copy()
    out[:n] = arr
    return np.ascontiguousarray(out.transpose(0, 2, 1), dtype=np.float32).tobytes()


def body_root_world_pos(
    root_screen_px: tuple[float, float],
    frame_w: int,
    frame_h: int,
    depth_m: float,
    fov_horizontal_deg: float,
) -> np.ndarray:
    """Unproject 2D hip-center screen pixel + depth (m) into OpenGL camera space (meters)."""
    focal_px = compute_focal_px(frame_w, fov_horizontal_deg)
    x_m = (root_screen_px[0] - frame_w * 0.5) * depth_m / focal_px
    y_m = -(root_screen_px[1] - frame_h * 0.5) * depth_m / focal_px
    return np.array([x_m, y_m, -depth_m], dtype=np.float32)


def unproject_joint_at_depth(
    px: np.ndarray,
    z_cam: float,
    frame_w: int,
    frame_h: int,
    fov_horizontal_deg: float,
) -> np.ndarray:
    """Unproject a 2D pixel (u, v) into OpenGL camera space at exact camera depth `z_cam` (< 0)."""
    focal_px = compute_focal_px(frame_w, fov_horizontal_deg)
    d = max(-float(z_cam), 0.25)
    return np.array(
        [
            (float(px[0]) - frame_w * 0.5) * d / focal_px,
            -(float(px[1]) - frame_h * 0.5) * d / focal_px,
            float(z_cam),
        ],
        dtype=np.float32,
    )


def image_matched_depth(
    state: BodyState,
    frame_w: int,
    frame_h: int,
    focal_px: float,
) -> float:
    """Compute depth (m) that makes 3D shoulder/torso span match the 2D video pixel span exactly.

    Prevents uncalibrated camera FOV from rendering the garment too large or too small.
    """
    if state.sensor_depth_m > 0.0:  # measured by the depth sensor: no need to infer it from sizes
        return state.sensor_depth_m
    img_px = state.image_joints_px
    if img_px.shape[0] != state.joints.shape[0] or not np.any(img_px != 0.0):
        return state.depth_m

    def _in_frame(pt: np.ndarray) -> bool:
        return 4.0 <= float(pt[0]) <= frame_w - 4.0 and 4.0 <= float(pt[1]) <= frame_h - 4.0

    num_m = 0.0
    den_px = 0.0
    # 1) Shoulder-to-shoulder span (primary when sitting close / hips off-screen).
    if min(float(state.visibility[LEFT_SHOULDER]), float(state.visibility[RIGHT_SHOULDER])) >= 0.45:
        p_l, p_r = img_px[LEFT_SHOULDER], img_px[RIGHT_SHOULDER]
        if _in_frame(p_l) and _in_frame(p_r):
            d3 = state.joints[LEFT_SHOULDER] - state.joints[RIGHT_SHOULDER]
            len_xy = math.hypot(float(d3[0]), float(d3[1]))
            len_px = math.hypot(float(p_l[0] - p_r[0]), float(p_l[1] - p_r[1]))
            if len_xy >= 0.10 and len_px >= 30.0:
                w = len_xy * len_xy
                num_m += w * len_xy
                den_px += w * len_px

    # 2) Vertical torso span (yaw-invariant whenever hips are also in frame).
    if (
        min(
            float(state.visibility[LEFT_SHOULDER]),
            float(state.visibility[RIGHT_SHOULDER]),
            float(state.visibility[LEFT_HIP]),
            float(state.visibility[RIGHT_HIP]),
        )
        >= 0.45
    ):
        sh_px = 0.5 * (img_px[LEFT_SHOULDER] + img_px[RIGHT_SHOULDER])
        hip_px = 0.5 * (img_px[LEFT_HIP] + img_px[RIGHT_HIP])
        if _in_frame(sh_px) and _in_frame(hip_px):
            d3 = state.shoulder_center - state.hip_center
            len_xy = math.hypot(float(d3[0]), float(d3[1]))
            len_px = math.hypot(float(sh_px[0] - hip_px[0]), float(sh_px[1] - hip_px[1]))
            if len_xy >= 0.15 and len_px >= 40.0:
                w = 1.5 * len_xy * len_xy
                num_m += w * len_xy
                den_px += w * len_px

    if den_px <= 1e-3:
        return state.depth_m
    return float(np.clip(focal_px * (num_m / den_px), 0.45, 6.0))


# Turns smaller than this are pose noise when someone faces the mirror (measured: 13 deg on a person
# standing square to the Kinect), and they slide the front of the garment off to one side.
YAW_IGNORED_DEG = 15.0
YAW_TRUSTED_DEG = 35.0  # from here the measured turn is used as it is


def straighten_small_yaw(joints: np.ndarray) -> np.ndarray:
    """Joints turned back to square-on when the shoulders are nearly square to the camera.

    Facing away counts as square too. Between the two limits the correction fades out smoothly.
    """
    d = joints[LEFT_SHOULDER] - joints[RIGHT_SHOULDER]
    yaw = math.atan2(-float(d[2]), float(d[0]))
    off = yaw - math.pi * round(yaw / math.pi)
    u = (abs(math.degrees(off)) - YAW_IGNORED_DEG) / (YAW_TRUSTED_DEG - YAW_IGNORED_DEG)
    u = min(max(u, 0.0), 1.0)
    a = -off * (1.0 - u * u * (3.0 - 2.0 * u))
    if abs(a) < 1e-6:
        return joints
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    mid = 0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP])
    return ((joints - mid) @ rot.T + mid).astype(np.float32)


def place_body_joints_in_camera_space(
    state: BodyState,
    frame_w: int,
    frame_h: int,
    fov_horizontal_deg: float,
) -> np.ndarray:
    """Translate `state.joints` (33, 3) into OpenGL camera space (meters) aligned to video pixels.

    Matches both 2D scale (depth) and 2D position (x, y) across all in-frame torso joints so
    shoulders and chest stay glued to the video even with uncalibrated FOV or off-screen hips.
    """
    focal_px = compute_focal_px(frame_w, fov_horizontal_deg)
    depth_m = image_matched_depth(state, frame_w, frame_h, focal_px)
    state = replace(state, joints=straighten_small_yaw(state.joints))
    off_z = -depth_m - float(state.hip_center[2])

    img_px = state.image_joints_px
    has_img_px = img_px.shape[0] == state.joints.shape[0] and bool(np.any(img_px != 0.0))
    if has_img_px:
        w_sum = 0.0
        ox_sum = 0.0
        oy_sum = 0.0
        for idx in _ANCHOR_JOINTS:
            vis = float(state.visibility[idx])
            px_x, px_y = float(img_px[idx, 0]), float(img_px[idx, 1])
            if vis < 0.40 or not (4.0 <= px_x <= frame_w - 4.0 and 4.0 <= px_y <= frame_h - 4.0):
                continue
            z_cam = max(-(float(state.joints[idx, 2]) + off_z), 0.25)
            ox_i = (px_x - frame_w * 0.5) * z_cam / focal_px - float(state.joints[idx, 0])
            oy_i = -(px_y - frame_h * 0.5) * z_cam / focal_px - float(state.joints[idx, 1])
            ox_sum += vis * ox_i
            oy_sum += vis * oy_i
            w_sum += vis
        if w_sum > 0.0:
            offset = np.array([ox_sum / w_sum, oy_sum / w_sum, off_z], dtype=np.float32)
            placed = (state.joints + offset).astype(np.float32)
            # Snap visible shoulders, elbows, and wrists directly to their exact 2D webcam pixels
            # at their 3D depth so long sleeves and cuffs track real arm/hand movements pixel-tight.
            for idx in _PIXEL_SNAP_ARM_JOINTS:
                vis = float(state.visibility[idx])
                px_x, px_y = float(img_px[idx, 0]), float(img_px[idx, 1])
                if vis < 0.45 or not (6.0 <= px_x <= frame_w - 6.0 and 6.0 <= px_y <= frame_h - 6.0):
                    continue
                exact = unproject_joint_at_depth(
                    img_px[idx], float(placed[idx, 2]), frame_w, frame_h, fov_horizontal_deg
                )
                blend = float(np.clip((vis - 0.45) / 0.35, 0.0, 1.0))
                placed[idx, 0] = (1.0 - blend) * placed[idx, 0] + blend * exact[0]
                placed[idx, 1] = (1.0 - blend) * placed[idx, 1] + blend * exact[1]
            return placed

    root_cam = body_root_world_pos(state.root_screen_px, frame_w, frame_h, depth_m, fov_horizontal_deg)
    offset = root_cam - state.hip_center
    return (state.joints + offset).astype(np.float32)


def _orthonormal_basis(y_axis: np.ndarray, right_hint: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Return right (+X) and forward (+Z) unit vectors orthonormal to unit `y_axis`."""
    if right_hint is not None:
        hint = np.asarray(right_hint, dtype=np.float32)
        proj = hint - float(np.dot(hint, y_axis)) * y_axis
        norm = float(np.linalg.norm(proj))
        if norm > 1e-5:
            x_axis = proj / norm
            z_axis = np.cross(x_axis, y_axis)
            z_norm = float(np.linalg.norm(z_axis))
            if z_norm > 1e-5:
                return x_axis, z_axis / z_norm

    fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(y_axis, fallback))) > 0.9:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    z_axis = np.cross(fallback, y_axis)
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-6)
    x_axis = np.cross(y_axis, z_axis)
    return x_axis.astype(np.float32), z_axis.astype(np.float32)


def segment_transform_matrix(
    p_start: np.ndarray,
    p_end: np.ndarray,
    radius_x_m: float,
    radius_z_m: float | None = None,
    right_hint: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build row-major 4x4 model matrix placing a unit Y-aligned capsule [-0.5, 0.5] along a bone.

    Returns None if the segment is degenerate (length < 1 mm) so callers skip drawing instead of NaNs.
    """
    a = np.asarray(p_start, dtype=np.float32)
    b = np.asarray(p_end, dtype=np.float32)
    diff = b - a
    length = float(np.linalg.norm(diff))
    if not math.isfinite(length) or length < 1e-3:
        return None

    y_axis = diff / length
    x_axis, z_axis = _orthonormal_basis(y_axis, right_hint)
    rz = radius_x_m if radius_z_m is None else radius_z_m
    center = 0.5 * (a + b)

    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = x_axis * float(radius_x_m)
    m[:3, 1] = y_axis * length
    m[:3, 2] = z_axis * float(rz)
    m[:3, 3] = center
    return m


def sphere_transform_matrix(center: np.ndarray, radius_m: float) -> np.ndarray:
    """Build row-major 4x4 model matrix for a unit sphere at `center` (m) with `radius_m` (m)."""
    c = np.asarray(center, dtype=np.float32)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = radius_m
    m[1, 1] = radius_m
    m[2, 2] = radius_m
    m[:3, 3] = c
    return m


LIGHT_MAP_SIZE = (80, 60)


def compute_light_map(frame_bgr: np.ndarray, person_mask: np.ndarray | None) -> np.ndarray:
    """How much light falls from left to right, as a small uint8 picture: 128 = the person's average.

    One value per column (the median of the person's pixels in it), the same from top to bottom: light
    from a window on one side is kept, while a light top over dark trousers is not. Copying brightness
    in both directions printed those clothes onto the garment, which then looked transparent.
    """
    w, h = LIGHT_MAP_SIZE
    small = cv2.resize(frame_bgr[::4, ::4], LIGHT_MAP_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    person = np.ones(gray.shape, bool)
    if person_mask is not None:
        found = cv2.resize(person_mask, LIGHT_MAP_SIZE, interpolation=cv2.INTER_NEAREST) > 127
        if int(found.sum()) >= 40:
            person = found
    ref = float(np.median(gray[person]))
    used = person.sum(axis=0) >= 4
    if not used.any():
        return np.full((h, w), 128, np.uint8)
    columns = np.nanmedian(np.where(person[:, used], gray[:, used], np.nan), axis=0)
    row = np.interp(np.arange(w), np.flatnonzero(used), columns).astype(np.float32)
    row = cv2.GaussianBlur(row[None, :], (0, 0), 6.0, borderType=cv2.BORDER_REPLICATE)
    light = np.clip(row * (128.0 / max(ref, 8.0)), 0.0, 255.0).astype(np.uint8)
    return np.repeat(light, h, axis=0)


FOLD_MAP_SIZE = (320, 240)


def compute_fold_map(frame_bgr: np.ndarray, person_mask: np.ndarray | None) -> np.ndarray:
    """The wrinkles of what the person is really wearing, as a uint8 picture: 128 = flat cloth.

    Brightness divided by its own blur, so colour and overall light drop out and only folds and creases
    are left. Outside the person, and near their outline (where the wall would read as a fold), it is flat.
    The garment shader multiplies by it, so the virtual cloth creases where the real one does.
    """
    gray = cv2.cvtColor(
        cv2.resize(frame_bgr, FOLD_MAP_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    g = gray.astype(np.float32) + 12.0  # offset: camera noise in dark areas is not a fold
    if person_mask is None:
        inside = np.ones(g.shape, np.float32)
    else:
        person = cv2.resize(person_mask, FOLD_MAP_SIZE, interpolation=cv2.INTER_NEAREST) > 127
        # only the garment they wear on top: much darker or lighter is trousers or something else, and
        # the margin keeps its hem and collar from being drawn through as a line
        usual = float(np.median(g[person])) if person.any() else 0.0
        cloth = person & (g > 0.72 * usual) & (g < 1.35 * usual)
        cloth = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        inside = cv2.erode(cloth, np.ones((17, 17), np.uint8)).astype(np.float32)
    # blurred over the person only, so the background does not bleed in at the edges
    base = cv2.GaussianBlur(g * inside, (0, 0), 6.0) / np.maximum(cv2.GaussianBlur(inside, (0, 0), 6.0), 1e-3)
    ratio = cv2.GaussianBlur(g, (0, 0), 1.0) / np.maximum(base, 1.0)
    weight = cv2.GaussianBlur(inside, (0, 0), 4.0) * inside
    bend = ratio - 1.0
    # a fold changes the brightness a little; a big jump is another garment starting (trousers, skin)
    bend *= np.exp(-np.square(bend / 0.17))
    bend = cv2.GaussianBlur(bend * weight, (0, 0), 1.2)
    ratio = 1.0 + bend
    return (ratio * 128.0).astype(np.uint8)


def compute_frame_luminance(frame_bgr: np.ndarray) -> float:
    """Estimate average scene luminance in [0..1] via cheap 16x subsampling (<0.05 ms)."""
    if frame_bgr.size == 0:
        return 0.5
    sub = frame_bgr[::16, ::16]
    # ITU-R BT.601 luminance weights for BGR channel order.
    lum = 0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]
    return float(np.clip(float(np.mean(lum)) / 255.0, 0.0, 1.0))


def compute_frame_ambient_rgb(
    frame_bgr: np.ndarray, person_mask: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Estimate subtle room light RGB tint (normalized around 1.0) via 16x subsampling."""
    if frame_bgr.size == 0:
        return (1.0, 1.0, 1.0)
    sub = _lighting_subsample(frame_bgr, person_mask)
    b = float(np.mean(sub[:, 0]))
    g = float(np.mean(sub[:, 1]))
    r = float(np.mean(sub[:, 2]))
    avg = max((r + g + b) / 3.0, 1.0)
    # Blend 35% toward the room's color cast so garments match warm/cool lighting naturally.
    return (
        float(np.clip(0.65 + 0.35 * (r / avg), 0.80, 1.20)),
        float(np.clip(0.65 + 0.35 * (g / avg), 0.80, 1.20)),
        float(np.clip(0.65 + 0.35 * (b / avg), 0.80, 1.20)),
    )


def _lighting_subsample(frame_bgr: np.ndarray, person_mask: np.ndarray | None) -> np.ndarray:
    """Return a tiny lighting sample, preferring visible person pixels when available."""
    sub = frame_bgr[::16, ::16]
    if person_mask is None or person_mask.ndim != 2 or person_mask.size == 0:
        return sub.reshape(-1, 3)
    small_mask = cv2.resize(person_mask, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_AREA) > 127
    pixels = sub[small_mask]
    return pixels if len(pixels) >= 8 else sub.reshape(-1, 3)


def compute_frame_light_dir(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    """Estimate normalized key-light direction from webcam brightness gradients (<0.05 ms)."""
    if frame_bgr.size == 0 or frame_bgr.shape[0] < 16 or frame_bgr.shape[1] < 16:
        return (0.25, 0.65, 0.72)
    sub = frame_bgr[::16, ::16]
    lum = (0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]).astype(np.float32)
    avg = max(float(np.mean(lum)), 10.0)
    mid_x = max(lum.shape[1] // 2, 1)
    mid_y = max(lum.shape[0] // 2, 1)
    left_m = float(np.mean(lum[:, :mid_x]))
    right_m = float(np.mean(lum[:, mid_x:]))
    top_m = float(np.mean(lum[:mid_y, :]))
    bot_m = float(np.mean(lum[mid_y:, :]))

    lx = float(np.clip(2.0 * (right_m - left_m) / avg, -0.82, 0.82))
    ly = float(np.clip(0.40 + 1.3 * (top_m - bot_m) / avg, 0.08, 0.88))
    lz = 0.72
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    return (lx / norm, ly / norm, lz / norm)


def compute_frame_black_white_levels(frame_bgr: np.ndarray) -> tuple[float, float]:
    """Estimate webcam shadow black-floor and highlight ceiling [0..1] via 16x subsampling."""
    if frame_bgr.size == 0:
        return (0.06, 0.96)
    sub = frame_bgr[::16, ::16]
    lum = (0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]).astype(np.float32) / 255.0
    # Real indoor webcams have lifted blacks (~0.06..0.22); matching them avoids harsh CGI contrast.
    black_floor = float(np.clip(float(np.percentile(lum, 5)) * 0.72, 0.03, 0.22))
    white_ceil = float(np.clip(float(np.percentile(lum, 98)), 0.72, 1.0))
    return (black_floor, max(white_ceil, black_floor + 0.45))
