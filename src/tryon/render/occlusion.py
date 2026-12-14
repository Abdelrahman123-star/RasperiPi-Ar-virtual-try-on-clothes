"""Which pixels are really your arm or hand, in front of your body? Decided by the depth sensor.

The pose says roughly where each arm is; depth says, pixel by pixel, whether something there is in
front of the torso. Only the area around the arms is looked at, so noisy depth cannot eat the shirt.
"""

from __future__ import annotations

import cv2
import numpy as np

from tryon.body import (
    ASSUMED_HALF_DEPTH_M,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

# (over the body, beside it). Over the body depth trims a generous area to the real arm; beside it the
# area must be only as wide as an arm, or it would also nick the side of the shirt.
FOREARM_RADIUS_M = (0.07, 0.045)
HAND_RADIUS_M = (0.09, 0.065)
# An arm lying on the body is at least this much nearer than the skin next to it (arms are thicker
# than 5 cm), so the margin computed from noise is never allowed to grow past it.
MARGIN_M = (0.015, 0.05)
SIDE_ON_M = 0.2  # one shoulder this much nearer than the other = seen from the side
_MIN_VIS = 0.3
_ARMS = (
    (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY),
    (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY),
)


def arm_front_mask(
    depth_mm: np.ndarray,
    image_px: np.ndarray,
    visibility: np.ndarray,
    frame_size: tuple[int, int],
    focal_px: float,
    sleeve_end: float = 0.0,
    half_depth_m: float = 0.0,
    joints: np.ndarray | None = None,
) -> np.ndarray | None:
    """(H, W) uint8 the size of depth_mm: 255 where the real arm/hand must stay visible.

    sleeve_end: where the worn sleeve stops, in upper-arm lengths from the shoulder (1 = elbow).
    Nothing between the shoulder and that point is ever cut, because the sleeve is around the arm there.
    joints: the tracker's 3D joints (z towards the camera), to tell a side view from a front view.
    half_depth_m: the person's measured chest half depth (0 = not measured, 10 cm assumed).
    None when the torso distance cannot be read (then the caller uses its estimated shapes).
    """
    h, w = depth_mm.shape
    scale = w / frame_size[0]
    px = image_px * scale

    corners = [LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_HIP, LEFT_HIP]
    torso = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(torso, cv2.convexHull(px[corners].astype(np.int32)), 1)
    read = (torso > 0) & (depth_mm > 0)
    if int(read.sum()) < 80:
        return None
    rough_mm = float(np.percentile(depth_mm[read], 70))
    radius_scale = focal_px * scale / (rough_mm / 1000.0)  # metres -> depth-picture pixels

    # Side-on, one arm is on the camera's side of the body and the other may be hidden behind it
    near = None
    if joints is not None:
        turn = float(joints[LEFT_SHOULDER, 2] - joints[RIGHT_SHOULDER, 2])
        if abs(turn) > SIDE_ON_M:
            near = 0 if turn > 0 else 1
            far = _ARMS[1 - near]
            middle = float(joints[[LEFT_SHOULDER, RIGHT_SHOULDER], 2].mean())
            if joints[far[2], 2] < middle:  # its wrist is behind the body: nothing of it to show
                visibility = visibility.copy()
                visibility[[far[1], far[2]]] = 0.0

    wide, narrow = (
        _arm_region((h, w), px, visibility, sleeve_end, radius_scale, FOREARM_RADIUS_M[k], HAND_RADIUS_M[k])
        for k in (0, 1)
    )
    region = np.where(torso > 0, wide, narrow)
    if not region.any():
        return region

    # the torso surface, fitted where no arm is in the way, and how far it really scatters around it
    clear = read & (region == 0)
    if int(clear.sum()) < 80:
        clear = read
    surface, scatter_m, front_mm = _fit_surface(depth_mm, clear, region > 0)
    noise_m = kinect_noise_m(rough_mm / 1000.0)
    margin_mm = 1000.0 * float(np.clip(3.0 * np.hypot(noise_m, scatter_m), *MARGIN_M))

    # over the body an arm is clearly nearer than the fitted surface; beside it, an arm hangs level with
    # the middle of the body, one half depth behind the chest front
    middle_mm = front_mm + 1000.0 * (half_depth_m or ASSUMED_HALF_DEPTH_M)
    limit = np.where(torso > 0, surface - margin_mm, middle_mm + margin_mm)
    if near is not None:
        # the near arm cannot be inside the chest, so it needs no margin against the chest's surface
        only = np.zeros_like(visibility)
        only[list(_ARMS[near])] = visibility[list(_ARMS[near])]
        band = _arm_region((h, w), px, only, sleeve_end, radius_scale, FOREARM_RADIUS_M[0], HAND_RADIUS_M[0])
        limit = np.where(band > 0, middle_mm + margin_mm, limit)
    front = ((region > 0) & (depth_mm > 0) & (depth_mm < limit)).astype(np.uint8) * 255
    front = cv2.morphologyEx(front, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(front, (5, 5), 0)  # soft edge instead of depth-pixel stairs


def kinect_noise_m(distance_m: float) -> float:
    """Standard deviation of one Kinect v1 depth reading (Nguyen, Izadi and Lovell, 2012)."""
    return 0.0012 + 0.0019 * (distance_m - 0.4) ** 2


def _fit_surface(
    depth_mm: np.ndarray, clear: np.ndarray, wanted: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Least-squares torso surface z = f(x, y), evaluated at the wanted pixels (0 elsewhere).

    Curved across the body, straight up and down. Returns (surface_mm, scatter_m, front_mm).
    """
    ys, xs = np.nonzero(clear)
    step = max(len(xs) // 1200, 1)
    xs, ys = xs[::step], ys[::step]
    z = depth_mm[ys, xs].astype(np.float64)
    cx, cy, size = float(xs.mean()), float(ys.mean()), max(float(np.ptp(xs)), 1.0)

    def terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, v = (x - cx) / size, (y - cy) / size
        return np.stack([np.ones_like(u), u, v, u * u], axis=1)

    a = terms(xs, ys)
    keep = np.ones(len(z), bool)
    for _ in range(3):  # drop what is not torso (a hand, a fold, the background) and fit again
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        error = z - a @ coef
        spread = 1.4826 * float(np.median(np.abs(error[keep] - np.median(error[keep]))))
        keep = np.abs(error) < max(3.0 * spread, 15.0)
        if keep.sum() < 40:
            keep = np.ones(len(z), bool)
            break

    surface = np.zeros(depth_mm.shape, np.float32)
    wy, wx = np.nonzero(wanted)
    surface[wy, wx] = terms(wx, wy) @ coef
    scatter = float(np.sqrt(np.mean((z[keep] - a[keep] @ coef) ** 2))) / 1000.0
    return surface, scatter, float(np.percentile(z[keep], 5))


def _arm_region(
    shape: tuple[int, int],
    px: np.ndarray,
    visibility: np.ndarray,
    sleeve_end: float,
    radius_scale: float,
    forearm_m: float,
    hand_m: float,
) -> np.ndarray:
    """1 where a bare arm or hand may be: below the end of the sleeve, plus the hands."""
    region = np.zeros(shape, np.uint8)
    half = max(forearm_m * radius_scale, 1.5)
    for shoulder, elbow, wrist, index, pinky in _ARMS:
        if visibility[elbow] < _MIN_VIS:
            continue
        upper = px[elbow] - px[shoulder]
        bare_upper = 0.0  # pixels of upper arm showing below the sleeve
        if sleeve_end < 1.0 and visibility[shoulder] >= _MIN_VIS:
            _band(region, px[shoulder] + sleeve_end * upper, px[elbow], half)
            bare_upper = (1.0 - sleeve_end) * float(np.linalg.norm(upper))
        if visibility[wrist] < _MIN_VIS:
            continue
        if sleeve_end < 2.0:
            fore = px[wrist] - px[elbow]
            length = max(float(np.linalg.norm(fore)), 1e-6)
            # a bent elbow must not reach back past the cuff, so start that much down the forearm
            skip = min(max(half - bare_upper, 0.0) / length, 1.0)
            _band(region, px[elbow] + max(sleeve_end - 1.0, skip) * fore, px[wrist], half)
            if bare_upper >= half:
                cv2.circle(region, _pt(px[elbow]), int(half), 1, -1)
        hand = px[wrist]
        if min(visibility[index], visibility[pinky]) >= _MIN_VIS:
            hand = (px[index] + px[pinky]) / 2
        cv2.circle(region, _pt(hand), max(int(hand_m * radius_scale), 3), 1, -1)
    return region


def _band(region: np.ndarray, start: np.ndarray, end: np.ndarray, half: float) -> None:
    """A strip from start to end with flat ends (a thick line would stick out past them)."""
    along = end - start
    length = float(np.linalg.norm(along))
    if length < 1.0:
        return
    side = np.array([-along[1], along[0]]) / length * half
    corners = np.array([_pt(start + side), _pt(end + side), _pt(end - side), _pt(start - side)], np.int32)
    cv2.fillConvexPoly(region, corners, 1)


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(np.clip(p[0], -10000, 10000)), int(np.clip(p[1], -10000, 10000))
