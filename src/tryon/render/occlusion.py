"""Which pixels are really your arm or hand, in front of your body? Decided by the depth sensor.

The pose says roughly where each arm is; depth says, pixel by pixel, whether something there is in
front of the torso. Only the area around the arms is looked at, so noisy depth cannot eat the shirt.
"""

from __future__ import annotations

import cv2
import numpy as np

from tryon.body import (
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
IN_FRONT_M = 0.05  # over the body, an arm must be this much nearer than the torso
BESIDE_M = 0.10  # beside the body, anything not clearly behind it counts
BARE_ARM_FROM = 0.62  # a short sleeve covers the upper arm down to about here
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
    long_sleeves: bool = False,
) -> np.ndarray | None:
    """(H, W) uint8 the size of depth_mm: 255 where the real arm/hand must stay visible.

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

    wide, narrow = (
        _arm_region((h, w), px, visibility, long_sleeves, radius_scale, FOREARM_RADIUS_M[k], HAND_RADIUS_M[k])
        for k in (0, 1)
    )
    region = np.where(torso > 0, wide, narrow)
    if not region.any():
        return region

    # torso distance by row (chest and waist differ), read where no arm is in the way
    clear = read & (region == 0)
    if int(clear.sum()) < 80:
        clear = read
    middle = float((px[LEFT_SHOULDER, 1] + px[RIGHT_SHOULDER, 1] + px[LEFT_HIP, 1] + px[RIGHT_HIP, 1]) / 4)
    rows = np.arange(h)[:, None]
    refs = []
    for half in (rows < middle, rows >= middle):
        values = depth_mm[clear & half]
        refs.append(float(np.percentile(values, 60)) if values.size >= 40 else rough_mm)
    chest_y = float((px[LEFT_SHOULDER, 1] + px[RIGHT_SHOULDER, 1]) / 2)
    waist_y = float((px[LEFT_HIP, 1] + px[RIGHT_HIP, 1]) / 2)
    span = max(waist_y - chest_y, 1.0)
    along = np.clip((np.arange(h) - (chest_y + 0.25 * span)) / (0.5 * span), 0.0, 1.0)
    ref = (refs[0] + along * (refs[1] - refs[0]))[:, None]

    limit = np.where(torso > 0, ref - IN_FRONT_M * 1000.0, ref + BESIDE_M * 1000.0)
    front = ((region > 0) & (depth_mm > 0) & (depth_mm < limit)).astype(np.uint8) * 255
    return cv2.morphologyEx(front, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _arm_region(
    shape: tuple[int, int],
    px: np.ndarray,
    visibility: np.ndarray,
    long_sleeves: bool,
    radius_scale: float,
    forearm_m: float,
    hand_m: float,
) -> np.ndarray:
    """1 where a bare arm or hand may be (a long sleeve leaves only the hands bare)."""
    region = np.zeros(shape, np.uint8)
    thick = max(int(2 * forearm_m * radius_scale), 3)
    for shoulder, elbow, wrist, index, pinky in _ARMS:
        if visibility[elbow] < _MIN_VIS:
            continue
        if not long_sleeves and visibility[shoulder] >= _MIN_VIS:
            cuff = px[shoulder] + BARE_ARM_FROM * (px[elbow] - px[shoulder])
            cv2.line(region, _pt(cuff), _pt(px[elbow]), 1, thick)
        if visibility[wrist] < _MIN_VIS:
            continue
        if not long_sleeves:
            cv2.line(region, _pt(px[elbow]), _pt(px[wrist]), 1, thick)
        hand = px[wrist]
        if min(visibility[index], visibility[pinky]) >= _MIN_VIS:
            hand = (px[index] + px[pinky]) / 2
        cv2.circle(region, _pt(hand), max(int(hand_m * radius_scale), 3), 1, -1)
    return region


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(np.clip(p[0], -10000, 10000)), int(np.clip(p[1], -10000, 10000))
