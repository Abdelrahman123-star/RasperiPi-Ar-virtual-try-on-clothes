"""Measure the person with the depth sensor: distance, body widths, neck width and chest depth.

The sensor reports, for every pixel, how far the surface is. A width in pixels times that distance,
divided by the focal length, is a width in metres. Only the front of the body is visible; the back is
assumed to mirror it.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from tryon.body import (
    ASSUMED_HALF_DEPTH_M,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

# plausible adult sizes; a reading outside them is discarded, not clipped
LIMITS_M = {
    "chest_half_width_m": (0.12, 0.27),
    "waist_half_width_m": (0.11, 0.27),
    "hip_half_width_m": (0.12, 0.28),
    "neck_width_m": (0.07, 0.19),
    "chest_half_depth_m": (0.06, 0.18),
}
_ARM_RADIUS_M = 0.05
_EDGE_AT = 0.9  # chest depth is read this far from the centre towards the side
_CHEST_ROW, _WAIST_ROW = 0.30, 0.65  # fractions of the way from shoulders to hips


def torso_depth_m(
    depth_mm: np.ndarray, image_px: np.ndarray, visibility: np.ndarray, frame_width: int
) -> float | None:
    """Distance to the front of the torso. An arm held in front does not change it much."""
    if min(visibility[LEFT_SHOULDER], visibility[RIGHT_SHOULDER]) < 0.5:
        return None
    px = image_px * (depth_mm.shape[1] / frame_width)
    quad = np.zeros(depth_mm.shape, np.uint8)
    corners = px[[LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_HIP, LEFT_HIP]].astype(np.int32)
    cv2.fillConvexPoly(quad, cv2.convexHull(corners), 1)
    read = depth_mm[(quad > 0) & (depth_mm > 0)]
    if read.size < 80:
        return None
    return float(np.percentile(read, 60)) / 1000.0


class SensorDistance:
    """Smoothed distance from the camera to the middle of the body, for placing the clothes."""

    def __init__(self, tau_s: float = 0.2) -> None:
        self.tau_s = tau_s
        self.value = 0.0  # 0 = unknown
        self._t: float | None = None

    def reset(self) -> None:
        self.value, self._t = 0.0, None

    def update(self, front_m: float | None, half_depth_m: float, now_s: float) -> float:
        """front_m from torso_depth_m (None keeps the last value)."""
        if front_m is None:
            return self.value
        # the middle of the body is behind the front surface by nearly the whole half depth
        middle = front_m + 0.9 * (half_depth_m or ASSUMED_HALF_DEPTH_M)
        if self._t is None or abs(middle - self.value) > 0.5:
            self.value = middle
        else:
            self.value += (1.0 - math.exp(-max(now_s - self._t, 0.0) / self.tau_s)) * (middle - self.value)
        self._t = now_s
        return self.value


def measure_body(
    depth_mm: np.ndarray,
    image_px: np.ndarray,
    visibility: np.ndarray,
    frame_size: tuple[int, int],
    focal_px: float,
) -> dict[str, float]:
    """One frame's measurements in metres (keys of LIMITS_M); NaN where this frame cannot tell."""
    out = dict.fromkeys(LIMITS_M, math.nan)
    distance = torso_depth_m(depth_mm, image_px, visibility, frame_size[0])
    if distance is None:
        return out
    h, w = depth_mm.shape
    scale = w / frame_size[0]
    px = image_px * scale
    focal = focal_px * scale
    body = (depth_mm > (distance - 0.35) * 1000) & (depth_mm < (distance + 0.25) * 1000)
    arms = np.zeros((h, w), np.uint8)
    thick = max(int(2 * _ARM_RADIUS_M * focal / distance), 3)
    for a, b in (
        (LEFT_SHOULDER, LEFT_ELBOW),
        (LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW),
        (RIGHT_ELBOW, RIGHT_WRIST),
    ):
        if min(visibility[a], visibility[b]) >= 0.3:
            start = px[a] + (0.35 * (px[b] - px[a]) if a in (LEFT_SHOULDER, RIGHT_SHOULDER) else 0)
            cv2.line(arms, start.astype(int), px[b].astype(int), 1, thick)

    shoulders = (px[LEFT_SHOULDER] + px[RIGHT_SHOULDER]) / 2
    hips = (px[LEFT_HIP] + px[RIGHT_HIP]) / 2
    hips_seen = min(visibility[LEFT_HIP], visibility[RIGHT_HIP]) >= 0.5 and hips[1] < h - 3

    def run(row: int, column: int) -> tuple[int, int, bool] | None:
        """Body pixels left and right of column, and whether both ends are real body edges."""
        if not (0 <= row < h and 0 <= column < w) or not body[row, column]:
            return None
        free = body[row] & (arms[row] == 0)
        left = right = column
        while left > 0 and free[left - 1]:
            left -= 1
        while right < w - 1 and free[right + 1]:
            right += 1
        clean = left > 0 and right < w - 1 and not body[row, left - 1] and not body[row, right + 1]
        return left, right, clean

    def width_m(row: int, left: int, right: int) -> float:
        rim = max((right - left) // 12, 1)
        edges = np.concatenate([depth_mm[row, left : left + rim], depth_mm[row, right - rim + 1 : right + 1]])
        return (right - left + 1) * float(np.median(edges)) / 1000.0 / focal

    def along_torso(fraction: float) -> tuple[list[float], list[float]]:
        """Half widths and half depths from a few rows around that height."""
        widths, depths = [], []
        for offset in (-4, -2, 0, 2, 4):
            centre = shoulders + fraction * (hips - shoulders)
            row = int(centre[1]) + offset
            found = run(row, int(centre[0]))
            if found is None or not found[2]:
                continue
            left, right, _ = found
            widths.append(width_m(row, left, right) / 2)
            middle, half = (left + right) / 2, (right - left) / 2
            line = depth_mm[row].astype(np.float32)
            near = line[int(middle - 0.15 * half) : int(middle + 0.15 * half) + 1]
            sides = np.concatenate(
                [
                    line[int(middle + s * _EDGE_AT * half) - 1 : int(middle + s * _EDGE_AT * half) + 2]
                    for s in (-1, 1)
                ]
            )
            # an ellipse of half depth b has receded b * (1 - sqrt(1 - x^2)) at x of the half width
            drop = (float(np.median(sides)) - float(np.median(near))) / 1000.0
            depths.append(drop / (1.0 - math.sqrt(1.0 - _EDGE_AT**2)))
        return widths, depths

    def keep(name: str, values: list[float]) -> None:
        if values:
            value = float(np.median(values))
            if LIMITS_M[name][0] <= value <= LIMITS_M[name][1]:
                out[name] = value

    if hips_seen:
        widths, depths = along_torso(_CHEST_ROW)
        keep("chest_half_width_m", widths)
        keep("chest_half_depth_m", depths)
        keep("waist_half_width_m", along_torso(_WAIST_ROW)[0])
        keep("hip_half_width_m", along_torso(1.0)[0])

    if min(visibility[NOSE], visibility[MOUTH_LEFT], visibility[MOUTH_RIGHT]) >= 0.5:
        mouth = float(px[[MOUTH_LEFT, MOUTH_RIGHT], 1].mean())
        column = int(px[NOSE, 0])
        necks = []
        for row in range(int(mouth + 0.35 * (shoulders[1] - mouth)), int(shoulders[1] - 2)):
            found = run(row, column)
            if found is not None and found[2]:
                necks.append(width_m(row, found[0], found[1]))
        if necks:
            keep("neck_width_m", [float(np.percentile(necks, 15))])  # the narrowest part
    return out
