"""Measure the person with the depth sensor: distance, body widths, neck width and chest depth.

The sensor reports, for every pixel, how far the surface is. A width in pixels times that distance,
divided by the focal length, is a width in metres. Only the front of the body is visible; the back is
assumed to mirror it.

Without a depth sensor (webcam, Raspberry Pi) outline_depth_mm() turns the pose model's person outline
into a flat depth picture at the distance the renderer draws the body at, so the same functions measure
widths from the outline in the renderer's own scale.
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
    WAIST_ROW,
    BodyState,
)
from tryon.render.camera_math import image_matched_depth

# plausible adult sizes; a reading outside them is discarded, not clipped
LIMITS_M = {
    "chest_half_width_m": (0.12, 0.27),
    "waist_half_width_m": (0.11, 0.27),
    "hip_half_width_m": (0.12, 0.28),
    "neck_width_m": (0.07, 0.19),
    "chest_half_depth_m": (0.06, 0.18),
    "upper_arm_radius_m": (0.035, 0.075),
    "shoulder_rise_m": (0.025, 0.10),
}
_ARM_RADIUS_M = 0.05
DEPTH_TO_WIDTH = 0.70  # typical adult chest depth / width; used until the person has been seen side-on
_SIDE_ON = 0.3  # shoulders seen narrower than this share of the torso height = side view
_CHEST_ROW = 0.30  # fraction of the way from shoulders to hips (waist: body.WAIST_ROW)
OUTLINE_UNRELIABLE = ("upper_arm_radius_m",)  # an outline cannot tell an arm from the body it touches


def outline_depth_mm(state: BodyState, focal_px: float) -> np.ndarray | None:
    """A depth picture made from the person outline: every person pixel at the distance the renderer
    places the body at. Widths read from it therefore come out in the scale the clothes are drawn in.

    None without an outline. The picture has the frame's aspect ratio (the mask may be rounded)."""
    fw, fh = state.frame_size_px
    if state.mask is None or state.mask.size == 0 or focal_px <= 0 or fw <= 0 or fh <= 0:
        return None
    distance = image_matched_depth(state, fw, fh, focal_px)
    mw = state.mask.shape[1]
    mask = cv2.resize(state.mask, (mw, max(round(mw * fh / fw), 1)), interpolation=cv2.INTER_NEAREST)
    return np.where(mask > 127, np.uint16(round(distance * 1000.0)), np.uint16(0))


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


def _limb_radii(depth_mm: np.ndarray, start: np.ndarray, end: np.ndarray, focal: float) -> list[float]:
    """Half thickness across a limb at a few places between its joints (depth-image pixels).

    A place counts only where both sides of the limb end against something much farther or nearer,
    so an arm lying against the body is not measured together with the body.
    """
    h, w = depth_mm.shape
    along = end - start
    length = float(np.hypot(*along))
    if length < 12:  # pointing at the camera: its sides are not where this would look
        return []
    across = np.array([-along[1], along[0]]) / length
    found = []
    for t in (0.5, 0.6, 0.7, 0.8):
        centre = start + t * along
        x, y = int(centre[0]), int(centre[1])
        if not (0 <= x < w and 0 <= y < h) or depth_mm[y, x] == 0:
            continue
        z = float(depth_mm[y, x])
        steps = []
        for sign in (1, -1):
            for k in range(1, 30):
                u, v = (centre + sign * k * across).astype(int)
                if not (0 <= u < w and 0 <= v < h):
                    break
                if depth_mm[v, u] == 0 or abs(float(depth_mm[v, u]) - z) > 120:
                    steps.append(k - 1)
                    break
        if len(steps) == 2:
            found.append((sum(steps) + 1) * z / 1000.0 / focal / 2)
    return found


def side_half_depth_m(
    depth_mm: np.ndarray,
    image_px: np.ndarray,
    visibility: np.ndarray,
    frame_size: tuple[int, int],
    focal_px: float,
    yaw_rad: float | None = None,
    chest_half_width_m: float = 0.0,
) -> float:
    """Half the chest depth, read while the person stands side-on; NaN in any other pose.

    "Side-on" allows about 17 deg either way, where part of the chest width still shows. With the turn
    (yaw_rad, 0 = facing the camera) and the measured chest half width, that part is taken out: an
    elliptic chest seen at angle phi shows a half width sqrt(a^2 cos^2 phi + b^2 sin^2 phi)."""
    distance = torso_depth_m(depth_mm, image_px, visibility, frame_size[0])
    hips_seen = min(visibility[LEFT_HIP], visibility[RIGHT_HIP]) >= 0.5
    if distance is None or not hips_seen:
        return math.nan
    h, w = depth_mm.shape
    px = image_px * (w / frame_size[0])
    shoulders = (px[LEFT_SHOULDER] + px[RIGHT_SHOULDER]) / 2
    hips = (px[LEFT_HIP] + px[RIGHT_HIP]) / 2
    height = float(np.linalg.norm(hips - shoulders))
    if abs(px[LEFT_SHOULDER, 0] - px[RIGHT_SHOULDER, 0]) > _SIDE_ON * height:
        return math.nan
    body = (depth_mm > (distance - 0.35) * 1000) & (depth_mm < (distance + 0.35) * 1000)
    spans = []
    for fraction in (0.15, 0.2, 0.25, 0.3, 0.35):
        x, y = (shoulders + fraction * (hips - shoulders)).astype(int)
        if not (0 <= x < w and 0 <= y < h) or not body[y, x]:
            continue
        left = right = x
        while left > 0 and body[y, left - 1]:
            left -= 1
        while right < w - 1 and body[y, right + 1]:
            right += 1
        spans.append((right - left + 1) * distance / (focal_px * w / frame_size[0]))
    if len(spans) < 3:
        return math.nan
    half = float(np.median(spans)) / 2
    if yaw_rad is not None and chest_half_width_m > 0:
        phi = math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))
        sin_phi, cos_phi = abs(math.sin(phi)), math.cos(phi)
        if sin_phi < math.sin(math.radians(60)):  # the tracker's turn disagrees with a side view
            return math.nan
        half = math.sqrt(max(half**2 - (chest_half_width_m * cos_phi) ** 2, 0.0)) / sin_phi
    if 0 < chest_half_width_m < half:  # deeper than wide: an arm in front or behind is in the outline
        return math.nan
    low, high = LIMITS_M["chest_half_depth_m"]
    return half if low <= half <= high else math.nan


class SideDepth:
    """Collects side-view readings of one person and reports their chest half depth once."""

    def __init__(self, samples: int = 15) -> None:
        self.samples = samples
        self.reset()

    def reset(self) -> None:
        self._values: list[float] = []
        self.done = False

    def update(self, half_depth_m: float) -> float | None:
        if self.done or math.isnan(half_depth_m):
            return None
        self._values.append(half_depth_m)
        if len(self._values) < self.samples:
            return None
        self.done = True
        return float(np.median(self._values))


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

    def along_torso(fraction: float) -> list[float]:
        """Half widths from a few rows around that height."""
        widths = []
        for offset in (-4, -2, 0, 2, 4):
            centre = shoulders + fraction * (hips - shoulders)
            row = int(centre[1]) + offset
            found = run(row, int(centre[0]))
            if found is not None and found[2]:
                widths.append(width_m(row, found[0], found[1]) / 2)
        return widths

    def keep(name: str, values: list[float]) -> None:
        if values:
            value = float(np.median(values))
            if LIMITS_M[name][0] <= value <= LIMITS_M[name][1]:
                out[name] = value

    if hips_seen:
        keep("chest_half_width_m", along_torso(_CHEST_ROW))
        keep("chest_half_depth_m", [DEPTH_TO_WIDTH * out["chest_half_width_m"]])
        keep("waist_half_width_m", along_torso(WAIST_ROW))
        keep("hip_half_width_m", along_torso(1.0))

    # facing the camera: how far the body reaches above each shoulder joint (the head is not there)
    hips_px = (px[LEFT_HIP] + px[RIGHT_HIP]) / 2
    height = float(np.linalg.norm(hips_px - shoulders))
    if abs(px[LEFT_SHOULDER, 0] - px[RIGHT_SHOULDER, 0]) > 0.45 * height:
        rises = []
        for i in (LEFT_SHOULDER, RIGHT_SHOULDER):
            x, y = int(px[i, 0]), int(px[i, 1])
            if not (0 <= x < w and 0 < y < h) or not body[y, x]:
                continue
            top = y
            while top > 0 and body[top - 1, x]:
                top -= 1
            rises.append((y - top + 0.5) * float(depth_mm[y, x]) / 1000.0 / focal)
        if rises:
            keep("shoulder_rise_m", rises)

    radii = [
        r
        for a, b in ((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW))
        if min(visibility[a], visibility[b]) >= 0.6
        for r in _limb_radii(depth_mm, px[a], px[b], focal)
    ]
    if len(radii) >= 4:
        keep("upper_arm_radius_m", radii)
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
