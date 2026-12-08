"""Synthetic flat-lay jeans photo pair with known ground truth (reusable test fixture).

Not user data: drawn procedurally. Geometry in cm, image y down, (0, 0) = top centre of the
waistband. Front photo: face-up, wearer's left on the IMAGE RIGHT, red patch on the wearer's left
thigh. Back photo: face-down, wearer's left on the IMAGE LEFT, yellow patch on the wearer's left
back thigh. After the pipeline mirrors the back photo both patches are on the same leg.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class JeansTruth:
    waist_flat_cm: float = 38.0
    seat_flat_cm: float = 50.0
    rise_cm: float = 28.0  # waistband top -> crotch
    outseam_cm: float = 100.0  # waistband top -> hem
    hem_flat_cm: float = 19.5  # one leg opening, flat


PX_PER_CM = 10.0
MARGIN_CM = 8.0
PATCH_FRONT = ((6.0, 45.0), (14.0, 55.0))  # (x0, y0), (x1, y1) in cm, wearer's left = +x
PATCH_BACK = ((6.0, 60.0), (14.0, 70.0))


def jeans_outline_cm(t: JeansTruth) -> np.ndarray:
    """Closed outline (N, 2) in cm; wearer's left on +x (image right of the front photo)."""
    w, s = t.waist_flat_cm / 2.0, t.seat_flat_cm / 2.0
    r, h = t.rise_cm, t.outseam_cm
    inner_hem = s - 3.0 - t.hem_flat_cm
    return np.array(
        [
            (-w, 0.0),
            (w, 0.0),
            (s, 0.6 * r),
            (s - 3.0, h),
            (inner_hem, h),
            (0.7, r + 2.0),
            (0.0, r),
            (-0.7, r + 2.0),
            (-inner_hem, h),
            (-(s - 3.0), h),
            (-s, 0.6 * r),
        ]
    )


def _to_px(pts_cm: np.ndarray, width_px: int) -> np.ndarray:
    return np.stack(
        [width_px / 2.0 + pts_cm[:, 0] * PX_PER_CM, (pts_cm[:, 1] + MARGIN_CM) * PX_PER_CM], axis=1
    )


def render_pair(t: JeansTruth | None = None, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(front_rgb, back_rgb) uint8 photos of the same jeans on a plain light background."""
    t = t or JeansTruth()
    rng = np.random.default_rng(seed)
    w_px = int((t.seat_flat_cm + 2 * MARGIN_CM) * PX_PER_CM)
    h_px = int((t.outseam_cm + 2 * MARGIN_CM) * PX_PER_CM)
    out = []
    for face in ("front", "back"):
        img = np.full((h_px, w_px, 3), (214, 210, 202), np.uint8)
        poly = jeans_outline_cm(t)
        (px0, py0), (px1, py1) = PATCH_FRONT if face == "front" else PATCH_BACK
        color = (200, 30, 30) if face == "front" else (235, 205, 40)
        if face == "back":  # seen from behind: wearer's left is on the image left
            poly = poly * np.array([-1.0, 1.0])
            px0, px1 = -px1, -px0
        cv2.fillPoly(img, [np.round(_to_px(poly, w_px)).astype(np.int32)], (52, 78, 128))
        rect = _to_px(np.array([(px0, py0), (px1, py1)]), w_px).round().astype(int)
        cv2.rectangle(img, tuple(rect[0]), tuple(rect[1]), color, -1)
        noise = rng.normal(0.0, 2.0, img.shape)
        out.append(np.clip(img + noise, 0, 255).astype(np.uint8))
    return out[0], out[1]
