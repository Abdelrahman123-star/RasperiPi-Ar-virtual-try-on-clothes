"""Synthetic flat-lay T-shirt photo pair with known ground truth (reusable test fixture).

Not user data: drawn procedurally, so it can live in the repo/tests. Geometry is in cm with
image y pointing down; (0, 0) is the garment's top centre between the two neck points (HPS).

Front photo: garment face-up, wearer's left on the IMAGE RIGHT. A red logo sits on the
wearer's left chest. Back photo: garment face-down, seen from behind, so the wearer's left
is on the IMAGE LEFT; a yellow marker sits on the wearer's left shoulder blade. These
asymmetric marks let tests verify that front/back mirroring is handled correctly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TeeTruth:
    chest_flat_cm: float = 52.0  # armpit to armpit, flat
    length_cm: float = 72.0  # HPS to hem
    neck_width_cm: float = 18.0  # HPS to HPS
    shoulder_width_cm: float = 46.0  # shoulder point to shoulder point
    sleeve_top_cm: float = 20.0  # shoulder point to sleeve hem along the top edge
    sleeve_opening_cm: float = 17.0  # flat sleeve hem width
    sleeve_angle_deg: float = 35.0  # below horizontal
    front_neck_drop_cm: float = 9.0
    back_neck_drop_cm: float = 2.0


def tee_outline_cm(t: TeeTruth) -> np.ndarray:
    """Closed outline polygon (N, 2) in cm, clockwise in image coords, starting at the left HPS."""
    hw = t.chest_flat_cm / 2.0
    nx = t.neck_width_cm / 2.0
    sx = t.shoulder_width_cm / 2.0
    a = math.radians(t.sleeve_angle_deg)
    sp = np.array([sx, 4.0])
    top_c = sp + t.sleeve_top_cm * np.array([math.cos(a), math.sin(a)])
    bot_c = top_c + t.sleeve_opening_cm * np.array([-math.sin(a), math.cos(a)])
    armpit = np.array([hw, 24.0])
    hem = np.array([hw + 1.0, t.length_cm])
    right = [np.array([nx, 0.0]), sp, top_c, bot_c, armpit, hem]  # HPS -> hem
    left_up = [p * np.array([-1.0, 1.0]) for p in reversed(right)]  # left hem -> left HPS
    neck = [
        np.array([x, t.back_neck_drop_cm * (1.0 - (x / nx) ** 2)]) for x in np.linspace(-nx, nx, 15)[1:-1]
    ]
    poly = [*left_up, *neck, *right, np.array([0.0, t.length_cm + 0.5])]
    return np.asarray(poly, dtype=np.float64)


def _to_px(pts_cm: np.ndarray, px_per_cm: float, origin: tuple[float, float], angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (pts_cm @ rot.T) * px_per_cm + np.asarray(origin)


def render_tee_photo(
    side: str,
    t: TeeTruth | None = None,
    px_per_cm: float = 12.0,
    size: tuple[int, int] = (1200, 1150),
    angle_deg: float = 0.0,
    offset_px: tuple[float, float] = (0.0, 0.0),
    seed: int = 0,
) -> np.ndarray:
    """Render a front or back flat-lay photo (RGB uint8)."""
    t = t or TeeTruth()
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.empty((h, w, 3), np.float32)
    img[:] = (172.0, 168.0, 160.0)  # plain grey background with clear contrast to the white stripes
    img += rng.normal(0.0, 2.0, img.shape).astype(np.float32)
    origin = (w / 2.0 + offset_px[0], 0.12 * h + offset_px[1])

    def P(pts: np.ndarray) -> np.ndarray:  # noqa: N802
        return np.round(_to_px(np.asarray(pts, np.float64), px_per_cm, origin, angle_deg)).astype(np.int32)

    outline = tee_outline_cm(t)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [P(outline)], 255)
    base = np.array((38.0, 62.0, 128.0), np.float32)
    garment = np.empty((h, w, 3), np.uint8)
    garment[:] = base.astype(np.uint8)
    # horizontal stripes on the body (continue around front and back)
    for y_cm in np.arange(36.0, t.length_cm, 8.0):
        band = np.array([[-40, y_cm], [40, y_cm], [40, y_cm + 2.5], [-40, y_cm + 2.5]], np.float64)
        sm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sm, [P(band)], 255)
        garment[sm > 0] = (232.0, 232.0, 228.0)
    nx = t.neck_width_cm / 2.0
    xs = np.linspace(-nx, nx, 31)
    if side == "front":
        # inner back fabric visible through the neck opening + front rib collar
        front_neck = np.stack([xs, t.front_neck_drop_cm * (1.0 - (xs / nx) ** 2)], axis=1)
        hole = np.concatenate([front_neck, [[nx, 0.0], [-nx, 0.0]]])
        hm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(hm, [P(hole)], 255)
        garment[hm > 0] = (base * 0.55).astype(np.uint8)
        cv2.polylines(garment, [P(front_neck)], False, (20.0, 34.0, 80.0), max(2, round(1.2 * px_per_cm)))
        # logo on the wearer's LEFT chest = image RIGHT on the front photo
        cv2.circle(garment, tuple(P([[11.0, 22.0]])[0]), round(4.0 * px_per_cm), (210.0, 40.0, 40.0), -1)
        org = tuple(P([[-12.0, 33.0]])[0])
        cv2.putText(garment, "HALO", org, cv2.FONT_HERSHEY_DUPLEX, 0.11 * px_per_cm, (250.0, 200.0, 40.0), 3)
    else:
        back_neck = np.stack([xs, t.back_neck_drop_cm * (1.0 - (xs / nx) ** 2) + 1.0], axis=1)
        cv2.polylines(garment, [P(back_neck)], False, (20.0, 34.0, 80.0), max(2, round(1.0 * px_per_cm)))
        # seen from behind the wearer's LEFT is on the IMAGE LEFT
        sq = np.array([[-16.0, 14.0], [-9.0, 14.0], [-9.0, 21.0], [-16.0, 21.0]])
        cv2.fillPoly(garment, [P(sq)], (245.0, 220.0, 30.0))
        org = tuple(P([[-11.0, 34.0]])[0])
        cv2.putText(garment, "07", org, cv2.FONT_HERSHEY_DUPLEX, 0.2 * px_per_cm, (240.0, 240.0, 240.0), 4)
    # soft fabric shading
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.9 + 0.1 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
    garment_f = garment.astype(np.float32) * shade[..., None]
    soft = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    out = img * (1.0 - soft) + garment_f * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def render_pair(t: TeeTruth | None = None, px_per_cm: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Front + back photos; the back is shot slightly rotated/shifted like a real second photo."""
    t = t or TeeTruth()
    front = render_tee_photo("front", t, px_per_cm, seed=1)
    back = render_tee_photo("back", t, px_per_cm, angle_deg=2.0, offset_px=(25.0, -18.0), seed=2)
    return front, back
