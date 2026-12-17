"""T-shirt landmarks from a flat-lay silhouette (deterministic contour geometry, no ML).

All coordinates are pixels in the FRONT photo frame (x right, y down). "img_left" / "img_right"
are image sides; on the front photo the wearer's LEFT is the IMAGE RIGHT.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np


@dataclass
class SleeveLandmarks:
    shoulder: tuple[float, float]  # top end of the armhole seam
    armpit: tuple[float, float]  # bottom end of the armhole seam
    hem_top: tuple[float, float]  # sleeve hem corner on the top edge
    hem_bottom: tuple[float, float]  # sleeve hem corner on the underarm edge
    axis: tuple[float, float]  # unit vector, armhole -> sleeve hem
    confidence: float


@dataclass
class TeeLandmarks:
    center_x: float
    hps_left: tuple[float, float]  # high point shoulder (neck side), image left
    hps_right: tuple[float, float]
    back_neck_y: float  # silhouette top at the centre (back neckline)
    front_neck_y: float  # front neckline centre (from the front photo's collar edge)
    hem_left: tuple[float, float]
    hem_right: tuple[float, float]
    sleeve_left: SleeveLandmarks  # image-left sleeve
    sleeve_right: SleeveLandmarks
    torso_half_width_px: float  # median flat half width below the armpits
    confidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _row_run(mask_row: np.ndarray, cx: int) -> tuple[int, int] | None:
    """Contiguous foreground run containing column cx (inclusive bounds) or None."""
    if cx < 0 or cx >= len(mask_row) or not mask_row[cx]:
        return None
    left = cx
    while left > 0 and mask_row[left - 1]:
        left -= 1
    right = cx
    n = len(mask_row)
    while right < n - 1 and mask_row[right + 1]:
        right += 1
    return left, right


def _top_profile(mask: np.ndarray) -> np.ndarray:
    has = mask.any(axis=0)
    top = np.full(mask.shape[1], np.nan)
    top[has] = np.argmax(mask[:, has], axis=0)
    return top


def _cuff_is_top_edge(s: SleeveLandmarks, half_w: float) -> bool:
    """A cuff corner sitting on the shoulder means the sleeve's top edge was taken for the cuff."""
    return float(np.hypot(s.hem_top[0] - s.shoulder[0], s.hem_top[1] - s.shoulder[1])) < 0.2 * half_w


def _repair_cuff(s: SleeveLandmarks, other: SleeveLandmarks, cx: float, half_w: float) -> SleeveLandmarks:
    """Take the cuff from the other sleeve, mirrored, when this one's detection clearly failed."""
    if not _cuff_is_top_edge(s, half_w) or _cuff_is_top_edge(other, half_w):
        return s

    def mirrored(
        p: tuple[float, float], of: tuple[float, float], to: tuple[float, float]
    ) -> tuple[float, float]:
        return (to[0] - (p[0] - of[0]), to[1] + (p[1] - of[1]))

    top = mirrored(other.hem_top, other.shoulder, s.shoulder)
    bottom = mirrored(other.hem_bottom, other.shoulder, s.shoulder)
    mid = 0.5 * (np.array(s.shoulder) + np.array(s.armpit))
    axis = 0.5 * (np.array(top) + np.array(bottom)) - mid
    axis /= max(float(np.linalg.norm(axis)), 1e-6)
    return SleeveLandmarks(s.shoulder, s.armpit, top, bottom, (float(axis[0]), float(axis[1])), s.confidence)


def detect_tee_landmarks(mask: np.ndarray, front_gray: np.ndarray) -> TeeLandmarks:
    """Find T-shirt landmarks on an upright flat-lay mask. Raises ValueError if it is not tee-like."""
    m = mask > 0
    ys, xs = np.nonzero(m)
    if len(ys) < 1000:
        raise ValueError("silhouette too small")
    y0, y1 = int(ys.min()), int(ys.max())
    height = y1 - y0
    conf: dict[str, float] = {}

    # Centre column from the lower torso (sleeves do not reach there).
    band = range(y0 + int(0.70 * height), y0 + int(0.95 * height))
    mids = []
    for y in band:
        cols = np.flatnonzero(m[y])
        if len(cols):
            mids.append(0.5 * (cols.min() + cols.max()))
    cx = float(np.median(mids))
    icx = round(cx)

    runs: dict[int, tuple[int, int]] = {}
    for y in range(y0, y1 + 1):
        r = _row_run(m[y], icx)
        if r is not None:
            runs[y] = r
    if not runs:
        raise ValueError("no garment at the centre column")
    # Garment height is measured down the centre column: long sleeves (jackets) can hang below the
    # hem. For T-shirts the hem is the lowest row anyway, so nothing changes for them.
    y1 = max(runs)
    height = y1 - y0
    lower = [runs[y] for y in range(y0 + int(0.55 * height), y0 + int(0.92 * height)) if y in runs]
    if len(lower) < 10:
        raise ValueError("no torso found below the sleeves")
    half_w = float(np.median([0.5 * (r[1] - r[0]) for r in lower]))

    # Armpits: walking up from the hem, the first row where the run jumps past the torso edge trend.
    def _armpit(side: int) -> tuple[tuple[float, float], float]:
        rows = np.array([y for y in range(y0 + int(0.45 * height), y0 + int(0.9 * height)) if y in runs])
        edge = np.array([runs[y][1] if side > 0 else runs[y][0] for y in rows], dtype=np.float64)
        coef = np.polyfit(rows, edge, 1)
        thr = max(0.08 * half_w, 4.0)
        found = None
        for y in range(y0 + int(0.85 * height), y0, -1):
            if y not in runs:
                break
            e = runs[y][1] if side > 0 else runs[y][0]
            pred = np.polyval(coef, y)
            if (e - pred) * side > thr:
                found = (float(np.polyval(coef, y + 1)), float(y + 1))
                jump = abs(e - pred)
                break
        if found is None:
            raise ValueError("armpit not found (sleeves not separated from the body?)")
        return found, float(np.clip(jump / (0.25 * half_w), 0.3, 1.0))

    ap_r, c_apr = _armpit(+1)
    ap_l, c_apl = _armpit(-1)
    conf["armpits"] = min(c_apl, c_apr)

    top = _top_profile(m)

    # HPS: highest silhouette points near the neck on each side of the centre.
    def _hps(side: int) -> tuple[float, float]:
        lo, hi = (icx, icx + int(0.55 * half_w)) if side > 0 else (icx - int(0.55 * half_w), icx)
        seg = top[lo:hi]
        k = int(np.nanargmin(seg))
        # several columns may tie: take the one closest to the neck centre
        ties = np.flatnonzero(seg <= seg[k] + 1.0)
        k = int(ties[0] if side > 0 else ties[-1])
        return float(lo + k), float(seg[k])

    hps_l, hps_r = _hps(-1), _hps(+1)
    back_neck_y = float(np.nanmax(top[round(hps_l[0]) : round(hps_r[0]) + 1]))

    # Front neckline: strongest horizontal edge below the back neckline near the centre column.
    neck_w = hps_r[0] - hps_l[0]
    c0, c1 = round(cx - 0.12 * neck_w), round(cx + 0.12 * neck_w) + 1
    ya = round(back_neck_y + 0.02 * height)
    yb = round(min(hps_l[1], hps_r[1]) + 0.22 * height)
    gy = cv2.Sobel(cv2.GaussianBlur(front_gray, (5, 5), 0).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    prof = np.abs(gy[ya:yb, c0:c1]).mean(axis=1) if yb > ya + 3 else np.zeros(1)
    fallback = min(hps_l[1], hps_r[1]) + 0.11 * height
    if prof.size > 3 and float(prof.max()) > 3.0 * float(np.median(prof) + 1e-3):
        front_neck_y = float(ya + int(np.argmax(prof)))
        conf["front_neckline"] = float(np.clip(prof.max() / (6.0 * (np.median(prof) + 1e-3)), 0.4, 0.95))
    else:
        front_neck_y = float(fallback)
        conf["front_neckline"] = 0.2

    # Hem corners: the lowest torso row that still has (nearly) full torso width.
    hem_y = y1
    for y in range(y1, y0 + int(0.6 * height), -1):
        if y in runs and (runs[y][1] - runs[y][0]) >= 1.8 * half_w:
            hem_y = y
            break
    hem_l = (float(runs[hem_y][0]), float(hem_y))
    hem_r = (float(runs[hem_y][1]), float(hem_y))

    def _armhole_normal(p0: np.ndarray, p1: np.ndarray, side: int) -> np.ndarray:
        d = p1 - p0
        n = np.array([d[1], -d[0]]) / max(float(np.linalg.norm(d)), 1e-6)
        return n if n[0] * side > 0 else -n

    def _sleeve_hem(p0: np.ndarray, p1: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
        """Hem corners = endpoints of the sleeve-outline edge farthest from the armhole line."""
        n = _armhole_normal(p0, p1, side)
        yy, xx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
        region = m & (((xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]) > 1.0) & ((xx - cx) * side > 0)
        cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            raise ValueError("sleeve region not found")
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 200:
            raise ValueError("sleeve region too small")
        poly = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True).reshape(-1, 2).astype(np.float64)
        best, best_d = None, -1.0
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            da, db = float((a - p0) @ n), float((b - p0) @ n)
            if da < 4.0 and db < 4.0:  # the cut along the armhole line
                continue
            dm = 0.5 * (da + db) * min(1.0, float(np.linalg.norm(b - a)) / max(0.15 * half_w, 1.0))
            if dm > best_d:
                best, best_d = (a, b), dm
        if best is None:
            raise ValueError("sleeve hem not found")
        a, b = best
        return (a, b) if a[1] < b[1] else (b, a)

    def _shoulder_point(hps: tuple[float, float], hem_top: np.ndarray, side: int) -> float:
        """Break between the shoulder slope and the sleeve top edge (two-line fit on the top profile)."""
        xa, xb = sorted((round(hps[0]), round(hem_top[0])))
        xs_ = np.arange(xa, xb + 1)
        ys_ = top[xa : xb + 1]
        ok = np.isfinite(ys_)
        xs_, ys_ = xs_[ok].astype(np.float64), ys_[ok]
        if len(xs_) < 12:
            return float(hps[0] + side * 0.6 * half_w)
        best_k, best_e = len(xs_) // 2, np.inf
        for k in range(4, len(xs_) - 4):
            e = 0.0
            for seg_x, seg_y in ((xs_[: k + 1], ys_[: k + 1]), (xs_[k:], ys_[k:])):
                c = np.polyfit(seg_x, seg_y, 1)
                e += float(np.sum((np.polyval(c, seg_x) - seg_y) ** 2))
            if e < best_e:
                best_k, best_e = k, e
        return float(xs_[best_k])

    def _sleeve(
        side: int, armpit: tuple[float, float], hps: tuple[float, float], c_arm: float
    ) -> SleeveLandmarks:
        p1 = np.array(armpit, dtype=np.float64)
        sx0 = armpit[0] - side * 0.02 * half_w
        p0 = np.array([sx0, top[round(sx0)]], dtype=np.float64)
        hem_top, hem_bot = _sleeve_hem(p0, p1, side)
        sx = _shoulder_point(hps, hem_top, side)
        p0 = np.array([sx, top[round(sx)]], dtype=np.float64)
        hem_top, hem_bot = _sleeve_hem(p0, p1, side)
        mid = 0.5 * (p0 + p1)
        axis = 0.5 * (hem_top + hem_bot) - mid
        axis /= max(float(np.linalg.norm(axis)), 1e-6)
        return SleeveLandmarks(
            shoulder=(float(p0[0]), float(p0[1])),
            armpit=(float(armpit[0]), float(armpit[1])),
            hem_top=(float(hem_top[0]), float(hem_top[1])),
            hem_bottom=(float(hem_bot[0]), float(hem_bot[1])),
            axis=(float(axis[0]), float(axis[1])),
            confidence=float(c_arm),
        )

    sl = _sleeve(-1, ap_l, hps_l, c_apl)
    sr = _sleeve(+1, ap_r, hps_r, c_apr)
    sl, sr = _repair_cuff(sl, sr, cx, half_w), _repair_cuff(sr, sl, cx, half_w)
    sym = 1.0 - min(1.0, abs((cx - sl.armpit[0]) - (sr.armpit[0] - cx)) / max(half_w, 1.0))
    conf["symmetry"] = float(sym)
    conf["hps"] = float(np.clip(1.0 - abs(hps_l[1] - hps_r[1]) / (0.05 * height + 1e-6), 0.3, 1.0))
    return TeeLandmarks(
        center_x=cx,
        hps_left=hps_l,
        hps_right=hps_r,
        back_neck_y=back_neck_y,
        front_neck_y=front_neck_y,
        hem_left=hem_l,
        hem_right=hem_r,
        sleeve_left=sl,
        sleeve_right=sr,
        torso_half_width_px=half_w,
        confidence=conf,
    )
