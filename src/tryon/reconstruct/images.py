"""Photo loading, validation, garment segmentation and front/back alignment (flat-lay photos).

Assumes the garment lies flat on a plain background and is fully inside the frame
(the documented capture rule). Classical OpenCV only: border colour model + GrabCut.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WORK_MAX_SIDE = 1600  # working resolution: enough detail for a 1024 px texture atlas
_SEG_MAX_SIDE = 640  # GrabCut resolution (speed); the mask is upsampled and refined after
_MIN_PLAUSIBLE_AREA = 0.20  # a flat-lay garment fills at least this much; less = first method failed
_RECT_MARGIN_FRAC = 0.012  # frame treated as sure background by the fallbacks
_SHEET_RING_FRAC = 0.12  # width of the outer band the sheet colour is sampled from
_SWALLOWED_RATIO = 1.08  # rectangle result this much bigger = it took background with it


@dataclass
class PhotoCheck:
    """Validation outcome for one photo. `errors` block reconstruction, `warnings` lower confidence."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_photo_rgb(path: Path) -> np.ndarray:
    """Load a photo as RGB uint8, applying EXIF orientation (phone photos). Never modifies the file."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def to_working_size(rgb: np.ndarray, max_side: int = WORK_MAX_SIDE) -> tuple[np.ndarray, float]:
    """Downscale so the long side <= max_side. Returns (image, factor working/original)."""
    h, w = rgb.shape[:2]
    f = min(1.0, max_side / float(max(h, w)))
    if f >= 1.0:
        return rgb, 1.0
    out = cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    return out, f


def validate_photo(rgb: np.ndarray) -> PhotoCheck:
    """Basic capture checks: resolution, blur, exposure."""
    chk = PhotoCheck()
    h, w = rgb.shape[:2]
    chk.metrics["width_px"] = float(w)
    chk.metrics["height_px"] = float(h)
    if min(h, w) < 400:
        chk.errors.append(f"photo too small ({w}x{h}); need at least 400 px on the short side")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (640, round(640 * h / w))) if w > 640 else gray
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    chk.metrics["sharpness"] = sharp
    if sharp < 15.0:
        chk.warnings.append(f"photo looks blurry (Laplacian variance {sharp:.1f})")
    mean = float(gray.mean())
    chk.metrics["mean_brightness"] = mean
    if mean < 35.0 or mean > 235.0:
        chk.warnings.append(f"photo exposure is extreme (mean brightness {mean:.0f})")
    return chk


@dataclass
class Segmentation:
    mask: np.ndarray  # (H, W) uint8 {0, 255}, holes filled, largest component
    check: PhotoCheck
    background_rgb: tuple[float, float, float]


def _border_pixels(img: np.ndarray, frac: float = 0.04) -> np.ndarray:
    h, w = img.shape[:2]
    b = max(2, round(frac * min(h, w)))
    return np.concatenate(
        [
            img[:b].reshape(-1, img.shape[2]),
            img[-b:].reshape(-1, img.shape[2]),
            img[:, :b].reshape(-1, img.shape[2]),
            img[:, -b:].reshape(-1, img.shape[2]),
        ]
    )


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    flood = mask.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    return mask | cv2.bitwise_not(flood)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _clean_mask(mask: np.ndarray, textured: bool) -> np.ndarray:
    """Remove specks, keep the largest blob and fill its holes."""
    k = max(3, round(0.006 * max(mask.shape)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if textured:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    return _fill_holes(_largest_component(out))


def _rect_margin(shape: tuple[int, ...]) -> int:
    return max(2, round(_RECT_MARGIN_FRAC * min(shape[:2])))


def _grabcut_from_rect(rgb: np.ndarray) -> np.ndarray:
    """GrabCut started from "the garment is inside this frame" instead of a border colour."""
    h, w = rgb.shape[:2]
    m = _rect_margin(rgb.shape)
    mask = np.zeros((h, w), np.uint8)
    cv2.setRNGSeed(0)  # same photo, same result
    cv2.grabCut(
        rgb,
        mask,
        (m, m, w - 2 * m, h - 2 * m),
        np.zeros((1, 65), np.float64),
        np.zeros((1, 65), np.float64),
        8,
        cv2.GC_INIT_WITH_RECT,
    )
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255


def _reaches_rect_edge(mask: np.ndarray) -> bool:
    m = _rect_margin(mask.shape) + 1
    inner = mask[m:-m, m:-m]
    edge = np.concatenate([inner[0], inner[-1], inner[:, 0], inner[:, -1]])
    return float(np.count_nonzero(edge)) / float(edge.size) > 0.01


def _colour_clusters(pixels: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """k-means centres and the share of pixels in each."""
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(pixels, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    return centres, np.bincount(labels.ravel(), minlength=k) / len(pixels)


def _grabcut_from_colours(rgb: np.ndarray) -> np.ndarray:
    """GrabCut seeded with two colour models: the sheet (outer band) and the garment (middle).

    Works when floor or furniture shows around the sheet, where a rectangle start takes the whole
    sheet as part of the garment. Lightness is down-weighted so shading on the sheet matters less.
    """
    cv2.setRNGSeed(0)
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([0.5, 1.0, 1.0], np.float32)
    m = _rect_margin(rgb.shape)
    r = _SHEET_RING_FRAC
    ring = np.zeros((h, w), bool)
    ring[int(0.03 * h) : int(0.97 * h), int(0.03 * w) : int(0.97 * w)] = True  # skip the very edge
    ring[int(r * h) : int((1 - r) * h), int(r * w) : int((1 - r) * w)] = False
    centres, share = _colour_clusters(lab[ring][::7])
    main = centres[int(np.argmax(share))]
    sheet = [c for c in centres if np.linalg.norm(c - main) < 9.0]
    middle = lab[int(0.3 * h) : int(0.65 * h), int(0.32 * w) : int(0.68 * w)].reshape(-1, 3)[::5]
    centres, share = _colour_clusters(middle)
    apart = [min(float(np.linalg.norm(c - s)) for s in sheet) for c in centres]
    garment = [c for c, d, n in zip(centres, apart, share, strict=True) if d > 6.0 and n > 0.08]
    if not garment:
        garment = [centres[int(np.argmax(apart))]]
    d_sheet = np.min([np.linalg.norm(lab - c, axis=2) for c in sheet], axis=0)
    d_garment = np.min([np.linalg.norm(lab - c, axis=2) for c in garment], axis=0)
    mask = np.where(d_garment < d_sheet, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[:m], mask[-m:], mask[:, :m], mask[:, -m:] = (cv2.GC_BGD,) * 4
    if not np.any(mask == cv2.GC_PR_FGD) or not np.any(mask == cv2.GC_PR_BGD):
        return np.zeros((h, w), np.uint8)
    models = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(rgb, mask, None, *models, 5, cv2.GC_INIT_WITH_MASK)
    found = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    return found


def _segment_cluttered(rgb: np.ndarray) -> np.ndarray | None:
    """Cut-out for photos whose edges show other things; None when neither method finds a garment.

    The rectangle start is the more accurate one, except when floor or furniture surrounds the sheet:
    then it takes sheet and garment together, which shows as a much bigger outline than the
    colour-seeded start finds.
    """
    rect, colour = (_clean_mask(f(rgb), textured=True) for f in (_grabcut_from_rect, _grabcut_from_colours))
    area_rect, area_colour = np.count_nonzero(rect), np.count_nonzero(colour)
    smallest = _MIN_PLAUSIBLE_AREA * rect.size
    if area_colour >= smallest and (area_rect < smallest or area_rect > _SWALLOWED_RATIO * area_colour):
        return colour
    return rect if area_rect >= smallest else None


def segment_garment(rgb: np.ndarray) -> Segmentation:
    """Segment a flat-lay garment from a plain background (border colour model + GrabCut)."""
    chk = PhotoCheck()
    h, w = rgb.shape[:2]
    f = min(1.0, _SEG_MAX_SIDE / float(max(h, w)))
    small = cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else rgb
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = _border_pixels(lab)
    bg = np.median(border, axis=0)
    bg_spread = float(np.median(np.linalg.norm(border - bg, axis=1)))
    chk.metrics["background_spread"] = bg_spread
    if bg_spread > 12.0:
        chk.warnings.append(f"patterned background (spread {bg_spread:.1f}); textured mode used")

    textured = bg_spread > 12.0
    if textured:
        # Patterned surface (carpet, wood, fabric): a single background colour is not enough and a
        # distance rule would mark shaded garment as background. Smooth the texture, seed the garment
        # with pixels farther from the background than 98 % of the border pixels, and let GrabCut
        # learn a multi-colour background model from the photo border only.
        small = cv2.bilateralFilter(small, 9, 40, 7)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = _border_pixels(lab)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(lab - bg, axis=2)
        bd = np.sort(np.linalg.norm(border - bg, axis=1))
        fg = _largest_component((dist > bd[int(0.98 * (len(bd) - 1))]).astype(np.uint8) * 255) > 0
        gc_mask = np.full(fg.shape, cv2.GC_PR_BGD, np.uint8)
        gc_mask[fg] = cv2.GC_PR_FGD
        core = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3) > 0
        gc_mask[core] = cv2.GC_FGD
    else:
        dist = np.linalg.norm(lab - bg, axis=2)
        dist_u8 = np.clip(dist * (255.0 / max(float(dist.max()), 1e-3)), 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Otsu alone can split the garment's own colours (e.g. navy vs white stripes); anything
        # clearly farther from the background than its own noise is garment, so cap the threshold.
        noise_floor = 3.0 * bg_spread + 6.0
        thr = float(
            np.clip(float(otsu) * float(dist.max()) / 255.0, noise_floor, max(15.0, 4.0 * bg_spread + 8.0))
        )
        fg = dist > thr
        gc_mask = np.full(fg.shape, cv2.GC_PR_BGD, np.uint8)
        gc_mask[fg] = cv2.GC_PR_FGD
        core = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2) > 0
        gc_mask[core] = cv2.GC_FGD
        gc_mask[dist < max(2.5 * bg_spread + 3.0, 0.4 * thr)] = cv2.GC_BGD
    b = max(2, round(0.02 * min(gc_mask.shape)))
    gc_mask[:b] = gc_mask[-b:] = cv2.GC_BGD
    gc_mask[:, :b] = gc_mask[:, -b:] = cv2.GC_BGD
    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc_mask, None, bgd, fgd, 6 if textured else 4, cv2.GC_INIT_WITH_MASK)
        seg_small = np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    else:
        seg_small = fg.astype(np.uint8) * 255

    seg_small = _clean_mask(seg_small, textured)
    if np.count_nonzero(seg_small) < _MIN_PLAUSIBLE_AREA * seg_small.size:
        # Other things lie along the photo edges, so the border colour is not the background.
        retry = _segment_cluttered(small)
        if retry is not None:
            seg_small = retry
            chk.warnings.append("cluttered photo edges; garment taken from the middle of the photo")
            if _reaches_rect_edge(retry):
                chk.warnings.append("garment reaches the photo edge and may be cut off")
    mask = seg_small
    if f < 1:
        up = cv2.resize(seg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.where(up >= 128, 255, 0).astype(np.uint8)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = np.where(mask >= 128, 255, 0).astype(np.uint8)

    area = float(np.count_nonzero(mask)) / float(mask.size)
    chk.metrics["garment_area_fraction"] = area
    if area < 0.05:
        chk.errors.append(f"garment not found (only {area:.1%} of the photo)")
    elif area > 0.92:
        chk.errors.append("garment fills the whole photo; background must be visible around it")
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    touch = float(np.count_nonzero(edge)) / float(edge.size)
    chk.metrics["border_touch_fraction"] = touch
    if touch > 0.01:
        chk.errors.append(f"garment touches the photo border ({touch:.1%}); the whole item must be visible")
    rgb_bg = cv2.cvtColor(bg.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(3)
    return Segmentation(mask, chk, tuple(float(x) / 255.0 for x in rgb_bg))


def segment_by_garment_colour(rgb: np.ndarray) -> np.ndarray | None:
    """Mask of a mostly one-coloured garment lying over the middle of the photo, or None.

    For long sleeves on a bed or sheet: the general segmentation dropped a sleeve and took in bedding,
    while the fabric itself is one colour. Seeds come from the colour in the middle of the photo
    (lightness counts little, so folds and shadows stay in), GrabCut draws the edge."""
    h, w = rgb.shape[:2]
    s = min(1.0, 500.0 / max(h, w))
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 1), cv2.COLOR_RGB2LAB).astype(np.float32)
    sh, sw = small.shape[:2]
    middle = (slice(int(0.45 * sh), int(0.70 * sh)), slice(int(0.38 * sw), int(0.58 * sw)))
    ref = np.median(lab[middle].reshape(-1, 3), axis=0)
    dist = np.sqrt((((lab - ref) * (0.35, 1.6, 1.6)) ** 2).sum(axis=-1))
    labels = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    labels[dist < 14] = cv2.GC_PR_FGD
    labels[dist > 30] = cv2.GC_BGD
    labels[middle] = cv2.GC_FGD
    if not np.any(labels == cv2.GC_BGD):
        return None
    cv2.setRNGSeed(0)  # the same photo must always give the same garment
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    found = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    found = cv2.resize(found * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = _fill_holes(_largest_component((found > 127).astype(np.uint8) * 255))
    area = float((mask > 0).mean())
    return mask if 0.08 <= area <= 0.80 else None


def reattach_striped_parts(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Add back garment fabric that a stripe in the sheet's colour cut off from the garment.

    A white stripe around a sleeve on a white sheet reads as background, so the outline stops at the
    stripe and the rest of the sleeve is lost. Fabric of the garment's own colour that lies just
    beyond such a gap is joined back on, together with the stripe between the two."""
    h, w = mask.shape
    s = min(1.0, 500.0 / max(h, w))
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    m = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 1), cv2.COLOR_RGB2LAB).astype(np.float32)
    interior = cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if np.count_nonzero(interior) < 500:
        return mask
    weights = np.array([0.35, 1.6, 1.6], np.float32)
    ref = np.median(lab[interior], axis=0)
    dist = np.linalg.norm((lab - ref) * weights, axis=2)
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ~m
    if np.count_nonzero(ring) < 500:
        return mask
    sheet = np.median(lab[ring], axis=0)
    apart = float(np.linalg.norm((sheet - ref) * weights))
    if apart < 6.0:  # garment and sheet look alike: colour says nothing here
        return mask
    like = (dist < min(14.0, 0.6 * apart)) & (dist < np.linalg.norm((lab - sheet) * weights, axis=2))
    cand = cv2.morphologyEx((like & ~m).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    gap = round(0.075 * max(sh, sw))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap | 1, gap | 1))
    area = np.count_nonzero(m)
    out = m.copy()
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        if not 0.002 * area <= a <= 0.08 * area:
            continue
        if x <= 2 or y <= 2 or x + bw >= sw - 2 or y + bh >= sh - 2:
            continue  # runs off the photo: furniture or floor, not a sleeve
        part = labels == i
        near_part = cv2.dilate(part.astype(np.uint8), kernel) > 0
        touching = np.count_nonzero(near_part & m)
        if touching < 0.05 * a:
            continue
        pad = gap
        union = np.pad((m | part).astype(np.uint8), pad)
        closed = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel)[pad:-pad, pad:-pad] > 0
        out |= part | (closed & near_part)
    if np.array_equal(out, m):
        return mask
    up = cv2.resize(out.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    grown = np.where(up >= 128, 255, 0).astype(np.uint8)
    return _fill_holes(_largest_component(grown | mask))


def upright_rotation(mask: np.ndarray) -> int:
    """Number of 90-degree CCW rotations that makes a T-shirt mask upright (sleeve band on top)."""
    best_k, best_score = 0, -1e9
    for k in range(4):
        m = np.rot90(mask, k)
        rows = np.flatnonzero(m.any(axis=1))
        if len(rows) < 10:
            continue
        widths = np.array([np.ptp(np.flatnonzero(m[r])) if m[r].any() else 0 for r in rows], dtype=np.float32)
        top = widths[: len(widths) // 2].max()
        bottom = widths[len(widths) // 2 :].max()
        score = float(top - bottom) / max(float(widths.max()), 1.0)
        if score > best_score:
            best_k, best_score = k, score
    return best_k


@dataclass
class Alignment:
    back_rgb: np.ndarray  # back photo mirrored + warped into the front photo frame
    back_mask: np.ndarray
    matrix: np.ndarray  # (2, 3) affine applied to the mirrored back photo
    iou: float


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.count_nonzero((a > 0) & (b > 0))
    union = np.count_nonzero((a > 0) | (b > 0))
    return float(inter) / float(max(union, 1))


def align_back_to_front(front_mask: np.ndarray, back_rgb: np.ndarray, back_mask: np.ndarray) -> Alignment:
    """Mirror the back photo (garment was flipped over) and register its silhouette to the front's.

    Mirroring puts the wearer's left on the same image side in both photos, so pixel (x, y)
    refers to the same place on the garment outline in both.
    """
    h, w = front_mask.shape
    mb = np.ascontiguousarray(back_mask[:, ::-1])
    ib = np.ascontiguousarray(back_rgb[:, ::-1])

    def _moments(m: np.ndarray) -> tuple[float, float, float]:
        mom = cv2.moments(m, binaryImage=True)
        return mom["m10"] / mom["m00"], mom["m01"] / mom["m00"], mom["m00"]

    fx, fy, fa = _moments(front_mask)
    bx, by, ba = _moments(mb)
    s = float(np.sqrt(fa / max(ba, 1.0)))
    init = np.array([[s, 0.0, fx - s * bx], [0.0, s, fy - s * by]], dtype=np.float32)

    # Refine with ECC on blurred masks at reduced resolution.
    f = min(1.0, 400.0 / max(h, w))
    sz = (max(8, round(w * f)), max(8, round(h * f)))
    tpl = cv2.GaussianBlur(cv2.resize(front_mask, sz).astype(np.float32) / 255.0, (0, 0), 3)
    bh, bw = mb.shape
    src_small = cv2.resize(mb, (max(8, round(bw * f)), max(8, round(bh * f)))).astype(np.float32) / 255.0
    src_small = cv2.GaussianBlur(src_small, (0, 0), 3)
    # ECC estimates W with input(W(x)) ~= template(x), i.e. a template->input map: start from inv(init).
    warp_small = cv2.invertAffineTransform(init).astype(np.float32)
    warp_small[:, 2] *= f
    matrix = init
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        _, warp_small = cv2.findTransformECC(tpl, src_small, warp_small, cv2.MOTION_AFFINE, crit, None, 5)
        refined = warp_small.copy()
        refined[:, 2] /= f
        cand = cv2.invertAffineTransform(refined)  # back to input(back) -> template(front)
        cand_mask = cv2.warpAffine(mb, cand, (w, h), flags=cv2.INTER_NEAREST)
        init_mask = cv2.warpAffine(mb, init, (w, h), flags=cv2.INTER_NEAREST)
        if _mask_iou(cand_mask, front_mask) >= _mask_iou(init_mask, front_mask):
            matrix = cand
    except cv2.error:
        pass

    warped_mask = cv2.warpAffine(mb, matrix, (w, h), flags=cv2.INTER_NEAREST)
    warped_rgb = cv2.warpAffine(ib, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Alignment(warped_rgb, warped_mask, matrix, _mask_iou(warped_mask, front_mask))


def _row_runs(row: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True) if b - a >= min_run]


LegRows = tuple[float, float, float]  # (top of the leg gap, image-left leg hem, image-right leg hem)


def refine_back_rowwise(
    front_mask: np.ndarray,
    al: Alignment,
    legs_front: LegRows | None = None,
    legs_back: LegRows | None = None,
    min_run: int = 6,
) -> Alignment:
    """Second alignment step for garments whose parts move independently (trouser legs).

    After the affine step every front row is matched to a back row and, run by run (one run above
    the crotch, one per leg below it), the back photo is stretched horizontally so the runs coincide.
    With leg rows given, each leg is also stretched vertically (gap top -> hem) on its own, because
    the legs usually separate and end at different heights in the two photos. Result: the back
    texture lines up with the front outline.
    """
    h, w = front_mask.shape
    fm, bm = front_mask > 0, al.back_mask > 0
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    back_rows = [_row_runs(bm[y], min_run) for y in range(h)]
    valid = np.array([len(r) > 0 for r in back_rows])
    if not valid.any():
        return al
    valid_idx = np.flatnonzero(valid)

    def nearest_valid(y: float) -> int:
        yi = int(np.clip(round(y), 0, h - 1))
        return yi if valid[yi] else int(valid_idx[np.argmin(np.abs(valid_idx - yi))])

    def put(y: int, f: tuple[int, int], b: tuple[int, int], sy: int) -> None:
        f0, f1 = f
        b0, b1 = b
        xs = np.arange(f0, f1 + 1, dtype=np.float32)
        map_x[y, f0 : f1 + 1] = b0 + (xs - f0) * ((b1 - b0) / max(f1 - f0, 1))
        map_y[y, f0 : f1 + 1] = sy

    for y in range(h):
        fr = _row_runs(fm[y], min_run)
        if not fr:
            continue
        if legs_front is not None and legs_back is not None and y >= legs_front[0] and len(fr) >= 2:
            gf, gb = legs_front[0], legs_back[0]
            for i, f in ((0, fr[0]), (1, fr[-1])):
                hf, hb = legs_front[1 + i], legs_back[1 + i]
                sy = nearest_valid(gb + (y - gf) * (hb - gb) / max(hf - gf, 1.0))
                br = back_rows[sy]
                if len(br) >= 2:
                    b = br[0] if i == 0 else br[-1]
                else:  # back legs still touching at this row: split the run in the middle
                    mid = (br[0][0] + br[-1][1]) // 2
                    b = (br[0][0], mid) if i == 0 else (mid, br[-1][1])
                put(y, f, b, sy)
            continue
        sy = nearest_valid(y)
        br = back_rows[sy]
        if len(br) != len(fr):
            fr, br = [(fr[0][0], fr[-1][1])], [(br[0][0], br[-1][1])]
        for f, b in zip(fr, br, strict=True):
            put(y, f, b, sy)
    rgb = cv2.remap(al.back_rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.remap(al.back_mask, map_x, map_y, cv2.INTER_NEAREST)
    mask = np.where(fm, mask, 0).astype(np.uint8)
    return Alignment(rgb, mask, al.matrix, _mask_iou(mask, front_mask))


def _palette(lab: np.ndarray, k: int = 4) -> np.ndarray:
    """k dominant Lab colours (k-means) of an (N, 3) sample."""
    pts = lab.reshape(-1, 3).astype(np.float32)
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    k = max(1, min(k, len(pts)))
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(pts, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return centers


def _min_dist(lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    w = np.array([0.5, 1.0, 1.0], np.float32)  # lightness counts less (shading)
    d = [np.linalg.norm((lab - c) * w, axis=-1) for c in centers]
    return np.min(np.stack(d), axis=0)


EDGE_TRIM_PX = 2  # texture only; the geometry keeps the full outline


def _shallow_fringe(like_bg: np.ndarray, mask01: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Background-coloured patches that touch the outline and never reach the interior."""
    n, labels = cv2.connectedComponents(like_bg.astype(np.uint8), connectivity=8)
    if n <= 1:
        return like_bg
    edge = (mask01 > 0) & ~(cv2.erode(mask01, np.ones((3, 3), np.uint8), iterations=3) > 0)
    fringe = np.zeros(n, bool)
    fringe[np.unique(labels[edge])] = True
    fringe[np.unique(labels[interior])] = False
    fringe[0] = False
    return fringe[labels]


def clean_texture_mask(rgb: np.ndarray, mask: np.ndarray, band_frac: float = 0.03) -> np.ndarray:
    """Texture-only mask: drop pixels near the outline that look like the BACKGROUND.

    Long-pile backgrounds (carpet fringe) end up inside the segmented outline as a thin strip. The
    background colours are sampled in a ring just outside the outline and the garment colours in
    its interior (4 clusters each); an edge pixel is dropped only if it is clearly closer to the
    background, so real edge details (waistband, hems, stitching) are kept. Dropped pixels are
    filled with the garment's own colour by the atlas fill. The geometry keeps the full outline.
    A background-coloured patch counts as fringe only if it touches the outline and stays shallow: a
    white side stripe with fabric outside it, or a sleeve band running inwards, is design.
    """
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return mask
    size = max(np.ptp(xs), np.ptp(ys))
    band = max(3, round(band_frac * size))
    interior = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=band) > 0
    ring_out = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(6, band)) > 0
    ring_in = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(2, band // 4)) > 0
    ring = ring_out & ~ring_in
    if np.count_nonzero(interior) < 100 or np.count_nonzero(ring) < 100:
        return mask
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    d_bg = _min_dist(lab, _palette(lab[ring]))
    d_fg = _min_dist(lab, _palette(lab[interior]))
    like_bg = (m > 0) & (d_bg < 0.7 * d_fg) & (d_bg < 30.0)
    drop = _shallow_fringe(like_bg, m, interior)
    out = np.where(drop, 0, m).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Anti-aliased outline pixels are half garment, half background: neither palette claims them.
    # On high contrast (black dress on white) they showed as white specks along the side seams, so
    # the texture mask stops EDGE_TRIM_PX inside; the atlas fill extends the garment colour there.
    out = cv2.erode(out, np.ones((3, 3), np.uint8), iterations=EDGE_TRIM_PX)
    return (_largest_component(out * 255) > 0).astype(np.uint8) * 255
