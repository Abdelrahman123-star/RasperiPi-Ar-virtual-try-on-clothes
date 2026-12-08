"""Front/back photo textures: crop, colour-match, background fill and a single texture atlas.

The original photo pixels are kept (no generative model). The runtime renderer samples one
albedo texture per garment, so the GLB uses an atlas: front cell | back cell | plain strip
(inner fabric colour for the inside shell and rims). texture_front.png / texture_back.png are
also written separately (RGBA, alpha = garment mask) as the preserved photo textures.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ATLAS_W = 1024
STRIP_H = 16
MAX_ATLAS_H = 1024


@dataclass
class TextureAtlas:
    rgb: np.ndarray  # (H, W, 3) uint8, row 0 = top
    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 in the front-photo frame
    cell_w: int
    cell_h: int
    front_rgba: np.ndarray
    back_rgba: np.ndarray
    plain_rgb: tuple[int, int, int]
    back_gain: tuple[float, float, float]
    cell_masks: tuple[np.ndarray, np.ndarray] | None = None  # front / back mask at cell size (uint8)

    def uv(self, pts_px: np.ndarray, side: np.ndarray) -> np.ndarray:
        """glTF-style UV (v = 0 at the top) for front (+1) / back (-1) panel points."""
        x0, y0, x1, y1 = self.crop
        u = (pts_px[:, 0] - x0) / max(x1 - x0, 1) * self.cell_w
        v = (pts_px[:, 1] - y0) / max(y1 - y0, 1) * self.cell_h
        u = np.where(side > 0, u, u + self.cell_w)
        h, w = self.rgb.shape[:2]
        return np.stack([u / w, v / h], axis=1).astype(np.float32)

    def plain_uv(self, n: int) -> np.ndarray:
        h, w = self.rgb.shape[:2]
        return np.tile(np.array([[0.25, (h - 0.5 * STRIP_H) / h]], np.float32), (n, 1))


def fill_background(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extend garment colours outward (multi-scale normalized blur) so mipmaps never pull in background."""
    m = cv2.erode((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(np.float32)
    img = rgb.astype(np.float32)
    out = img * m[..., None]
    filled = m > 0
    for sigma in (2, 4, 8, 16, 32, 64, 128):
        num = cv2.GaussianBlur(img * m[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(m, (0, 0), sigma)
        ok = (den > 1e-3) & ~filled
        out[ok] = num[ok] / den[ok][:, None]
        filled |= ok
        if filled.all():
            break
    if not filled.all():
        out[~filled] = np.median(img[m > 0], axis=0)
    return np.clip(out, 0, 255).astype(np.uint8)


def match_back_colors(
    front: np.ndarray, fmask: np.ndarray, back: np.ndarray, bmask: np.ndarray
) -> tuple[np.ndarray, tuple]:
    """Per-channel gain (clamped to +-15 %) so both photos share white balance/exposure."""
    f_med = np.median(front[fmask > 0].reshape(-1, 3).astype(np.float32), axis=0)
    b_med = np.median(back[bmask > 0].reshape(-1, 3).astype(np.float32), axis=0)
    gain = np.clip((f_med + 1.0) / (b_med + 1.0), 0.85, 1.15)
    out = np.clip(back.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out, tuple(float(g) for g in gain)


def build_atlas(
    front: np.ndarray,
    front_mask: np.ndarray,
    back: np.ndarray,
    back_mask: np.ndarray,
    crop_mask: np.ndarray | None = None,
) -> TextureAtlas:
    """crop_mask: the full garment outline when the texture masks were trimmed (UVs use its crop)."""
    ys, xs = np.nonzero(front_mask if crop_mask is None else crop_mask)
    h, w = front_mask.shape
    pad = round(0.02 * max(h, w))
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, w)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, h)
    back_m, gain = match_back_colors(front, front_mask, back, back_mask)
    cw = ATLAS_W // 2
    ch = min(round(cw * (y1 - y0) / max(x1 - x0, 1)), MAX_ATLAS_H - STRIP_H)

    def cell_mask(m: np.ndarray) -> np.ndarray:
        return cv2.resize(m[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_NEAREST)

    def cell(img: np.ndarray, m: np.ndarray) -> np.ndarray:
        # resize to the final cell first, then fill the background there (cheap at 512 px)
        c = cv2.resize(img[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_AREA)
        return fill_background(c, cell_mask(m))

    atlas = np.zeros((ch + STRIP_H, ATLAS_W, 3), np.uint8)
    atlas[:ch, :cw] = cell(front, front_mask)
    # The back panel uses the front outline; where the aligned back mask is slightly smaller the
    # fill extends the back photo's own colours instead of sampling the background.
    atlas[:ch, cw:] = cell(back_m, back_mask)
    med = np.median(front[front_mask > 0].reshape(-1, 3), axis=0)
    plain = tuple(int(v) for v in np.clip(med * 0.85, 0, 255))
    atlas[ch:] = plain

    def rgba(img: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.dstack([img[y0:y1, x0:x1], m[y0:y1, x0:x1]]).astype(np.uint8)

    return TextureAtlas(
        rgb=atlas,
        crop=(x0, y0, x1, y1),
        cell_w=cw,
        cell_h=ch,
        front_rgba=rgba(front, front_mask),
        back_rgba=rgba(back_m, back_mask),
        plain_rgb=plain,
        back_gain=gain,
        cell_masks=(cell_mask(front_mask), cell_mask(back_mask)),
    )
