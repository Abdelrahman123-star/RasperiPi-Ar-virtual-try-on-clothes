"""Garment texture synthesis, cutout swatch extraction, and disk caching (Phase 5).

Builds <= 1024x1024 RGB textures (default 512x512 = 0.75 MB) once at garment selection time
and caches them as PNGs under data/cache/textures/. Zero disk I/O in the per-frame render loop.

UV layout matches docs/07_GARMENT_PIPELINE.md:
- Left half  (u in [0.0, 0.5]): FRONT panel (u=0.25 is chest center).
- Right half (u in [0.5, 1.0]): BACK panel  (u=0.75 is back center).
For printed garments, the print/decal is placed on the front panel only; the back is plain base
fabric (per docs/07_GARMENT_PIPELINE.md).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon.config import PROJECT_ROOT

log = logging.getLogger(__name__)

MAX_TEXTURE_SIZE = 1024
DEFAULT_TEXTURE_SIZE = 512
TEXTURE_CACHE_SCHEMA = 2
DEFAULT_TEXTURE_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "textures"
VALID_PATTERNS = ("solid", "striped", "checked", "printed")


@dataclass(frozen=True)
class TextureSpec:
    """Parameters describing how to synthesize or extract a garment's albedo texture."""

    name: str
    pattern: str = "solid"
    primary_color: tuple[float, float, float] = (0.18, 0.34, 0.58)
    secondary_color: tuple[float, float, float] = (0.94, 0.94, 0.91)
    accent_color: tuple[float, float, float] = (0.82, 0.25, 0.22)
    cutout_path: Path | None = None
    tile_repeat: tuple[int, int] = (4, 4)
    size: int = DEFAULT_TEXTURE_SIZE

    def clamped_size(self) -> int:
        return int(min(max(self.size, 64), MAX_TEXTURE_SIZE))


@dataclass
class GarmentTexture:
    """In-memory RGB texture (+ optional glTF PBR normal & ORM maps) for mipmapped OpenGL samplers."""

    name: str
    pattern: str
    rgb: np.ndarray  # (H, W, 3) uint8, row 0 = top (v=1.0)
    dominant_color: tuple[float, float, float]
    cache_path: Path | None = None
    normal_rgb: np.ndarray | None = None  # optional tangent-space normal map (H, W, 3) uint8
    orm_rgb: np.ndarray | None = None  # optional glTF ORM map (R=AO, G=Roughness, B=Metallic)

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def memory_bytes(self) -> int:
        total = int(self.rgb.nbytes)
        if self.normal_rgb is not None:
            total += int(self.normal_rgb.nbytes)
        if self.orm_rgb is not None:
            total += int(self.orm_rgb.nbytes)
        return total


def _rgb01_to_u8(color: tuple[float, float, float]) -> np.ndarray:
    return np.clip(np.round(np.asarray(color, dtype=np.float32) * 255.0), 0, 255).astype(np.float32)


def _cotton_weave(h: int, w: int, strength: float = 0.045) -> np.ndarray:
    """Deterministic subtle warp/weft woven cotton modulation centered at 1.0."""
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    warp = np.sin(xx * (np.pi * 0.5)) * 0.5 + 0.5
    weft = np.sin(yy * (np.pi * 0.5)) * 0.5 + 0.5
    checker = ((xx.astype(np.int32) + yy.astype(np.int32)) & 1).astype(np.float32)
    # Soft multi-scale slub so fabric reads naturally at both close and mirror distance.
    slub = 0.5 * np.sin(xx * 0.13 + np.sin(yy * 0.07)) + 0.5 * np.sin(yy * 0.11)
    weave = (0.45 * warp + 0.45 * weft + 0.10 * checker) * 2.0 - 1.0
    mod = 1.0 + strength * (0.70 * weave + 0.30 * slub)
    return mod[:, :, None].astype(np.float32)


def extract_foreground_mask(image: np.ndarray) -> np.ndarray:
    """Return boolean (H, W) foreground mask from an RGBA cutout (or RGB with uniform backdrop)."""
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3|4) image, got shape {image.shape}")
    if image.shape[2] == 4:
        mask = image[:, :, 3] > 128
        if int(np.sum(mask)) > 0:
            return mask
    # Fallback for RGB cutouts without alpha: segment away from median border color.
    rgb = image[:, :, :3].astype(np.float32)
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
    mask = dist > 24.0
    if int(np.sum(mask)) < 64:
        return np.ones(image.shape[:2], dtype=bool)
    return mask


def extract_dominant_color(image: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Return robust median foreground RGB in [0, 1]."""
    rgb = image[:, :, :3]
    fg = rgb[mask]
    if len(fg) == 0:
        fg = rgb.reshape(-1, 3)
    med = np.median(fg, axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]))


def extract_tileable_swatch(image: np.ndarray, mask: np.ndarray, swatch_size: int = 128) -> np.ndarray:
    """Crop a clean interior foreground square and mirror-blend it into a seamless tileable swatch."""
    rgb = image[:, :, :3]
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(ys) < 16:
        crop = rgb
    else:
        # Distance transform finds the deepest interior point far from cutout edges/background.
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        max_r = float(dist[cy, cx])
        half = max(int(max_r * 0.55), 8)
        y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
        x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            crop = rgb

    half_s = max(swatch_size // 2, 16)
    q = cv2.resize(crop, (half_s, half_s), interpolation=cv2.INTER_AREA)
    # 2x2 mirror tile guarantees C0 continuity across both horizontal and vertical tile boundaries.
    top = np.concatenate([q, np.fliplr(q)], axis=1)
    bot = np.concatenate([np.flipud(q), np.flipud(np.fliplr(q))], axis=1)
    tile = np.concatenate([top, bot], axis=0)
    if tile.shape[0] != swatch_size or tile.shape[1] != swatch_size:
        tile = cv2.resize(tile, (swatch_size, swatch_size), interpolation=cv2.INTER_LINEAR)
    return tile.astype(np.uint8)


def _tile_swatch_to_canvas(swatch: np.ndarray, size: int, repeat: tuple[int, int]) -> np.ndarray:
    rep_x = max(int(repeat[0]), 1)
    rep_y = max(int(repeat[1]), 1)
    cell_w = max(size // rep_x, 8)
    cell_h = max(size // rep_y, 8)
    cell = cv2.resize(swatch, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    tiled = np.tile(cell, (rep_y + 1, rep_x + 1, 1))[:size, :size, :]
    return tiled.astype(np.uint8)


def _generate_solid(size: int, primary: tuple[float, float, float]) -> np.ndarray:
    base = np.broadcast_to(_rgb01_to_u8(primary), (size, size, 3)).copy()
    lit = base * _cotton_weave(size, size, strength=0.05)
    return np.clip(lit, 0, 255).astype(np.uint8)


def _generate_striped(
    size: int,
    primary: tuple[float, float, float],
    secondary: tuple[float, float, float],
    repeats: int = 10,
) -> np.ndarray:
    """Horizontal Breton stripes tiled seamlessly around front and back panels."""
    c1 = _rgb01_to_u8(primary)
    c2 = _rgb01_to_u8(secondary)
    yy = np.linspace(0.0, float(repeats), size, endpoint=False, dtype=np.float32)
    phase = yy - np.floor(yy)
    # Crisp 38% stripe width with 2-pixel anti-aliased edge to prevent aliasing shimmer.
    edge = np.clip((0.38 - phase) * 28.0, 0.0, 1.0) * np.clip(phase * 28.0, 0.0, 1.0)
    row_rgb = c2[None, :] * (1.0 - edge[:, None]) + c1[None, :] * edge[:, None]
    img = np.broadcast_to(row_rgb[:, None, :], (size, size, 3)).copy()
    img *= _cotton_weave(size, size, strength=0.045)
    return np.clip(img, 0, 255).astype(np.uint8)


def _generate_checked(
    size: int,
    primary: tuple[float, float, float],
    secondary: tuple[float, float, float],
    accent: tuple[float, float, float],
    repeats: int = 8,
) -> np.ndarray:
    """Classic woven plaid / gingham check pattern (seamless across front & back)."""
    c1 = _rgb01_to_u8(primary)
    c2 = _rgb01_to_u8(secondary)
    c3 = _rgb01_to_u8(accent)
    # Double horizontal repeat so front [0..0.5] and back [0.5..1.0] each have square checks.
    uu = np.linspace(0.0, float(repeats * 2), size, endpoint=False, dtype=np.float32)
    vv = np.linspace(0.0, float(repeats), size, endpoint=False, dtype=np.float32)
    u_ph = uu - np.floor(uu)
    v_ph = vv - np.floor(vv)

    # Broad primary bands + thin accent overcheck lines.
    u_band = ((u_ph >= 0.08) & (u_ph <= 0.50)).astype(np.float32)[None, :]
    v_band = ((v_ph >= 0.08) & (v_ph <= 0.50)).astype(np.float32)[:, None]
    u_thin = ((u_ph >= 0.72) & (u_ph <= 0.78)).astype(np.float32)[None, :]
    v_thin = ((v_ph >= 0.72) & (v_ph <= 0.78)).astype(np.float32)[:, None]

    # Blend warp & weft colors like real yarn-dyed plaid.
    mix_primary = 0.45 * u_band + 0.45 * v_band
    img = c2[None, None, :] * (1.0 - mix_primary[:, :, None]) + c1[None, None, :] * mix_primary[:, :, None]
    accent_mask = np.clip(u_thin + v_thin, 0.0, 1.0)[:, :, None]
    img = img * (1.0 - 0.72 * accent_mask) + c3[None, None, :] * (0.72 * accent_mask)
    img *= _cotton_weave(size, size, strength=0.05)
    return np.clip(img, 0, 255).astype(np.uint8)


def _stamp_front_graphic(
    canvas: np.ndarray,
    secondary: tuple[float, float, float],
    accent: tuple[float, float, float],
) -> np.ndarray:
    """Draw a crisp geometric chest print on the FRONT panel only (u in [0.15, 0.35], v in [0.46, 0.74])."""
    out = canvas.copy()
    h, w = out.shape[:2]
    # Note: row 0 is top (v=1.0), so v in [0.46, 0.74] -> rows in [0.26*h, 0.54*h].
    # Front center is u = 0.25 -> x = 0.25 * w.
    cx, cy = int(w * 0.25), int(h * 0.38)
    rx, ry = int(w * 0.105), int(h * 0.115)
    c_sec = tuple(int(v) for v in _rgb01_to_u8(secondary))
    c_acc = tuple(int(v) for v in _rgb01_to_u8(accent))

    # Draw graphic onto a small overlay, then alpha-blend with fabric weave preserved.
    overlay = out.copy()
    # Outer badge ring.
    cv2.ellipse(
        overlay, (cx, cy), (rx, ry), 0, 0, 360, c_sec, thickness=max(2, h // 110), lineType=cv2.LINE_AA
    )
    # Rising sun circle inside badge.
    sun_r = max(4, int(ry * 0.26))
    cv2.circle(overlay, (cx, cy - int(ry * 0.28)), sun_r, c_acc, thickness=-1, lineType=cv2.LINE_AA)
    # Stylized geometric mountain peaks.
    pts_big = np.array(
        [
            [cx - int(rx * 0.72), cy + int(ry * 0.52)],
            [cx - int(rx * 0.12), cy - int(ry * 0.22)],
            [cx + int(rx * 0.45), cy + int(ry * 0.52)],
        ],
        dtype=np.int32,
    )
    pts_small = np.array(
        [
            [cx + int(rx * 0.02), cy + int(ry * 0.52)],
            [cx + int(rx * 0.38), cy - int(ry * 0.05)],
            [cx + int(rx * 0.74), cy + int(ry * 0.52)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(overlay, [pts_big], c_sec, lineType=cv2.LINE_AA)
    cv2.fillPoly(overlay, [pts_small], c_acc, lineType=cv2.LINE_AA)
    # Minimalist horizontal stripe under badge.
    bar_y = cy + int(ry * 0.74)
    cv2.line(
        overlay,
        (cx - int(rx * 0.60), bar_y),
        (cx + int(rx * 0.60), bar_y),
        c_sec,
        thickness=max(2, h // 120),
        lineType=cv2.LINE_AA,
    )

    # Blend 90% ink + 10% underlying cloth weave so the print looks screen-printed onto fabric.
    return cv2.addWeighted(overlay, 0.90, out, 0.10, 0).astype(np.uint8)


def _stamp_cutout_front_decal(
    canvas: np.ndarray,
    cutout_img: np.ndarray,
    cutout_mask: np.ndarray,
) -> np.ndarray:
    """Stamp the center graphic region of a printed cutout onto the front chest (back stays plain)."""
    out = canvas.copy()
    h, w = out.shape[:2]
    ys, xs = np.nonzero(cutout_mask)
    if len(ys) < 16:
        return out
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # Crop inner chest area (avoiding sleeves/collar edges of the photo).
    bh, bw = y1 - y0, x1 - x0
    cy0, cy1 = y0 + int(bh * 0.18), y0 + int(bh * 0.68)
    cx0, cx1 = x0 + int(bw * 0.22), x0 + int(bw * 0.78)
    patch = cutout_img[cy0:cy1, cx0:cx1, :3]
    if patch.size == 0:
        return out

    # Place on front chest (u in [0.16, 0.34], v in [0.46, 0.74]).
    dst_x0, dst_x1 = int(w * 0.16), int(w * 0.34)
    dst_y0, dst_y1 = int(h * 0.26), int(h * 0.54)
    dw, dh = max(dst_x1 - dst_x0, 8), max(dst_y1 - dst_y0, 8)
    resized = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Soft elliptical feather mask so the decal blends seamlessly into the base fabric.
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, dh, dtype=np.float32),
        np.linspace(-1.0, 1.0, dw, dtype=np.float32),
        indexing="ij",
    )
    r = np.sqrt(xx * xx + yy * yy)
    alpha = np.clip((1.0 - r) / 0.30, 0.0, 1.0)[:, :, None]
    roi = out[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)
    out[dst_y0:dst_y1, dst_x0:dst_x1] = np.clip(roi * (1.0 - alpha) + resized * alpha, 0, 255).astype(
        np.uint8
    )
    return out


def build_garment_texture(spec: TextureSpec) -> GarmentTexture:
    """Synthesize or extract a <= 1024x1024 RGB garment texture according to `spec`."""
    if spec.pattern not in VALID_PATTERNS:
        raise ValueError(f"Unsupported pattern '{spec.pattern}'. Expected one of {VALID_PATTERNS}")
    size = spec.clamped_size()

    if spec.cutout_path is not None:
        if not spec.cutout_path.exists():
            raise FileNotFoundError(f"Cutout image not found: {spec.cutout_path}")
        img = np.asarray(Image.open(spec.cutout_path).convert("RGBA"))
        mask = extract_foreground_mask(img)
        dom = extract_dominant_color(img, mask)
        if spec.pattern == "solid":
            rgb = _generate_solid(size, dom)
        elif spec.pattern == "printed":
            base = _generate_solid(size, dom)
            rgb = _stamp_cutout_front_decal(base, img, mask)
        else:
            swatch = extract_tileable_swatch(img, mask, swatch_size=128)
            rgb = _tile_swatch_to_canvas(swatch, size, spec.tile_repeat)
        return GarmentTexture(name=spec.name, pattern=spec.pattern, rgb=rgb, dominant_color=dom)

    if spec.pattern == "solid":
        rgb = _generate_solid(size, spec.primary_color)
    elif spec.pattern == "striped":
        rgb = _generate_striped(size, spec.primary_color, spec.secondary_color, repeats=10)
    elif spec.pattern == "checked":
        rgb = _generate_checked(size, spec.primary_color, spec.secondary_color, spec.accent_color, repeats=8)
    else:  # printed
        base = _generate_solid(size, spec.primary_color)
        rgb = _stamp_front_graphic(base, spec.secondary_color, spec.accent_color)

    return GarmentTexture(
        name=spec.name,
        pattern=spec.pattern,
        rgb=rgb,
        dominant_color=spec.primary_color,
    )


def texture_cache_key(spec: TextureSpec) -> str:
    payload: dict[str, object] = {
        "schema": TEXTURE_CACHE_SCHEMA,
        "name": spec.name,
        "pattern": spec.pattern,
        "primary": [round(c, 4) for c in spec.primary_color],
        "secondary": [round(c, 4) for c in spec.secondary_color],
        "accent": [round(c, 4) for c in spec.accent_color],
        "tile_repeat": list(spec.tile_repeat),
        "size": spec.clamped_size(),
    }
    if spec.cutout_path is not None and spec.cutout_path.exists():
        st = spec.cutout_path.stat()
        payload["cutout"] = {
            "path": str(spec.cutout_path.resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_or_build_texture(
    spec: TextureSpec,
    cache_dir: Path | None = None,
) -> GarmentTexture:
    """Return cached PNG texture from `data/cache/textures/`, building and saving on first miss."""
    cdir = cache_dir or DEFAULT_TEXTURE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    key = texture_cache_key(spec)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in spec.name)
    png_path = cdir / f"{safe_name}_{spec.pattern}_{key}.png"

    if png_path.exists():
        rgb = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
        if rgb.shape[0] <= MAX_TEXTURE_SIZE and rgb.shape[1] <= MAX_TEXTURE_SIZE:
            med = np.median(rgb.reshape(-1, 3), axis=0) / 255.0
            dom = (float(med[0]), float(med[1]), float(med[2]))
            return GarmentTexture(
                name=spec.name,
                pattern=spec.pattern,
                rgb=rgb,
                dominant_color=dom,
                cache_path=png_path,
            )

    tex = build_garment_texture(spec)
    Image.fromarray(tex.rgb, mode="RGB").save(png_path, format="PNG")
    tex.cache_path = png_path
    log.info(
        "Built & cached %s texture (%s, %dx%d, %.2f MB) -> %s",
        tex.name,
        tex.pattern,
        tex.width,
        tex.height,
        tex.memory_bytes / (1024 * 1024),
        png_path.name,
    )
    return tex


def default_phase5_presets() -> list[tuple[str, TextureSpec, TextureSpec]]:
    """Four curated (label, top_texture_spec, pants_texture_spec) outfits covering Phase 5 DoD."""
    return [
        (
            "Solid Cotton + Dark Denim",
            TextureSpec(
                name="solid_cobalt",
                pattern="solid",
                primary_color=(0.18, 0.34, 0.58),
            ),
            TextureSpec(
                name="dark_denim",
                pattern="solid",
                primary_color=(0.15, 0.17, 0.22),
            ),
        ),
        (
            "Breton Striped + Navy Chino",
            TextureSpec(
                name="breton_striped",
                pattern="striped",
                primary_color=(0.14, 0.22, 0.38),
                secondary_color=(0.92, 0.91, 0.88),
            ),
            TextureSpec(
                name="navy_chino",
                pattern="solid",
                primary_color=(0.13, 0.16, 0.24),
            ),
        ),
        (
            "Classic Plaid Check + Charcoal",
            TextureSpec(
                name="classic_plaid",
                pattern="checked",
                primary_color=(0.16, 0.28, 0.22),
                secondary_color=(0.86, 0.84, 0.78),
                accent_color=(0.74, 0.20, 0.18),
            ),
            TextureSpec(
                name="charcoal_twill",
                pattern="solid",
                primary_color=(0.18, 0.18, 0.20),
            ),
        ),
        (
            "Front Print Graphic + Indigo",
            TextureSpec(
                name="mountain_print",
                pattern="printed",
                primary_color=(0.16, 0.18, 0.22),
                secondary_color=(0.94, 0.92, 0.86),
                accent_color=(0.86, 0.42, 0.20),
            ),
            TextureSpec(
                name="indigo_denim",
                pattern="solid",
                primary_color=(0.14, 0.19, 0.30),
            ),
        ),
    ]
