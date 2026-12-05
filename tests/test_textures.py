from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tryon.body import BodyState
from tryon.garments import (
    MAX_TEXTURE_SIZE,
    TextureSpec,
    build_bind_joints,
    build_garment_texture,
    default_body_profile,
    default_phase5_presets,
    load_or_build_texture,
    load_or_generate_garment,
)
from tryon.garments.textures import (
    extract_dominant_color,
    extract_foreground_mask,
    extract_tileable_swatch,
)
from tryon.pose import NUM_LANDMARKS
from tryon.render.renderer import ModernGLRenderer, RenderConfig


@pytest.mark.parametrize("pattern", ["solid", "striped", "checked", "printed"])
def test_all_four_patterns_build_within_budget(pattern: str):
    spec = TextureSpec(name=f"test_{pattern}", pattern=pattern, size=512)
    tex = build_garment_texture(spec)
    assert tex.rgb.dtype == np.uint8
    assert tex.rgb.shape == (512, 512, 3)
    assert tex.width <= MAX_TEXTURE_SIZE and tex.height <= MAX_TEXTURE_SIZE
    assert tex.memory_bytes == 512 * 512 * 3


def test_printed_garment_has_front_graphic_and_plain_back():
    spec = TextureSpec(
        name="front_only_check",
        pattern="printed",
        primary_color=(0.15, 0.17, 0.22),
        secondary_color=(0.95, 0.94, 0.90),
        accent_color=(0.88, 0.38, 0.18),
        size=512,
    )
    tex = build_garment_texture(spec)
    # Front panel is left half (cols 0..256), back panel is right half (cols 256..512).
    front_chest = tex.rgb[120:290, 75:185].astype(np.float32)
    back_panel = tex.rgb[120:290, 300:460].astype(np.float32)
    assert float(np.std(front_chest)) > 35.0
    assert float(np.std(back_panel)) < 8.0


def test_size_clamped_to_max_texture_budget():
    spec = TextureSpec(name="oversized", pattern="solid", size=4096)
    tex = build_garment_texture(spec)
    assert tex.width == MAX_TEXTURE_SIZE
    assert tex.height == MAX_TEXTURE_SIZE


def test_rgba_cutout_extraction_solid_striped_and_printed(tmp_path: Path):
    # Create a synthetic RGBA shirt cutout (transparent background, striped shirt in center).
    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    for y in range(40, 220):
        color = (30, 80, 170) if ((y // 12) % 2 == 0) else (235, 235, 230)
        rgba[y, 56:200, :3] = color
        rgba[y, 56:200, 3] = 255
    cutout_path = tmp_path / "shirt_cutout.png"
    Image.fromarray(rgba, mode="RGBA").save(cutout_path)

    mask = extract_foreground_mask(rgba)
    assert int(mask.sum()) == (220 - 40) * (200 - 56)
    dom = extract_dominant_color(rgba, mask)
    assert all(0.0 <= c <= 1.0 for c in dom)

    swatch = extract_tileable_swatch(rgba, mask, swatch_size=128)
    assert swatch.shape == (128, 128, 3)
    # Seamless 2x2 mirror tile must match across opposite borders.
    assert np.allclose(swatch[0], swatch[-1], atol=1)
    assert np.allclose(swatch[:, 0], swatch[:, -1], atol=1)

    for pattern in ("solid", "striped", "printed"):
        spec = TextureSpec(name=f"cut_{pattern}", pattern=pattern, cutout_path=cutout_path, size=256)
        tex = build_garment_texture(spec)
        assert tex.rgb.shape == (256, 256, 3)


def test_texture_disk_cache_roundtrip(tmp_path: Path):
    spec = TextureSpec(name="cached_plaid", pattern="checked", size=256)
    t1 = load_or_build_texture(spec, cache_dir=tmp_path)
    assert t1.cache_path is not None and t1.cache_path.exists()
    t2 = load_or_build_texture(spec, cache_dir=tmp_path)
    assert t1.cache_path == t2.cache_path
    assert np.array_equal(t1.rgb, t2.rgb)


def test_offscreen_gl_renders_all_four_phase5_textured_presets(tmp_path: Path):
    w, h = 480, 360
    bg = np.full((h, w, 3), 235, dtype=np.uint8)
    profile = default_body_profile()
    _, tshirt = load_or_generate_garment("tshirt", profile)
    _, pants = load_or_generate_garment("pants", profile)
    bind_joints = build_bind_joints(profile)
    state = BodyState(
        t=1.0,
        joints=bind_joints,
        visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
        yaw=0.0,
        facing_front=True,
        root_screen_px=(w * 0.5, h * 0.54),
        depth_m=2.1,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=np.zeros(3, dtype=np.float32),
        shoulder_center=np.array([0.0, profile.torso_length_m, 0.0], dtype=np.float32),
        neck=np.array([0.0, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
        spine=np.array([0.0, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
        tracking_confidence=1.0,
    )

    renderer = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    rendered_frames: list[np.ndarray] = []
    try:
        renderer.view_mode = "garments"
        for idx, (_label, top_spec, bot_spec) in enumerate(default_phase5_presets(), start=1):
            top_tex = load_or_build_texture(top_spec, cache_dir=tmp_path)
            bot_tex = load_or_build_texture(bot_spec, cache_dir=tmp_path)
            renderer.set_garments(
                [
                    (pants, bot_tex.dominant_color, bot_tex),
                    (tshirt, top_tex.dominant_color, top_tex),
                ],
                profile,
            )
            # Two 512x512 RGB textures = 1.5 MB total (strictly within Pi budget).
            assert renderer.texture_memory_bytes <= 2 * MAX_TEXTURE_SIZE * MAX_TEXTURE_SIZE * 3
            renderer.render_frame(idx, bg, state, swap_buffers=False)
            rgb = renderer.read_framebuffer_rgb()
            non_bg = np.any(np.abs(rgb.astype(np.int16) - 235) > 20, axis=2)
            assert int(np.sum(non_bg)) > 1500
            rendered_frames.append(rgb)
    finally:
        renderer.close()

    # Every preset must produce a visually distinct rendered image.
    for i in range(len(rendered_frames)):
        for j in range(i + 1, len(rendered_frames)):
            diff = float(
                np.mean(np.abs(rendered_frames[i].astype(np.float32) - rendered_frames[j].astype(np.float32)))
            )
            assert diff > 0.5
