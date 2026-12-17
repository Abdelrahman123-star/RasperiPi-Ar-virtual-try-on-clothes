"""Messages and buttons are drawn over the clothes, not under them."""

import numpy as np
import pytest

from tryon.config import load_config
from tryon.guide import GuideBanner
from tryon.render import create_renderer


def test_banner_on_a_transparent_layer_has_opaque_text_and_a_translucent_band():
    layer = np.zeros((480, 640, 4), np.uint8)
    shown = GuideBanner().apply(layer, "Step back")
    alpha = shown[..., 3]
    assert (alpha[:300] == 0).all()
    assert (alpha == 255).any() and ((alpha > 100) & (alpha < 220)).any()


def test_overlay_is_the_last_thing_drawn():
    try:
        renderer = create_renderer(load_config("laptop"), visible=False, vsync_override=False)
    except Exception as exc:  # noqa: BLE001 - no OpenGL on this machine
        pytest.skip(f"no OpenGL: {exc}")
    try:
        frame = np.full((720, 1280, 3), 200, np.uint8)
        layer = np.zeros((720, 1280, 4), np.uint8)
        layer[300:420, 500:780] = (0, 0, 255, 255)  # opaque red, BGRA
        renderer.set_overlay(layer)
        renderer.render_frame(1, frame, None, swap_buffers=False)
        x, y, w, h = renderer._ctx.viewport
        px = np.frombuffer(renderer._ctx.screen.read(viewport=(x, y, w, h)), np.uint8).reshape(h, w, 3)
        assert tuple(px[h // 2, w // 2]) == (255, 0, 0)
        assert tuple(px[h // 10, w // 10]) == (200, 200, 200)
        renderer.set_overlay(None)
        renderer.render_frame(1, frame, None, swap_buffers=False)
        px = np.frombuffer(renderer._ctx.screen.read(viewport=(x, y, w, h)), np.uint8).reshape(h, w, 3)
        assert tuple(px[h // 2, w // 2]) == (200, 200, 200)
    finally:
        renderer.close()
