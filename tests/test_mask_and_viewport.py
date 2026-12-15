"""Unit tests for aspect-preserving viewport and fast-attack person-mask smoothing."""

from __future__ import annotations

import cv2
import numpy as np

from tryon.render.garment_pass import smooth_person_mask
from tryon.render.renderer import compute_aspect_viewport


def test_compute_aspect_viewport_16_9_fills_16_9_window() -> None:
    assert compute_aspect_viewport(1280, 720, 1280, 720) == (0, 0, 1280, 720)


def test_compute_aspect_viewport_4_3_kinect_pillarboxes_in_16_9_window() -> None:
    x, y, w, h = compute_aspect_viewport(1280, 720, 640, 480)
    assert (x, y, w, h) == (160, 0, 960, 720)
    assert abs((w / h) - (640 / 480)) < 1e-3


def test_compute_aspect_viewport_wide_frame_letterboxes_in_4_3_window() -> None:
    x, y, w, h = compute_aspect_viewport(800, 600, 1280, 720)
    assert x == 0
    assert w == 800
    assert h == 450
    assert y == 75


def test_smooth_person_mask_fast_attack_no_leading_edge_lag() -> None:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    prev = np.zeros((64, 64), dtype=np.float32)
    curr = np.zeros((64, 64), dtype=np.uint8)
    curr[20:44, 20:44] = 255
    smooth, out_u8 = smooth_person_mask(curr, prev, kernel)
    # Center of newly occupied person region must jump immediately to full opacity (no lag).
    assert int(out_u8[32, 32]) == 255
    assert smooth.shape == (64, 64)


def test_smooth_person_mask_gentle_release_decays_smoothly() -> None:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    first = np.zeros((64, 64), dtype=np.uint8)
    first[20:44, 20:44] = 255
    prev_smooth, _ = smooth_person_mask(first, None, kernel)
    empty = np.zeros((64, 64), dtype=np.uint8)
    _, out_after = smooth_person_mask(empty, prev_smooth, kernel)
    assert 80 <= int(out_after[32, 32]) <= 140
