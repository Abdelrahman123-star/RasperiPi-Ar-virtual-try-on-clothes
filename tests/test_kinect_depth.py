"""Lining Kinect depth up with the colour picture (no hardware needed)."""

import numpy as np

from tryon.camera import FrameSource
from tryon.platform.kinect_win import align_depth_to_color


def _identity_map():
    ys, xs = np.mgrid[0:240, 0:320]
    return np.stack([xs * 2, ys * 2], axis=-1).astype(np.int32)  # colour pixels are twice as many


def test_values_become_millimetres_at_the_mapped_pixel():
    raw = np.zeros((240, 320), np.uint16)
    raw[100, 50] = 2000 << 3
    xy = _identity_map()
    xy[100, 50] = (200, 20)  # this reading belongs to colour pixel (200, 20)
    out = align_depth_to_color(raw, xy, np.zeros((240, 320), np.uint16))
    assert out[10, 100] == 2000
    assert out[100, 50] == 0


def test_nearer_reading_wins_and_off_picture_readings_are_dropped():
    raw = np.zeros((240, 320), np.uint16)
    raw[0, 0], raw[0, 1], raw[5, 5] = 3000 << 3, 900 << 3, 1500 << 3
    xy = _identity_map()
    xy[0, 0] = xy[0, 1] = (300, 300)
    xy[5, 5] = (-10, 900)
    out = align_depth_to_color(raw, xy, np.zeros((240, 320), np.uint16))
    assert out[150, 150] == 900
    assert set(np.unique(out)) == {0, 900}


def test_one_pixel_gaps_are_filled():
    raw = np.full((240, 320), 1000 << 3, np.uint16)
    raw[120, 160] = 0
    out = align_depth_to_color(raw, _identity_map(), np.zeros((240, 320), np.uint16))
    assert out[120, 160] == 1000


def test_sources_without_depth_return_none():
    assert FrameSource(0, depth=True).latest_depth() is None
