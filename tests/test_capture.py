"""Snapshots keep everything needed to redraw a frame, and the fit scores count what they say."""

from dataclasses import replace

import numpy as np

from tryon.capture import load_capture, save_in_background
from tryon.fit_scores import coverage, dark_pixels, holes, shoulder_bare, sleeve_on_arm, spill
from tryon.garments import default_body_profile
from tryon.reconstruct.preview import body_state


def test_snapshot_round_trip(tmp_path):
    state = replace(body_state(default_body_profile(), 0.0), mask=np.full((10, 12), 200, np.uint8))
    frame = np.full((48, 64, 3), 7, np.uint8)
    depth = np.arange(24 * 32, dtype=np.uint16).reshape(24, 32)
    path, thread = save_in_background(frame, depth, state, default_body_profile(), ["tshirt_001"], tmp_path)
    frame[:] = 0  # the live loop reuses its buffers; the snapshot must already hold its own copy
    thread.join()
    got = load_capture(path)
    assert got.frame_bgr.max() == 7 and np.array_equal(got.depth_mm, depth)
    assert got.garments == ["tshirt_001"] and got.profile == default_body_profile()
    assert np.allclose(got.state.joints, state.joints) and got.state.mask.shape == (10, 12)
    assert got.fov_horizontal_deg is None  # not given: older snapshots read the same way


def test_snapshot_keeps_the_camera_field_of_view(tmp_path):
    state = body_state(default_body_profile(), 0.0)
    frame = np.zeros((48, 64, 3), np.uint8)
    path, thread = save_in_background(
        frame, None, state, default_body_profile(), [], tmp_path, fov_horizontal_deg=70.0
    )
    thread.join()
    assert load_capture(path).fov_horizontal_deg == 70.0


def test_scores_count_the_right_pixels():
    garment = np.zeros((20, 20), bool)
    garment[5:15, 5:10] = True
    torso = np.zeros((20, 20), bool)
    torso[5:15, 5:15] = True
    arms = np.zeros((20, 20), bool)
    assert coverage(garment, torso, arms) == 0.5
    assert spill(garment, torso, slack_px=0) == 0.0
    assert spill(garment, np.zeros((20, 20), bool), slack_px=0) == 1.0
    after = garment.copy()
    after[5:7] = False
    assert holes(garment, after, sleeve=torso, cut=np.ones((20, 20), bool)) == 10
    image = np.full((20, 20, 3), 100, np.uint8)
    image[6, 6:9] = 2
    assert dark_pixels(image, garment) == 3


def test_bare_shoulders_and_a_sleeve_left_behind_are_counted():
    px = np.zeros((33, 2), np.float32)
    px[11], px[12], px[23], px[24] = (200, 100), (100, 100), (180, 220), (120, 220)
    px[13], px[14] = (260, 100), (40, 100)  # arms straight out
    person = np.zeros((300, 300), bool)
    person[80:220, 40:260] = True
    shirt = np.zeros_like(person)
    shirt[90:220, 90:210] = True  # starts 10 px under the top of the body, no sleeves
    assert 40 < shoulder_bare(shirt, person, px) < 60
    assert shoulder_bare(person, person, px) == 0
    assert sleeve_on_arm(shirt, px, 0.6) < 40
    assert sleeve_on_arm(person, px, 0.6) == 100
