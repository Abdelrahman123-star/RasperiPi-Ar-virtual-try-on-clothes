"""Body measurements from depth, checked against a simulated body whose true sizes are known."""

import math

import numpy as np
import pytest

from tryon.body import LEFT_HIP, LEFT_SHOULDER, MOUTH_LEFT, MOUTH_RIGHT, NOSE, RIGHT_HIP, RIGHT_SHOULDER
from tryon.depth_body import SensorDistance, SideDepth, measure_body, side_half_depth_m, torso_depth_m

FRAME, DEPTH_SIZE, FOCAL = (640, 480), (240, 320), 532.6


def simulate(distance, half_width, half_depth, neck_width, noise_m=0.005, seed=0):
    """A torso with an elliptic front surface and a round neck, as the sensor would see them."""
    rng = np.random.default_rng(seed)
    h, w = DEPTH_SIZE
    f = FOCAL * w / FRAME[0]
    columns = np.arange(w) - w / 2
    depth = np.zeros((h, w))

    def add(rows, a, b, front):
        z = np.full(w, front)
        for _ in range(6):  # where each pixel's ray meets the ellipse
            x = columns * z / f
            inside = np.abs(x) <= a
            z = front + b * (1 - np.sqrt(1 - np.clip(x / a, -1, 1) ** 2))
        x = columns * z / f
        inside = np.abs(x) <= a
        for row in rows:
            depth[row, inside] = z[inside]

    def row_of(height_m):
        return int(h / 2 - height_m * f / distance)

    add(range(row_of(0.20), row_of(-0.40)), half_width, half_depth, distance)
    add(range(row_of(0.33), row_of(0.20)), neck_width / 2, neck_width / 2, distance + 0.04)
    depth[depth > 0] += rng.normal(0, noise_m, int((depth > 0).sum()))

    px = np.zeros((33, 2), np.float32)

    def place(i, x_m, height_m, z=distance):
        px[i] = (FRAME[0] / 2 + x_m * FOCAL / z, FRAME[1] / 2 - height_m * FOCAL / z)

    place(LEFT_SHOULDER, 0.16, 0.17)
    place(RIGHT_SHOULDER, -0.16, 0.17)
    place(LEFT_HIP, 0.09, -0.30)
    place(RIGHT_HIP, -0.09, -0.30)
    place(NOSE, 0.0, 0.34)
    place(MOUTH_LEFT, 0.02, 0.31)
    place(MOUTH_RIGHT, -0.02, 0.31)
    visibility = np.zeros(33, np.float32)
    visibility[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, NOSE, MOUTH_LEFT, MOUTH_RIGHT]] = 1
    return (depth * 1000).astype(np.uint16), px, visibility


@pytest.mark.parametrize(
    "distance, half_width, half_depth, neck",
    [(2.0, 0.18, 0.11, 0.11), (1.5, 0.15, 0.09, 0.10), (2.6, 0.22, 0.13, 0.13)],
)
def test_measurements_match_the_true_body(distance, half_width, half_depth, neck):
    got = measure_body(*simulate(distance, half_width, half_depth, neck), FRAME, FOCAL)
    assert got["chest_half_width_m"] == pytest.approx(half_width, abs=0.015)  # 3 cm across
    assert got["waist_half_width_m"] == pytest.approx(half_width, abs=0.015)
    assert got["neck_width_m"] == pytest.approx(neck, abs=0.02)
    assert got["chest_half_depth_m"] == pytest.approx(half_depth, abs=0.03)


def test_distance_ignores_an_arm_in_front():
    depth, px, vis = simulate(2.0, 0.18, 0.11, 0.11)
    depth[125:135, 120:200] = 1750
    assert torso_depth_m(depth, px, vis, FRAME[0]) == pytest.approx(2.03, abs=0.04)


def test_nothing_is_claimed_without_data():
    depth, px, vis = simulate(2.0, 0.18, 0.11, 0.11)
    assert all(math.isnan(v) for v in measure_body(depth * 0, px, vis, FRAME, FOCAL).values())
    vis[[LEFT_HIP, RIGHT_HIP]] = 0.1
    got = measure_body(depth, px, vis, FRAME, FOCAL)
    assert math.isnan(got["chest_half_width_m"]) and not math.isnan(got["neck_width_m"])


def test_clothes_are_placed_at_the_middle_of_the_body():
    place = SensorDistance(tau_s=0.2)
    assert place.update(None, 0.1, 0.0) == 0.0
    assert place.update(2.0, 0.1, 0.0) == pytest.approx(2.09)
    assert 2.09 < place.update(2.1, 0.1, 0.1) < 2.19  # follows smoothly
    assert place.update(None, 0.1, 0.2) > 2.09  # a missed reading keeps the last distance


def test_chest_depth_is_read_only_from_a_side_view():
    depth, px, vis = simulate(2.0, 0.12, 0.09, 0.11)  # a torso as wide as this body is deep, side-on
    assert math.isnan(side_half_depth_m(depth, px, vis, FRAME, FOCAL))  # shoulders wide: facing us
    px[[LEFT_SHOULDER, LEFT_HIP], 0] = 332
    px[[RIGHT_SHOULDER, RIGHT_HIP], 0] = 308
    assert side_half_depth_m(depth, px, vis, FRAME, FOCAL) == pytest.approx(0.12, abs=0.015)


def test_the_side_reading_is_reported_once():
    side = SideDepth(samples=3)
    assert [side.update(v) for v in (0.12, math.nan, 0.13, 0.11, 0.2)] == [None, None, None, 0.12, None]
