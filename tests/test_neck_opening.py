"""The neck hole must not show the inside of the back or its label."""

from types import SimpleNamespace

import numpy as np

from tryon.garments.halo_loader import _visible_triangles
from tryon.reconstruct.panels import MIN_FRONT_DROP, front_neckline_y


def test_front_neck_cut_is_a_deep_rounded_u():
    # a detected edge that is too high (the label inside the back) must not set the depth
    lm = SimpleNamespace(hps_left=(100.0, 50.0), hps_right=(300.0, 50.0), front_neck_y=80.0)
    y = front_neckline_y(lm, np.array([100.0, 120.0, 200.0, 300.0]))
    drop = MIN_FRONT_DROP * 200.0
    assert np.allclose(y[[0, 3]], 50.0) and np.isclose(y[2], 50.0 + drop)
    assert y[1] - 50.0 > 0.55 * drop  # round, not a V


def test_inner_shell_is_not_drawn():
    outer, inner, rim = (0, 1, 2), (5, 4, 3), (0, 4, 1)
    kept = _visible_triangles(np.array([outer, inner, rim]), n_outer=3)
    assert kept.reshape(-1, 3).tolist() == [list(outer), list(rim)]
