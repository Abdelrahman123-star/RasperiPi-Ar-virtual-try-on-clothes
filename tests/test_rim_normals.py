"""Rim triangles join the two shells, so both shells must shade the same way there."""

import numpy as np

from tryon.garments.halo_loader import _rim_normals


def test_inner_vertices_take_the_outer_direction():
    outer = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], np.float32)
    got = _rim_normals(np.concatenate([outer, -outer]), 2)
    assert np.array_equal(got[2:], got[:2]) and np.array_equal(got[:2], outer)
