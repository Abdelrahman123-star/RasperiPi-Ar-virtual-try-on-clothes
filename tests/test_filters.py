import numpy as np

from tryon.filters import OneEuroFilter


def test_first_sample_passthrough():
    f = OneEuroFilter()
    out = f(np.array([1.0, 2.0, 3.0]), 0.0)
    assert np.allclose(out, [1.0, 2.0, 3.0])


def test_noise_is_reduced_on_static_signal():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    raw, filt = [], []
    for i in range(300):
        x = np.array([0.5]) + rng.normal(0, 0.02, 1)
        raw.append(x[0])
        filt.append(f(x, i / 30.0)[0])
    assert np.std(filt[60:]) < 0.5 * np.std(raw[60:])


def test_tracks_fast_motion_with_beta():
    slow = OneEuroFilter(min_cutoff=0.5, beta=0.0)
    fast = OneEuroFilter(min_cutoff=0.5, beta=5.0)
    for i in range(60):
        t = i / 30.0
        x = np.array([t * 2.0])  # ramp
        a, b = slow(x, t), fast(x, t)
    assert abs(b[0] - x[0]) < abs(a[0] - x[0])


def test_shape_preserved():
    f = OneEuroFilter()
    x = np.zeros((33, 3))
    assert f(x, 0.0).shape == (33, 3)
    assert f(x + 0.1, 0.033).shape == (33, 3)
