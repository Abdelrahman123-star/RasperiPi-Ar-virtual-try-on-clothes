"""Live measuring from the camera, and the background refit of the clothes."""

import math
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_tshirt import render_pair
from test_outline_measure import FOCAL, person
from tryon.body import LEFT_HIP, LEFT_SHOULDER
from tryon.depth_body import DEPTH_TO_WIDTH
from tryon.fit_watch import LiveBodyMeasure, OutfitRefitter
from tryon.garments import default_body_profile
from tryon.reconstruct.gltf_io import read_halo_glb
from tryon.reconstruct.pipeline import reconstruct_tshirt
from tryon.reconstruct.tshirt import FITTED_MAX_EASE_M, TeeParams, wrap_tee


@pytest.fixture(scope="module")
def shirt_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shirt")
    inp = tmp / "in"
    inp.mkdir()
    for name, rgb in zip(("front.png", "back.png"), render_pair(), strict=True):
        Image.fromarray(rgb).save(inp / name)
    return reconstruct_tshirt(inp, item_id="t", out_root=tmp / "w", preview=False).out_dir


def chest_hidden(state):
    """Arms resting against the chest: the outline runs from the chest to the picture edge, no clean edge."""
    mask = state.mask.copy()
    mh, mw = mask.shape
    sy = mh / state.frame_size_px[1]
    sh, hip = state.image_joints_px[LEFT_SHOULDER, 1], state.image_joints_px[LEFT_HIP, 1]
    row = int((sh + 0.30 * (hip - sh)) * sy)
    mask[row - 4 : row + 5, :] = 255
    return replace(state, mask=mask)


def feed(live, states, start_t=0.0):
    for i, s in enumerate(states):
        live.update(replace(s, t=start_t + i * 0.1), None, FOCAL)
    return start_t + len(states) * 0.1


def test_a_size_hidden_at_first_is_filled_in_once_it_is_seen():
    live = LiveBodyMeasure(min_samples=10)
    profile = replace(default_body_profile(), waist_half_width_m=0.15, hip_half_width_m=0.18)
    t = feed(live, [chest_hidden(person())] * 20)
    assert live.samples("chest_half_width_m") == 0
    assert live.samples("waist_half_width_m") == 20
    feed(live, [person(chest=0.17)] * 12, t)
    refined, notes = live.refined(profile, side_depth_known=False)
    assert abs(refined.chest_half_width_m - 0.17) <= 0.015
    assert math.isclose(refined.chest_half_depth_m, DEPTH_TO_WIDTH * refined.chest_half_width_m)
    assert any(n.startswith("chest ") and "rule of thumb" in n for n in notes), notes


def test_sizes_that_agree_with_the_clothes_change_nothing():
    live = LiveBodyMeasure(min_samples=10)
    feed(live, [person()] * 15)
    first, _ = live.refined(default_body_profile(), side_depth_known=False)
    assert live.refined(first, side_depth_known=False) is None


def test_side_view_depth_is_kept():
    live = LiveBodyMeasure(min_samples=10)
    feed(live, [person(chest=0.19)] * 15)
    base = replace(default_body_profile(), chest_half_width_m=0.15, chest_half_depth_m=0.12)
    refined, _ = live.refined(base, side_depth_known=True)
    assert refined.chest_half_depth_m == 0.12


def test_turned_or_unsure_frames_are_not_measured():
    live = LiveBodyMeasure(min_samples=10)
    s = person()
    feed(live, [replace(s, yaw=math.radians(40))] * 10)
    feed(live, [replace(s, tracking_confidence=0.5)] * 10, 2.0)
    feed(live, [replace(s, facing_front=False)] * 10, 4.0)
    assert live.samples("waist_half_width_m") == 0
    feed(live, [replace(s, yaw=2 * math.pi)] * 3, 6.0)  # after one full turn: facing the mirror
    assert live.samples("waist_half_width_m") == 3


def test_at_most_ten_readings_a_second():
    live = LiveBodyMeasure(every_s=0.1)
    s = person()
    for i in range(60):  # one second of 60 FPS render frames
        live.update(replace(s, t=i / 60.0), None, FOCAL)
    assert live.samples("waist_half_width_m") == 10


def test_reset_forgets_the_last_person():
    live = LiveBodyMeasure(min_samples=5)
    feed(live, [person()] * 10)
    live.reset()
    assert live.refined(default_body_profile(), side_depth_known=False) is None


def test_refitter_builds_on_a_worker_thread(shirt_dir):
    base = default_body_profile()
    new = replace(base, chest_half_width_m=0.18)
    refitter = OutfitRefitter()
    assert refitter.start("outfit", [shirt_dir], base, new, groomed=True)
    if refitter.busy:  # a second rebuild is refused while one runs
        assert not refitter.start("other", [shirt_dir], base, new, groomed=True)
    refitter._thread.join(timeout=30)
    key, layered, got_base, got_new = refitter.poll()
    assert key == "outfit" and got_base is base and got_new is new
    assert len(layered) == 1 and np.isfinite(layered[0][0].positions).all()
    assert refitter.poll() is None  # handed over once


def test_fitted_shirt_stays_close_to_a_slim_body(shirt_dir):
    """A slim wearer: the photographed shirt is looser than the fitted limit allows."""
    g = read_halo_glb(shirt_dir / "garment.glb")
    n = int(g.extras["n_outer"])
    params = TeeParams.from_dict(g.extras["tee_params"])
    slim = replace(
        default_body_profile(), chest_half_width_m=0.13, waist_half_width_m=0.12, hip_half_width_m=0.14
    )
    xy, side = g.panel[:n, :2].astype(np.float64), g.panel[:n, 2].astype(np.float64)
    loose = wrap_tee(xy, side, params, slim)
    fitted = wrap_tee(xy, side, params, slim, FITTED_MAX_EASE_M["tshirt"])
    assert loose.chest_ease_m > FITTED_MAX_EASE_M["tshirt"]  # the test shirt really is loose on this body
    assert fitted.chest_ease_m <= FITTED_MAX_EASE_M["tshirt"] + 1e-6


def test_refit_keeps_the_textures_already_on_the_gpu(shirt_dir):
    from tryon.garments.halo_loader import load_halo_garment
    from tryon.render.renderer import ModernGLRenderer, RenderConfig

    base = default_body_profile()
    r = ModernGLRenderer(RenderConfig(width=64, height=64, vsync=False, visible=False))
    try:
        mesh, tex = load_halo_garment(shirt_dir, base)
        r.set_garments([(mesh, tex.dominant_color, tex)], base)
        first = r._garment_pass._items[0].tex
        wider = replace(base, chest_half_width_m=0.19)
        mesh2, tex2 = load_halo_garment(shirt_dir, wider)  # a fresh load, as the refit thread does
        r.set_garments([(mesh2, tex2.dominant_color, tex2)], wider, keep_textures=True)
        assert r._garment_pass._items[0].tex is first
        r.set_garments([(mesh2, tex2.dominant_color, tex2)], wider)  # any other change: uploaded again
        assert r._garment_pass._items[0].tex is not first
    finally:
        r.close()


def test_frames_with_an_arm_against_the_chest_do_not_widen_it():
    """40 % of frames read 3.5 cm too wide per side (arm merged into the outline): still the real chest."""
    live = LiveBodyMeasure(min_samples=10)
    frames = [person(chest=0.15)] * 30 + [person(chest=0.185)] * 20
    feed(live, frames[::2] + frames[1::2])  # mixed in time
    refined, _ = live.refined(default_body_profile(), side_depth_known=False)
    assert abs(refined.chest_half_width_m - 0.15) <= 0.01


def test_the_clothes_change_size_at_most_every_five_seconds():
    live = LiveBodyMeasure(min_samples=10)
    t = feed(live, [person(chest=0.15)] * 15)
    first, _ = live.refined(default_body_profile(), side_depth_known=False)
    t = feed(live, [person(chest=0.20)] * 30, t)  # 3 s later the reading has moved a lot
    assert live.refined(first, side_depth_known=False) is None
    feed(live, [person(chest=0.20)] * 100, t)  # 10 s on: allowed again
    assert live.refined(first, side_depth_known=False) is not None


def test_a_new_measurement_keeps_what_was_seen_live():
    live = LiveBodyMeasure(min_samples=10)
    feed(live, [person(chest=0.16)] * 15)
    from_3s = replace(default_body_profile(), waist_half_width_m=0.14)  # chest not readable in the 3 s
    done = live.complete(from_3s)
    assert abs(done.chest_half_width_m - 0.16) <= 0.015
    assert done.waist_half_width_m == 0.14  # what the measurement did read is kept
    assert math.isclose(done.chest_half_depth_m, DEPTH_TO_WIDTH * done.chest_half_width_m)
