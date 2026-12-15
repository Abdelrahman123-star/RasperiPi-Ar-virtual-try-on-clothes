"""Render a generated HALO garment through the real AR engine in controlled poses + measure cost.

    python scripts/evaluate_halo_garment.py data/wardrobe/<item_id>

Writes <item>/eval_poses.png and <item>/eval.json (both stay in the gitignored item folder).
Poses: A-pose, arms down, arms raised, bent elbow, turns 45/80/180 deg; with occluders ON (as in the
live mirror) so arm capsules hide the garment behind the arms exactly like the AR window.
This is a controlled engine test, not a substitute for a standing webcam session.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST  # noqa: E402
from tryon.garments.halo_loader import load_halo_garment  # noqa: E402
from tryon.garments.skeleton import default_body_profile  # noqa: E402
from tryon.reconstruct.preview import body_state  # noqa: E402
from tryon.render.renderer import ModernGLRenderer, RenderConfig  # noqa: E402

POSES = (
    ("A-pose", 0.0, 17.5, False),
    ("arms down", 0.0, 6.0, False),
    ("arms raised 60", 0.0, 60.0, False),
    ("left elbow 90", 0.0, 17.5, True),
    ("turn 45", 45.0, 17.5, False),
    ("turn -80", -80.0, 17.5, False),
    ("back 180", 180.0, 17.5, False),
)


def _bend_left_elbow(state, yaw_deg: float):  # noqa: ANN001, ANN202
    j = state.joints.copy()
    upper = j[LEFT_ELBOW] - j[LEFT_SHOULDER]
    fore_len = float(np.linalg.norm(j[LEFT_WRIST] - j[LEFT_ELBOW]))
    a = math.radians(yaw_deg)
    fwd = np.array([math.sin(a), 0.0, math.cos(a)], np.float32)  # towards the camera
    d = 0.5 * upper / max(float(np.linalg.norm(upper)), 1e-6) + fwd
    j[LEFT_WRIST] = j[LEFT_ELBOW] + fore_len * d / float(np.linalg.norm(d))
    return replace(state, joints=j)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("item_dir", type=Path)
    ap.add_argument("--frames", type=int, default=300, help="frames for the render-cost measurement")
    args = ap.parse_args()
    profile = default_body_profile()

    t0 = time.perf_counter()
    mesh, tex = load_halo_garment(args.item_dir, profile)
    load_ms = (time.perf_counter() - t0) * 1000.0
    other = replace(profile, shoulder_width_m=0.42, torso_length_m=0.54, upper_arm_m=0.30)
    t0 = time.perf_counter()
    load_halo_garment(args.item_dir, other)
    refit_ms = (time.perf_counter() - t0) * 1000.0

    w, h = 480, 600
    bg = np.full((h, w, 3), 190, np.uint8)
    r = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    tiles = []
    try:
        r.set_garments([(mesh, tex.dominant_color, tex)], profile)
        for i, (_name, yaw, arm, bend) in enumerate(POSES):
            st = body_state(profile, yaw, depth_m=1.5, arm_deg=arm)
            if bend:
                st = _bend_left_elbow(st, yaw)
            r.render_frame(i, bg, st, swap_buffers=False)
            tiles.append(r.read_framebuffer_rgb()[60:540, 40:440])
        # render cost: full frame incl. skin matrices + draw, synchronized by a framebuffer read
        st = body_state(profile, 30.0, depth_m=1.5)
        r.render_frame(0, bg, st, swap_buffers=False)
        r.read_framebuffer_rgb()
        times = []
        for k in range(args.frames):
            t1 = time.perf_counter()
            r.render_frame(k, bg, st, swap_buffers=False)
            r._ctx.finish()  # noqa: SLF001 - measurement only: wait for the GPU
            times.append((time.perf_counter() - t1) * 1000.0)
        r.set_garments([], profile)
        empty = []
        for k in range(args.frames):
            t1 = time.perf_counter()
            r.render_frame(k, bg, st, swap_buffers=False)
            r._ctx.finish()  # noqa: SLF001
            empty.append((time.perf_counter() - t1) * 1000.0)
    finally:
        r.close()

    Image.fromarray(np.concatenate(tiles, axis=1)).save(args.item_dir / "eval_poses.png")
    res = {
        "poses": [p[0] for p in POSES],
        "vertices": mesh.vertex_count,
        "triangles": mesh.triangle_count,
        "texture": list(tex.rgb.shape),
        "load_ms_same_profile": round(load_ms, 1),
        "load_ms_refit_other_profile": round(refit_ms, 1),
        "frame_ms_p50_with_garment": round(float(np.percentile(times, 50)), 2),
        "frame_ms_p95_with_garment": round(float(np.percentile(times, 95)), 2),
        "frame_ms_p50_no_garment": round(float(np.percentile(empty, 50)), 2),
        "gpu_note": "laptop GPU; Raspberry Pi 5 not measured",
    }
    (args.item_dir / "eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
