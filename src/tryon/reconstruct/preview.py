"""preview.png: the generated garment rendered by the real AR engine (offscreen), 4 body angles.

It goes through load_halo_garment + ModernGLRenderer exactly like the live mirror, so a good
preview means the GLB, weights, UVs and texture all work in the runtime (not just in a viewer).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from tryon.body import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER, BodyProfile, BodyState
from tryon.garments.halo_loader import layer_outfit, load_halo_garment
from tryon.garments.skeleton import build_bind_joints, default_body_profile
from tryon.pose import NUM_LANDMARKS

VIEWS = ((0.0, "front"), (40.0, "turn 40"), (90.0, "side"), (180.0, "back"))


def body_state(
    profile: BodyProfile, yaw_deg: float, depth_m: float = 1.6, arm_deg: float = 17.5
) -> BodyState:
    joints = build_bind_joints(profile, arm_angle_deg=arm_deg)
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    joints = (joints @ rot.T).astype(np.float32)
    hip = 0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP])
    sh = 0.5 * (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER])
    return BodyState(
        t=0.0,
        joints=joints,
        visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
        yaw=a,
        facing_front=abs(yaw_deg) < 105.0,
        root_screen_px=(320.0, 300.0),
        depth_m=depth_m,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=hip,
        shoulder_center=sh,
        neck=sh,
        spine=0.5 * (hip + sh),
        tracking_confidence=1.0,
    )


def render_preview(
    item_dir: Path | list[Path],
    out_path: Path,
    profile: BodyProfile | None = None,
    size: tuple[int, int] = (640, 720),
    groomed: bool = True,
) -> None:
    """Four views of one generated item, or of an outfit when given several item folders."""
    from tryon.render.renderer import ModernGLRenderer, RenderConfig  # GL import only when rendering

    profile = profile or default_body_profile()
    dirs = item_dir if isinstance(item_dir, list) else [item_dir]
    loaded = [load_halo_garment(d, profile, allow_invalid=True, groomed=groomed) for d in dirs]
    loaded = list(zip(layer_outfit([m for m, _ in loaded]), [t for _, t in loaded], strict=True))
    w, h = size
    bg = np.full((h, w, 3), 205, dtype=np.uint8)
    r = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    # The live mirror hides garment parts behind the user's real arms with depth-only capsules;
    # with no person in the preview those would cut holes, so they are off for this render only.
    r.occluders_enabled = False
    tiles = []
    try:
        r.set_garments([(m, t.dominant_color, t) for m, t in loaded], profile)
        for i, (yaw, _label) in enumerate(VIEWS):
            r.render_frame(i, bg, body_state(profile, yaw), swap_buffers=False)
            tiles.append(r.read_framebuffer_rgb().copy())
    finally:
        r.close()
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out_path)
