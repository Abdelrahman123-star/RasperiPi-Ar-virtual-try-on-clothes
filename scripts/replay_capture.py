"""Redraw saved snapshots (key S in the mirror) with the current code and print fit scores.

python scripts/replay_capture.py                 # every snapshot in data/captures/
python scripts/replay_capture.py one.npz --out pictures/
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tryon.body import LEFT_HIP, LEFT_SHOULDER, NOSE, RIGHT_HIP, RIGHT_SHOULDER, compute_focal_px
from tryon.capture import CAPTURES_DIR, Capture, load_capture
from tryon.depth_body import DEPTH_TO_WIDTH, measure_body, side_half_depth_m
from tryon.fit_scores import coverage, dark_pixels, holes, shoulder_bare, sleeve_on_arm, spill
from tryon.garments.halo_loader import load_halo_garment
from tryon.reconstruct.pipeline import WARDROBE_DIR
from tryon.render.occlusion import arm_front_mask
from tryon.render.renderer import ModernGLRenderer, RenderConfig

KINECT_FOV = 62.0  # config/kinect.yaml; used for old snapshots that have depth
WEBCAM_FOV = 70.0  # config/default.yaml; used for old snapshots without depth


def snapshot_fov(cap: Capture, override: float | None) -> float:
    """The camera field of view the snapshot was taken with."""
    if override is not None:
        return override
    if cap.fov_horizontal_deg is not None:
        return cap.fov_horizontal_deg
    return KINECT_FOV if cap.depth_mm is not None else WEBCAM_FOV


def draw(renderer: ModernGLRenderer, cap: Capture, front: np.ndarray | None) -> np.ndarray:
    renderer.set_front_mask(front)
    renderer.reset_motion()  # no sway, so the same snapshot always gives the same picture
    renderer.render_frame(1, cap.frame_bgr, replace(cap.state, t=0.0), swap_buffers=False)
    return cv2.cvtColor(renderer.read_framebuffer_rgb(), cv2.COLOR_RGB2BGR)


def score(renderer: ModernGLRenderer, cap: Capture, fov: float) -> tuple[dict[str, float], np.ndarray]:
    h, w = cap.frame_bgr.shape[:2]
    if cap.depth_mm is not None:
        # sizes the snapshot's profile did not have yet are read from the snapshot itself
        found = measure_body(
            cap.depth_mm, cap.state.image_joints_px, cap.state.visibility, (w, h), compute_focal_px(w, fov)
        )
        missing = {k: v for k, v in found.items() if getattr(cap.profile, k) == 0 and np.isfinite(v)}
        profile = replace(cap.profile, **missing)
        if profile.chest_half_width_m > 0:  # chest depth as the mirror now takes it
            joints_px, seen = cap.state.image_joints_px, cap.state.visibility
            side = side_half_depth_m(cap.depth_mm, joints_px, seen, (w, h), compute_focal_px(w, fov))
            depth = side if np.isfinite(side) else DEPTH_TO_WIDTH * profile.chest_half_width_m
            profile = replace(profile, chest_half_depth_m=depth)
        cap = replace(cap, profile=profile)
    garments = []
    for name in cap.garments:
        mesh, tex = load_halo_garment(WARDROBE_DIR / name, cap.profile, allow_invalid=True)
        garments.append((mesh, tex.dominant_color, tex))
    renderer.set_garments(garments, cap.profile)

    front = None
    if cap.depth_mm is not None:
        front = arm_front_mask(
            cap.depth_mm,
            cap.state.image_joints_px,
            cap.state.visibility,
            (w, h),
            compute_focal_px(w, fov),
            renderer.sleeve_end,
            cap.profile.chest_half_depth_m,
            cap.state.joints,
        )
    plain = cap.frame_bgr
    whole = draw(renderer, cap, None)
    shown = draw(renderer, cap, front)

    def garment_of(image: np.ndarray) -> np.ndarray:
        return np.abs(image.astype(int) - plain.astype(int)).max(axis=2) > 10

    px = cap.state.image_joints_px
    torso = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(
        torso, cv2.convexHull(px[[LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_HIP, LEFT_HIP]].astype(np.int32)), 1
    )
    cut = np.zeros((h, w), bool) if front is None else cv2.resize(front, (w, h)) > 127
    person = cv2.resize(cap.state.mask, (w, h)) > 127 if cap.state.mask is not None else np.ones((h, w), bool)
    sleeve = np.zeros((h, w), np.uint8)
    for shoulder, elbow in ((11, 13), (12, 14)):
        thick = max(int(0.04 * w), 3)
        arm = px[elbow] - px[shoulder]
        # the line's round end sticks out half its width, so stop that far above the cuff
        end = max(min(renderer.sleeve_end, 1.0) - (thick / 2 + 2) / max(float(np.linalg.norm(arm)), 1.0), 0.0)
        cv2.line(sleeve, px[shoulder].astype(int), (px[shoulder] + end * arm).astype(int), 1, thick)
    neck_y = int(max(px[LEFT_SHOULDER, 1], px[RIGHT_SHOULDER, 1]))
    collar = np.zeros((h, w), bool)
    xs = sorted((int(px[LEFT_SHOULDER, 0]), int(px[RIGHT_SHOULDER, 0])))
    collar[max(int(px[NOSE, 1]), 0) : max(neck_y, 0), max(xs[0], 0) : max(xs[1], 0)] = True

    worn = garment_of(shown)
    scores = {
        "coverage_%": 100 * coverage(worn, torso > 0, cut),
        "spill_%": 100 * spill(worn, person),
        "holes_px": holes(garment_of(whole), worn, sleeve > 0, cut),
        "collar_dark_px": dark_pixels(shown, collar & worn),
        "shoulder_bare_%": shoulder_bare(worn, person, px),
        "sleeve_on_arm_%": sleeve_on_arm(worn | cut, px, renderer.sleeve_end),
    }
    return scores, shown


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, help="also write the redrawn pictures into this folder")
    ap.add_argument("--fov", type=float, help="camera field of view (deg) for snapshots that did not save it")
    args = ap.parse_args()
    files = args.files or sorted(CAPTURES_DIR.glob("*.npz"))
    if not files:
        print(f"No snapshots. Run the mirror and press S (saved to {CAPTURES_DIR}).")
        return 1
    for path in files:
        # a new renderer each time: it keeps the camera picture and lighting from frame to frame
        cap = load_capture(path)
        fov = snapshot_fov(cap, args.fov)
        h, w = cap.frame_bgr.shape[:2]
        renderer = ModernGLRenderer(
            RenderConfig(width=w, height=h, vsync=False, visible=False, fov_horizontal_deg=fov)
        )
        try:
            scores, image = score(renderer, cap, fov)
        finally:
            renderer.close()
        print(path.name, f"fov={fov:.0f}", "  ".join(f"{k}={v:.1f}" for k, v in scores.items()))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out / f"{path.stem}.png"), image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
