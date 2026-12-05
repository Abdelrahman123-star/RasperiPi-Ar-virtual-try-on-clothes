"""Measure live garment-to-body fit against MediaPipe's person segmentation mask (nothing saved).

Example:
    python scripts/evaluate_fit.py --seconds 12

Metrics reported (all computed in memory, zero frames written to disk):
- Torso overlap % : fraction of upper-body person mask covered by the rendered t-shirt.
- Spill %         : fraction of rendered t-shirt pixels falling OUTSIDE the person mask.
- Shoulder err px : mean horizontal pixel distance between shirt shoulder edge and body edge.
- Static jitter px: frame-to-frame std of shirt centroid (pixels).
- Pose FPS / Render FPS / inference p50 & p95 ms.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.body import (  # noqa: E402
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyProfile,
    BodyState,
    create_body_model,
)
from tryon.camera import FrameSource  # noqa: E402
from tryon.config import load_config  # noqa: E402
from tryon.garments import default_body_profile, load_or_generate_garment  # noqa: E402
from tryon.platform import machine_name  # noqa: E402
from tryon.pose import create_pose_tracker  # noqa: E402
from tryon.render import create_renderer  # noqa: E402


def compute_fit_metrics(
    garment_mask: np.ndarray,
    person_mask: np.ndarray,
    state: BodyState,
) -> dict[str, float]:
    """Compare boolean `garment_mask` (H, W) against uint8 `person_mask` (H, W)."""
    h, w = garment_mask.shape
    if person_mask.shape != (h, w):
        pm = cv2.resize(person_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        pm = person_mask
    person = pm > 127
    garment = garment_mask.astype(bool)

    g_area = int(garment.sum())
    if g_area == 0:
        return {"overlap_pct": 0.0, "spill_pct": 100.0, "shoulder_err_px": float("nan"), "cx": 0.0, "cy": 0.0}

    # Restrict person torso region to y between slightly above shoulders and hip level.
    sh_y = 0.5 * (
        float(state.image_joints_px[LEFT_SHOULDER, 1]) + float(state.image_joints_px[RIGHT_SHOULDER, 1])
    )
    hip_y = 0.5 * (float(state.image_joints_px[LEFT_HIP, 1]) + float(state.image_joints_px[RIGHT_HIP, 1]))
    y0 = max(0, int(sh_y - 0.05 * h))
    y1 = min(h, int(max(hip_y, sh_y + 0.35 * h)))

    torso_person = np.zeros_like(person)
    torso_person[y0:y1, :] = person[y0:y1, :]
    tp_area = max(int(torso_person.sum()), 1)

    overlap_pct = 100.0 * float((garment & torso_person).sum()) / tp_area
    spill_pct = 100.0 * float((garment & ~person).sum()) / g_area

    # Horizontal edge error at shoulder height.
    row = int(np.clip(sh_y + 0.04 * h, 0, h - 1))
    g_cols = np.flatnonzero(garment[row])
    p_cols = np.flatnonzero(person[row])
    if len(g_cols) > 4 and len(p_cols) > 4:
        err_l = abs(int(g_cols[0]) - int(p_cols[0]))
        err_r = abs(int(g_cols[-1]) - int(p_cols[-1]))
        sh_err = 0.5 * (err_l + err_r)
    else:
        sh_err = float("nan")

    ys, xs = np.nonzero(garment)
    return {
        "overlap_pct": overlap_pct,
        "spill_pct": spill_pct,
        "shoulder_err_px": sh_err,
        "cx": float(xs.mean()),
        "cy": float(ys.mean()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure live garment fit against person mask (nothing saved)")
    ap.add_argument("--profile", default="laptop")
    ap.add_argument("--source", default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    cam = cfg["camera"]
    src_val = args.source if args.source is not None else cam["source"]
    src_parsed: int | str = int(src_val) if isinstance(src_val, str) and src_val.isdigit() else src_val

    profile_path = ROOT / cfg["calibration"]["profile_path"]
    profile = BodyProfile.load(profile_path) or default_body_profile()

    frame_source = FrameSource(
        src_parsed, int(cam["width"]), int(cam["height"]), int(cam["fps"]), bool(cam["mirror"])
    )
    tracker = create_pose_tracker(cfg)
    body = create_body_model(cfg, profile=profile)
    renderer = create_renderer(cfg, visible=False, vsync_override=False)

    t_spec, tshirt = load_or_generate_garment("tshirt", profile)
    renderer.set_garments([(tshirt, (0.95, 0.10, 0.95))], profile)
    renderer.view_mode = "garments"

    w, h = int(cfg["render"]["width"]), int(cfg["render"]["height"])
    black_bg = np.zeros((h, w, 3), dtype=np.uint8)

    overlaps, spills, sh_errs, centers_x, centers_y, infer_ms = [], [], [], [], [], []
    facing_flags: list[bool] = []
    dropouts = 0
    seen_first = False
    frame_source.start()
    t0 = time.perf_counter()
    fid = 0
    try:
        while True:
            now = time.perf_counter() - t0
            if now >= args.warmup + args.seconds:
                break
            item = frame_source.read()
            if item is None:
                time.sleep(0.002)
                continue
            _, bgr = item
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ti = time.perf_counter()
            pose = tracker.process(rgb, int(now * 1000.0))
            dt_ms = (time.perf_counter() - ti) * 1000.0
            state = body.update(pose, bgr.shape[1], bgr.shape[0], now)
            if now < args.warmup:
                continue
            if state is None or state.mask is None:
                if seen_first:
                    dropouts += 1
                continue
            seen_first = True
            facing_flags.append(state.facing_front)

            fid += 1
            renderer.render_frame(fid, black_bg, state, swap_buffers=False)
            rendered = renderer.read_framebuffer_rgb()
            garment_mask = np.any(rendered > 20, axis=2)

            m = compute_fit_metrics(garment_mask, state.mask, state)
            overlaps.append(m["overlap_pct"])
            spills.append(m["spill_pct"])
            if np.isfinite(m["shoulder_err_px"]):
                sh_errs.append(m["shoulder_err_px"])
            centers_x.append(m["cx"])
            centers_y.append(m["cy"])
            infer_ms.append(dt_ms)
    finally:
        frame_source.stop()
        tracker.close()
        renderer.close()

    if not overlaps:
        print("No tracked frames with person mask captured. Stand in view of the webcam and retry.")
        return 1

    step_dists = [
        math.hypot(centers_x[i] - centers_x[i - 1], centers_y[i] - centers_y[i - 1])
        for i in range(1, len(centers_x))
    ]
    jitter = statistics.fmean(step_dists) if step_dists else 0.0
    p95_jitter = sorted(step_dists)[int(0.95 * (len(step_dists) - 1))] if step_dists else 0.0
    facing_flips = sum(1 for i in range(1, len(facing_flags)) if facing_flags[i] != facing_flags[i - 1])
    ms_s = sorted(infer_ms)
    p95 = ms_s[int(0.95 * (len(ms_s) - 1))]
    print(f"Machine          : {machine_name()}")
    print(f"Frames evaluated : {len(overlaps)} (dropouts={dropouts}, facing_flips={facing_flips})")
    print(f"Torso overlap    : {statistics.fmean(overlaps):.1f}% (higher = better coverage)")
    print(f"Spill outside    : {statistics.fmean(spills):.1f}% (lower = less oversized/shifted)")
    if sh_errs:
        print(f"Shoulder err     : {statistics.fmean(sh_errs):.1f} px (lower = tighter shoulder fit)")
    print(f"Frame jitter     : mean {jitter:.2f} px | p95 {p95_jitter:.2f} px")
    print(f"Pose inference   : p50 {statistics.median(infer_ms):.1f} ms | p95 {p95:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
