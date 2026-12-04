"""Benchmark ModernGLRenderer speed (video upload + depth-only occluders + 3D debug capsules).

Examples:
    python scripts/benchmark_render.py --seconds 5 --no-vsync
    python scripts/benchmark_render.py --seconds 5 --vsync

Reports render FPS and p50/p95 frame time (ms). Paste results into docs/PROGRESS.md (with machine name).
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.body import (  # noqa: E402
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyState,
)
from tryon.config import load_config  # noqa: E402
from tryon.garments import default_body_profile, load_or_generate_garment  # noqa: E402
from tryon.platform import machine_name  # noqa: E402
from tryon.pose import NUM_LANDMARKS  # noqa: E402
from tryon.render import create_renderer  # noqa: E402


def _make_turning_state(t_s: float, width: int, height: int) -> BodyState:
    """Build a synthetic BodyState rotating smoothly +/-60 deg for deterministic render benchmarking."""
    yaw = math.radians(60.0) * math.sin(t_s * 1.5)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)

    base = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    base[NOSE] = [0.0, 0.68, 0.08]
    base[LEFT_SHOULDER] = [0.20, 0.50, 0.0]
    base[RIGHT_SHOULDER] = [-0.20, 0.50, 0.0]
    base[LEFT_ELBOW] = [0.28, 0.22, 0.05]
    base[RIGHT_ELBOW] = [-0.28, 0.22, 0.05]
    base[LEFT_WRIST] = [0.10, 0.30, 0.22]
    base[RIGHT_WRIST] = [-0.30, -0.02, 0.04]
    base[LEFT_HIP] = [0.14, 0.0, 0.0]
    base[RIGHT_HIP] = [-0.14, 0.0, 0.0]
    base[LEFT_KNEE] = [0.14, -0.44, 0.0]
    base[RIGHT_KNEE] = [-0.14, -0.44, 0.0]
    base[LEFT_ANKLE] = [0.14, -0.86, 0.0]
    base[RIGHT_ANKLE] = [-0.14, -0.86, 0.0]

    joints = (base @ rot.T).astype(np.float32)
    hip_c = 0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP])
    sh_c = 0.5 * (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER])
    return BodyState(
        t=t_s,
        joints=joints,
        visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
        yaw=yaw,
        facing_front=True,
        root_screen_px=(width * 0.5, height * 0.55),
        depth_m=2.0,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=hip_c,
        shoulder_center=sh_c,
        neck=sh_c + 0.25 * (joints[NOSE] - sh_c),
        spine=0.5 * (hip_c + sh_c),
        tracking_confidence=1.0,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark ModernGLRenderer frame time and FPS")
    ap.add_argument("--profile", default="laptop")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--vsync", dest="vsync", action="store_true", default=False)
    ap.add_argument("--no-vsync", dest="vsync", action="store_false")
    ap.add_argument("--hidden", action="store_true", help="Run with an invisible offscreen window")
    ap.add_argument(
        "--debug-limbs", action="store_true", help="Benchmark Phase 2 capsules instead of garments"
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.width is not None:
        cfg["render"]["width"] = args.width
    if args.height is not None:
        cfg["render"]["height"] = args.height
    w, h = int(cfg["render"]["width"]), int(cfg["render"]["height"])

    frame = np.full((h, w, 3), 90, dtype=np.uint8)
    renderer = create_renderer(cfg, visible=not args.hidden, vsync_override=args.vsync)
    if args.debug_limbs:
        renderer.view_mode = "limbs"
    else:
        profile = default_body_profile()
        t_spec, tshirt = load_or_generate_garment("tshirt", profile)
        p_spec, pants = load_or_generate_garment("pants", profile)
        renderer.set_garments([(pants, p_spec.default_color), (tshirt, t_spec.default_color)], profile)
        renderer.view_mode = "garments"
    times_ms: list[float] = []
    t_start = time.perf_counter()
    frame_id = 0

    try:
        while not renderer.should_close():
            now = time.perf_counter() - t_start
            if now >= args.warmup + args.seconds:
                break
            state = _make_turning_state(now, w, h)
            frame_id += 1
            t0 = time.perf_counter()
            renderer.render_frame(frame_id, frame, state)
            renderer.poll_events()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if now >= args.warmup:
                times_ms.append(dt_ms)
    finally:
        renderer.close()

    if not times_ms:
        print("No frames measured.")
        return 1
    times_sorted = sorted(times_ms)
    p95 = times_sorted[int(0.95 * (len(times_sorted) - 1))]
    mean_ms = statistics.fmean(times_ms)
    print(f"Machine         : {machine_name()}")
    print(f"Resolution      : {w}x{h} (vsync={args.vsync}, hidden={args.hidden})")
    print(f"Frames measured : {len(times_ms)}")
    print(f"Frame time ms   : mean {mean_ms:.2f} | p50 {statistics.median(times_ms):.2f} | p95 {p95:.2f}")
    print(f"Render FPS      : {1000.0 / mean_ms:.1f}")
    print("Copy these numbers into docs/PROGRESS.md (Benchmarks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
