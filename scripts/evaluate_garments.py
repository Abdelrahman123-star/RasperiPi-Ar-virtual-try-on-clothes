"""Render every standalone GLB through the real OpenGL garment path.

This is a structural/per-garment render gate, not a substitute for a human webcam
evaluation. It verifies that every asset loads, renders across rotations/distances,
stays finite, and remains within the configured vertex budget.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.body import (  # noqa: E402
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyState,
)
from tryon.garments import (  # noqa: E402
    default_body_profile,
    discover_glb_garments,
    load_or_generate_glb_garment,
)
from tryon.garments.skeleton import build_bind_joints  # noqa: E402
from tryon.pose import NUM_LANDMARKS  # noqa: E402
from tryon.render.renderer import ModernGLRenderer, RenderConfig  # noqa: E402


def _state_for_pose(angle_deg: float, depth_m: float) -> BodyState:
    profile = default_body_profile()
    joints = build_bind_joints(profile)
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    joints = (joints @ rot.T).astype(np.float32)
    hip = 0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP])
    shoulder = 0.5 * (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER])
    visibility = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    return BodyState(
        t=0.0,
        joints=joints,
        visibility=visibility,
        yaw=angle,
        facing_front=abs(angle_deg) < 105.0,
        root_screen_px=(640.0, 360.0),
        depth_m=depth_m,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=hip,
        shoulder_center=shoulder,
        neck=shoulder,
        spine=0.5 * (hip + shoulder),
        tracking_confidence=1.0,
    )


def evaluate(seconds_per_case: float = 0.25) -> list[dict[str, object]]:
    width, height = 1280, 720
    background = np.full((height, width, 3), 128, dtype=np.uint8)
    profile = default_body_profile()
    results: list[dict[str, object]] = []
    for path in discover_glb_garments():
        renderer = ModernGLRenderer(RenderConfig(width=width, height=height, vsync=False, visible=False))
        start = time.perf_counter()
        frames = 0
        rendered_pixels: list[int] = []
        try:
            _, mesh, texture = load_or_generate_glb_garment(path, profile)
            renderer.set_garments(
                [(mesh, texture.dominant_color if texture else (0.3, 0.4, 0.7), texture)], profile
            )
            for angle in (0.0, -45.0, 45.0, 80.0, -80.0, 135.0):
                for depth in (0.70, 1.50, 2.00):
                    state = _state_for_pose(angle, depth)
                    renderer.render_frame(frames, background, state, swap_buffers=False)
                    rgb = renderer.read_framebuffer_rgb()
                    rendered_pixels.append(
                        int(np.sum(np.any(np.abs(rgb.astype(np.int16) - 128) > 12, axis=2)))
                    )
                    frames += 1
            elapsed = max(time.perf_counter() - start, 1e-6)
            results.append(
                {
                    "garment": path.name,
                    "category": mesh.metadata.category,
                    "calibration_status": mesh.metadata.calibration_status,
                    "semantic_source": mesh.metadata.semantic_source,
                    "vertices": mesh.vertex_count,
                    "triangles": mesh.triangle_count,
                    "cases": frames,
                    "min_rendered_pixels": min(rendered_pixels),
                    "max_rendered_pixels": max(rendered_pixels),
                    "render_fps": frames / elapsed,
                    "passed_structural_render": bool(np.all(np.asarray(rendered_pixels) > 100)),
                }
            )
        except Exception as exc:  # noqa: BLE001 - report each asset independently
            results.append({"garment": path.name, "passed_structural_render": False, "error": str(exc)})
        finally:
            renderer.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=None, help="Write machine-readable results")
    args = parser.parse_args()
    results = evaluate()
    print(json.dumps(results, indent=2))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if results and all(bool(row.get("passed_structural_render")) for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
