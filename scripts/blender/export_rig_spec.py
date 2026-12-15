"""Export the runtime garment skeleton to JSON so Blender can rebuild it exactly.

Runs in the project venv (NOT inside Blender). All numbers come from the production
code in `tryon.garments.skeleton`; nothing is typed in by hand, so the Blender rig
cannot drift from the runtime as long as this script is re-run after skeleton changes.

Usage:
    python scripts/blender/export_rig_spec.py [--arm-angle 17.5]
        [--out assets/blender/halo_reference_rig_spec.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
)
from tryon.garments.skeleton import (  # noqa: E402
    BONE_NAMES,
    MAX_SHADER_BONES,
    GarmentRig,
    _bone_endpoints,
    default_body_profile,
)

# Blender-only convenience parenting. The runtime has NO hierarchy (every bone frame is
# rebuilt independently from MediaPipe joints each frame); this tree just follows which
# bones share a joint so posing in Blender behaves naturally. It is ignored at runtime.
BLENDER_PARENTS: dict[str, str | None] = {
    "pelvis": None,
    "spine": "pelvis",
    "neck": "spine",
    "l_upper_arm": "spine",
    "l_forearm": "l_upper_arm",
    "r_upper_arm": "spine",
    "r_forearm": "r_upper_arm",
    "l_thigh": "pelvis",
    "l_shin": "l_thigh",
    "r_thigh": "pelvis",
    "r_shin": "r_thigh",
}

_LANDMARKS = {
    "nose": NOSE,
    "left_shoulder": LEFT_SHOULDER,
    "right_shoulder": RIGHT_SHOULDER,
    "left_elbow": LEFT_ELBOW,
    "right_elbow": RIGHT_ELBOW,
    "left_wrist": LEFT_WRIST,
    "right_wrist": RIGHT_WRIST,
    "left_hip": LEFT_HIP,
    "right_hip": RIGHT_HIP,
    "left_knee": LEFT_KNEE,
    "right_knee": RIGHT_KNEE,
    "left_ankle": LEFT_ANKLE,
    "right_ankle": RIGHT_ANKLE,
}


def _r(v: float) -> float:
    return round(float(v), 6)


def build_spec(arm_angle_deg: float) -> dict:
    profile = default_body_profile()
    rig = GarmentRig(profile, bind_arm_angle_deg=arm_angle_deg)
    endpoints = _bone_endpoints(rig.bind_joints)
    bones = []
    for i, name in enumerate(BONE_NAMES):
        head, tail = endpoints[i]
        frame = rig.bind_frames[i]
        bones.append(
            {
                "index": i,
                "name": name,
                "head": [_r(x) for x in head],
                "tail": [_r(x) for x in tail],
                "length_m": _r(rig.bind_lengths[i]),
                "axis_x": [_r(x) for x in frame[:3, 0]],
                "axis_y": [_r(x) for x in frame[:3, 1]],
                "axis_z": [_r(x) for x in frame[:3, 2]],
                "bind_matrix_row_major": [[_r(x) for x in row] for row in frame],
                "blender_parent": BLENDER_PARENTS[name],
            }
        )
    return {
        "generated_by": "scripts/blender/export_rig_spec.py",
        "source": "tryon.garments.skeleton (GarmentRig, build_bind_joints, compute_bone_frames)",
        "units": "meters",
        "runtime_axes": "right-handed; +X = character left (screen right), +Y = up, +Z = toward camera",
        "blender_axes": "Blender (X, Y, Z) = runtime (x, -z, y); faces -Y; glTF Y-up export restores it",
        "origin": "hip_center (midpoint of left_hip and right_hip) at (0, 0, 0)",
        "bind_arm_angle_deg": arm_angle_deg,
        "max_bones_per_vertex": 2,
        "max_shader_bones": MAX_SHADER_BONES,
        # fields a depth sensor did not measure are left out (the rig is built from the lengths)
        "body_profile_m": {k: v for k, v in asdict(profile).items() if v},
        "landmarks": {k: [_r(x) for x in rig.bind_joints[idx]] for k, idx in _LANDMARKS.items()},
        "bones": bones,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm-angle", type=float, default=17.5, help="bind A-pose arm angle (deg from vertical)")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "blender" / "halo_reference_rig_spec.json")
    args = ap.parse_args()
    spec = build_spec(args.arm_angle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(spec['bones'])} bones, arm angle {args.arm_angle} deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
