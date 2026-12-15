"""Verify the exported reference rig GLB against the runtime skeleton, and probe the GLB loader.

Runs in the project venv. Uses the production glTF parser (`tryon.garments.glb_loader`) plus a
small local reader for the accessor types that parser does not handle (MAT4, normalized ints).

Checks:
  1. Skin joint names == runtime BONE_NAMES (no extra, missing or renamed bones).
  2. Each joint's rest world matrix == runtime bind frame (position + local X/Y/Z axes).
  3. inverseBindMatrices == inverse(joint rest world matrix) == inverse(runtime bind frame).
  4. Proxy vertex weights: sum to 1, <= 2 influences, all joints valid.
  5. Loader probe: what the production GLB loader does with skin data (read-only, no writes).

Usage:
    python scripts/blender/verify_reference_rig.py [--glb assets/blender/halo_reference_rig.glb]
        [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tryon.garments.glb_loader import (  # noqa: E402
    _extract_raw_parts,
    _infer_role,
    _node_local_matrix,
    _parse_glb,
    load_glb_garment,
)
from tryon.garments.mesh import GarmentSpec  # noqa: E402
from tryon.garments.skeleton import BONE_NAMES, GarmentRig, default_body_profile  # noqa: E402

_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM_DIV = {5121: 255.0, 5123: 65535.0}


def read_accessor_any(gltf: dict[str, Any], blob: memoryview, idx: int) -> np.ndarray:
    """Accessor reader supporting MAT4 and normalized integers (verification only)."""
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_DT[acc["componentType"]])
    nc = _NC[acc["type"]]
    count = int(acc["count"])
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0)) or nc * dt.itemsize
    raw = np.frombuffer(blob, dtype=np.uint8, count=stride * (count - 1) + nc * dt.itemsize, offset=off)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, nc * dt.itemsize), strides=(stride, 1))
    arr = np.ascontiguousarray(rows).view(dt).reshape(count, nc).astype(np.float64)
    if acc.get("normalized") and acc["componentType"] in _NORM_DIV:
        arr /= _NORM_DIV[acc["componentType"]]
    return arr


def node_world_matrices(gltf: dict[str, Any]) -> tuple[list[np.ndarray], dict[int, int]]:
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    cache: dict[int, np.ndarray] = {}

    def world(i: int) -> np.ndarray:
        if i not in cache:
            local = _node_local_matrix(nodes[i]).astype(np.float64)
            cache[i] = world(parent[i]) @ local if i in parent else local
        return cache[i]

    return [world(i) for i in range(len(nodes))], parent


def verify(glb: Path, probe: bool = True) -> dict[str, Any]:
    gltf, blob = _parse_glb(glb)
    report: dict[str, Any] = {"glb": str(glb.relative_to(ROOT)) if glb.is_relative_to(ROOT) else str(glb)}
    nodes = gltf["nodes"]
    worlds, parent = node_world_matrices(gltf)
    skins = gltf.get("skins", [])
    assert len(skins) == 1, f"expected exactly 1 skin, found {len(skins)}"
    skin = skins[0]
    joint_nodes = skin["joints"]
    names = [nodes[j]["name"] for j in joint_nodes]
    report["skin_joint_order"] = names
    report["joint_names_match_runtime"] = sorted(names) == sorted(BONE_NAMES) and len(names) == len(
        BONE_NAMES
    )

    rig = GarmentRig(default_body_profile(), bind_arm_angle_deg=_arm_angle(gltf))
    report["bind_arm_angle_deg"] = rig.bind_arm_angle_deg
    ibm = read_accessor_any(gltf, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    per_bone = []
    for k, (jn, name) in enumerate(zip(joint_nodes, names, strict=True)):
        rt = rig.bind_frames[BONE_NAMES.index(name)].astype(np.float64)
        w = worlds[jn]
        per_bone.append(
            {
                "name": name,
                "runtime_index": BONE_NAMES.index(name),
                "gltf_parent": nodes[parent[jn]]["name"] if jn in parent else None,
                "head_err_mm": float(np.linalg.norm(w[:3, 3] - rt[:3, 3]) * 1000.0),
                "axis_err_deg": float(
                    max(
                        np.degrees(
                            np.arccos(np.clip(np.dot(w[:3, c], rt[:3, c]) / np.linalg.norm(w[:3, c]), -1, 1))
                        )
                        for c in range(3)
                    )
                ),
                "ibm_vs_rest_err": float(np.abs(ibm[k] @ w - np.eye(4)).max()),
                "ibm_vs_runtime_inv_err": float(np.abs(ibm[k] - np.linalg.inv(rt)).max()),
            }
        )
    report["bones"] = per_bone
    report["max_head_err_mm"] = max(b["head_err_mm"] for b in per_bone)
    report["max_axis_err_deg"] = max(b["axis_err_deg"] for b in per_bone)
    report["max_ibm_err"] = max(max(b["ibm_vs_rest_err"], b["ibm_vs_runtime_inv_err"]) for b in per_bone)

    # Skinned mesh(es)
    meshes = []
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        for prim in gltf["meshes"][n["mesh"]]["primitives"]:
            attrs = prim["attributes"]
            jts = read_accessor_any(gltf, blob, attrs["JOINTS_0"]).astype(int)
            wts = read_accessor_any(gltf, blob, attrs["WEIGHTS_0"])
            sums = wts.sum(axis=1)
            used = sorted({names[j] for j, w in zip(jts.ravel(), wts.ravel(), strict=True) if w > 1e-4})
            meshes.append(
                {
                    "node": n["name"],
                    "node_path": _node_path(nodes, parent, i),
                    "node_is_identity": bool(np.allclose(worlds[i], np.eye(4), atol=1e-6)),
                    "skin": n.get("skin"),
                    "vertices": int(len(wts)),
                    "attributes": sorted(attrs),
                    "joints_component": gltf["accessors"][attrs["JOINTS_0"]]["componentType"],
                    "weights_component": gltf["accessors"][attrs["WEIGHTS_0"]]["componentType"],
                    "weight_sum_min": float(sums.min()),
                    "weight_sum_max": float(sums.max()),
                    "max_influences": int((wts > 1e-4).sum(axis=1).max()),
                    "bones_used": used,
                }
            )
    report["meshes"] = meshes
    if probe:
        report["loader_probe"] = probe_loader(glb, gltf, blob)
    return report


def _arm_angle(gltf: dict[str, Any]) -> float:
    for n in gltf["nodes"]:
        extras = n.get("extras") or {}
        if "halo_bind_arm_angle_deg" in extras:
            return float(extras["halo_bind_arm_angle_deg"])
    return 17.5


def _node_path(nodes: list[dict[str, Any]], parent: dict[int, int], i: int) -> str:
    parts = []
    while True:
        parts.append(nodes[i].get("name", ""))
        if i not in parent:
            break
        i = parent[i]
    return "/" + "/".join(reversed(parts))


def probe_loader(glb: Path, gltf: dict[str, Any], blob: memoryview) -> dict[str, Any]:
    """Run the unmodified production loader on the skinned GLB and record what survives."""
    parts = _extract_raw_parts(gltf, blob)
    spec = GarmentSpec(name="probe", garment_type="tshirt", mesh_file=str(glb), target_vertices=12000)
    mesh = load_glb_garment(glb, spec, default_body_profile())
    out_bones = sorted(
        {
            BONE_NAMES[int(b)]
            for b, w in zip(mesh.bone_ids.ravel(), mesh.bone_weights.ravel(), strict=True)
            if w > 1e-4
        }
    )
    dummy = np.zeros((4, 3), dtype=np.float32)
    return {
        "raw_part_roles": [p.role for p in parts],
        # glb_loader._extract_raw_parts reads POSITION / NORMAL / TEXCOORD_0 / indices only.
        "loader_reads_skin_attributes": False,
        "loader_output_vertices": mesh.vertex_count,
        "loader_output_bones_used": out_bones,
        "authored_leg_and_neck_weights_survive": any(
            b in out_bones for b in ("neck", "l_thigh", "l_shin", "r_thigh", "r_shin")
        ),
        "role_for_path": {
            p: _infer_role(p, dummy)
            for p in (
                "/HALO_Rig/Shirt",
                "/Armature/Shirt",
                "/Garment",
                "/HALO_Rig/body_front",
                "/HALO_Rig/sleeve_L",
            )
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glb", type=Path, default=ROOT / "assets" / "blender" / "halo_reference_rig.glb")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rep = verify(args.glb.resolve())
    print(json.dumps(rep, indent=2))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    ok = (
        rep["joint_names_match_runtime"]
        and rep["max_head_err_mm"] < 0.01
        and rep["max_axis_err_deg"] < 0.05
        and rep["max_ibm_err"] < 1e-4
        and all(m["max_influences"] <= 2 and abs(m["weight_sum_min"] - 1) < 1e-3 for m in rep["meshes"])
    )
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
