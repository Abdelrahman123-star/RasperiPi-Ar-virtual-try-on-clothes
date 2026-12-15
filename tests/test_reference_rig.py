"""Guard: the Blender reference rig in assets/blender/ must match the runtime skeleton exactly.

If this fails after a change to src/tryon/garments/skeleton.py, regenerate the rig
(see docs/BLENDER_GARMENT_GUIDE.md, "Regenerating the rig").
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLENDER_DIR = ROOT / "assets" / "blender"
GLB = BLENDER_DIR / "halo_reference_rig.glb"
SPEC = BLENDER_DIR / "halo_reference_rig_spec.json"


def _load_script(name: str):
    path = ROOT / "scripts" / "blender" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_rig_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_spec_json_matches_runtime_skeleton() -> None:
    exporter = _load_script("export_rig_spec")
    committed = json.loads(SPEC.read_text(encoding="utf-8"))
    fresh = exporter.build_spec(committed["bind_arm_angle_deg"])
    assert committed == json.loads(json.dumps(fresh))


@pytest.mark.skipif(not GLB.exists(), reason="reference rig GLB not generated")
def test_reference_glb_matches_runtime_skeleton() -> None:
    from tryon.garments.skeleton import BONE_NAMES

    verifier = _load_script("verify_reference_rig")
    rep = verifier.verify(GLB, probe=False)
    assert rep["joint_names_match_runtime"]
    assert sorted(rep["skin_joint_order"]) == sorted(BONE_NAMES)
    assert rep["max_head_err_mm"] < 0.01
    assert rep["max_axis_err_deg"] < 0.05
    assert rep["max_ibm_err"] < 1e-4
    for mesh in rep["meshes"]:
        assert mesh["node_is_identity"]
        assert mesh["max_influences"] <= 2
        assert abs(mesh["weight_sum_min"] - 1.0) < 1e-3
        assert abs(mesh["weight_sum_max"] - 1.0) < 1e-3
