"""Procedural 3D garments package (swept surfaces, 11-bone LBS skinning, .npz caching)."""

from __future__ import annotations

from tryon.garments.generator import (
    generate_garment,
    generate_pants,
    generate_tshirt,
    load_or_generate_garment,
)
from tryon.garments.glb_loader import load_glb_garment
from tryon.garments.glb_loader import load_glb_garment
from tryon.garments.mesh import (
    MAX_GARMENT_VERTICES,
    GarmentMesh,
    GarmentSpec,
    load_garment_spec,
)
from tryon.garments.skeleton import (
    BONE_NAMES,
    MAX_SHADER_BONES,
    NUM_BONES,
    GarmentRig,
    build_bind_joints,
    compute_skin_matrices,
    default_body_profile,
)

__all__ = [
    "BONE_NAMES",
    "MAX_GARMENT_VERTICES",
    "MAX_SHADER_BONES",
    "NUM_BONES",
    "GarmentMesh",
    "GarmentRig",
    "GarmentSpec",
    "build_bind_joints",
    "compute_skin_matrices",
    "default_body_profile",
    "generate_garment",
    "generate_pants",
    "generate_tshirt",
    "load_garment_spec",
    "load_glb_garment",
    "load_or_generate_garment",
]
