"""Procedural 3D garments package (swept surfaces, 11-bone LBS skinning, .npz caching)."""

from __future__ import annotations

from tryon.garments.generator import (
    generate_garment,
    generate_pants,
    generate_tshirt,
    load_or_generate_garment,
    load_or_generate_glb_garment,
)
from tryon.garments.glb_loader import (
    discover_glb_garments,
    extract_glb_embedded_texture,
    infer_glb_spec,
    load_glb_garment,
)
from tryon.garments.mesh import (
    MAX_GARMENT_VERTICES,
    GarmentMesh,
    GarmentSpec,
    load_garment_spec,
)
from tryon.garments.registry import (
    GarmentMapping,
    map_pattern_label,
    resolve_garment_mapping,
    texture_spec_from_item,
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
from tryon.garments.textures import (
    MAX_TEXTURE_SIZE,
    GarmentTexture,
    TextureSpec,
    build_garment_texture,
    default_phase5_presets,
    load_or_build_texture,
)

__all__ = [
    "BONE_NAMES",
    "MAX_GARMENT_VERTICES",
    "MAX_SHADER_BONES",
    "MAX_TEXTURE_SIZE",
    "NUM_BONES",
    "GarmentMapping",
    "GarmentMesh",
    "GarmentRig",
    "GarmentSpec",
    "GarmentTexture",
    "TextureSpec",
    "build_bind_joints",
    "build_garment_texture",
    "compute_skin_matrices",
    "default_body_profile",
    "default_phase5_presets",
    "discover_glb_garments",
    "extract_glb_embedded_texture",
    "generate_garment",
    "generate_pants",
    "generate_tshirt",
    "infer_glb_spec",
    "load_garment_spec",
    "load_glb_garment",
    "load_or_build_texture",
    "load_or_generate_garment",
    "load_or_generate_glb_garment",
    "map_pattern_label",
    "resolve_garment_mapping",
    "texture_spec_from_item",
]
