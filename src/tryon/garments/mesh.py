"""Garment specification, mesh container, and deterministic .npz disk cache."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tryon.body import BodyProfile
from tryon.config import PROJECT_ROOT

log = logging.getLogger(__name__)

MAX_GARMENT_VERTICES = 20_000
GARMENT_CONFIG_DIR = PROJECT_ROOT / "config" / "garments"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "garments"
CACHE_SCHEMA_VERSION = 17


# How freely a fabric hangs and moves. Estimates chosen by eye, not measured material values.
_SOFTNESS = {
    "dress": 1.2,
    "tshirt": 1.0,
    "longsleeve": 0.9,
    "hoodie": 0.6,
    "jacket": 0.45,
    "shorts": 0.3,
    "pants": 0.2,
}


def fabric_softness(garment_type: str) -> float:
    return _SOFTNESS.get(garment_type, 0.8)


@dataclass(frozen=True)
class GarmentMetadata:
    """Preprocessed fitting facts shared by procedural and imported garments."""

    category: str = "unknown"
    semantic_source: str = "fallback"
    calibration_status: str = "unverified"
    regions: tuple[str, ...] = ()
    has_left_sleeve: bool = False
    has_right_sleeve: bool = False
    has_lower_body: bool = False
    has_hem: bool = False
    has_neckline: bool = False
    source_vertex_count: int = 0
    source_triangle_count: int = 0
    source_bounds_m: tuple[float, float, float, float, float, float] = ()


@dataclass(frozen=True)
class GarmentSpec:
    """Declarative parameters loaded from config/garments/<type>.yaml."""

    name: str
    garment_type: str
    fit_category: str | None = None
    mesh_file: str | None = None
    target_vertices: int = 12_000
    bind_arm_angle_deg: float = 17.5
    layer: int = 1
    ease_m: float = 0.03
    normal_offset_m: float = 0.0
    sleeve_length: float = 0.42
    hem_drop_m: float = 0.08
    neckline: str = "round"
    neckline_depth_m: float = 0.055
    neckline_width_ratio: float = 0.34
    hem_length: float = 0.96
    waist_rise_m: float = 0.06
    leg_width: str = "regular"
    torso_rings: int = 18
    sleeve_rings: int = 10
    pelvis_rings: int = 8
    leg_rings: int = 18
    radial_segments: int = 28
    sleeve_segments: int = 18
    leg_segments: int = 18
    default_color: tuple[float, float, float] = (0.2, 0.4, 0.65)


@dataclass(frozen=True)
class GarmentMesh:
    """Skinned 3D procedural garment mesh in bind-pose meters."""

    name: str
    garment_type: str
    layer: int
    normal_offset_m: float
    positions: np.ndarray  # (V, 3) float32 meters
    normals: np.ndarray  # (V, 3) float32 unit vectors
    uvs: np.ndarray  # (V, 2) float32 [0..1] (front u<=0.5, back u>=0.5)
    bone_ids: np.ndarray  # (V, 2) uint8 indices into 11-bone skeleton
    bone_weights: np.ndarray  # (V, 2) float32 summing to 1.0 per vertex
    indices: np.ndarray  # (T*3,) uint32 triangle indices
    ao: np.ndarray | None = None  # (V,) float32 baked ambient occlusion in [0.4..1.0]
    bind_arm_angle_deg: float = 17.5  # native bind-pose arm angle (deg out from vertical)
    metadata: GarmentMetadata = GarmentMetadata()

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0] // 3)

    def pack_interleaved(self) -> np.ndarray:
        """Pack vertices into contiguous (V, 13) float32 [pos3, norm3, uv2, bone_ids2, weights2, ao1]."""
        ao_col = (
            self.ao.astype(np.float32).reshape((-1, 1))
            if self.ao is not None
            else np.ones((self.vertex_count, 1), dtype=np.float32)
        )
        return np.ascontiguousarray(
            np.concatenate(
                [
                    self.positions.astype(np.float32),
                    self.normals.astype(np.float32),
                    self.uvs.astype(np.float32),
                    self.bone_ids.astype(np.float32),
                    self.bone_weights.astype(np.float32),
                    ao_col,
                ],
                axis=1,
            ),
            dtype=np.float32,
        )


def load_garment_spec(garment_type: str, config_dir: Path | None = None) -> GarmentSpec:
    """Load a GarmentSpec from config/garments/<garment_type>.yaml."""
    path = (config_dir or GARMENT_CONFIG_DIR) / f"{garment_type}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Garment config not found: {path}")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "default_color" in raw:
        c = raw["default_color"]
        raw["default_color"] = (float(c[0]), float(c[1]), float(c[2]))
    valid_keys = set(GarmentSpec.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return GarmentSpec(**filtered)


def cache_key(spec: GarmentSpec, profile: BodyProfile) -> str:
    """Compute a deterministic hash key for (GarmentSpec, BodyProfile, schema version)."""
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "spec": asdict(spec),
        "profile": {k: round(float(v), 4) for k, v in asdict(profile).items()},
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{spec.garment_type}_{digest}"


def save_garment_cache(mesh: GarmentMesh, path: Path) -> None:
    """Persist a GarmentMesh as a compressed .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        name=np.array(mesh.name),
        garment_type=np.array(mesh.garment_type),
        layer=np.array(mesh.layer, dtype=np.int32),
        normal_offset_m=np.array(mesh.normal_offset_m, dtype=np.float32),
        positions=mesh.positions.astype(np.float32),
        normals=mesh.normals.astype(np.float32),
        uvs=mesh.uvs.astype(np.float32),
        bone_ids=mesh.bone_ids.astype(np.uint8),
        bone_weights=mesh.bone_weights.astype(np.float32),
        indices=mesh.indices.astype(np.uint32),
        ao=(
            mesh.ao.astype(np.float32)
            if mesh.ao is not None
            else np.ones((mesh.vertex_count,), dtype=np.float32)
        ),
        bind_arm_angle_deg=np.array(mesh.bind_arm_angle_deg, dtype=np.float32),
        metadata_json=np.array(json.dumps(asdict(mesh.metadata), sort_keys=True)),
    )


def load_garment_cache(path: Path) -> GarmentMesh | None:
    """Load a cached GarmentMesh from an .npz file, returning None if absent or corrupt."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            ao = data["ao"].astype(np.float32) if "ao" in data else None
            arm_deg = float(data["bind_arm_angle_deg"].item()) if "bind_arm_angle_deg" in data else 17.5
            metadata = GarmentMetadata()
            if "metadata_json" in data:
                raw_meta = json.loads(str(data["metadata_json"].item()))
                metadata = GarmentMetadata(
                    category=str(raw_meta.get("category", "unknown")),
                    semantic_source=str(raw_meta.get("semantic_source", "fallback")),
                    calibration_status=str(raw_meta.get("calibration_status", "unverified")),
                    regions=tuple(str(x) for x in raw_meta.get("regions", [])),
                    has_left_sleeve=bool(raw_meta.get("has_left_sleeve", False)),
                    has_right_sleeve=bool(raw_meta.get("has_right_sleeve", False)),
                    has_lower_body=bool(raw_meta.get("has_lower_body", False)),
                    has_hem=bool(raw_meta.get("has_hem", False)),
                    has_neckline=bool(raw_meta.get("has_neckline", False)),
                    source_vertex_count=int(raw_meta.get("source_vertex_count", 0)),
                    source_triangle_count=int(raw_meta.get("source_triangle_count", 0)),
                    source_bounds_m=tuple(float(x) for x in raw_meta.get("source_bounds_m", [])),
                )
            return GarmentMesh(
                name=str(data["name"].item()),
                garment_type=str(data["garment_type"].item()),
                layer=int(data["layer"].item()),
                normal_offset_m=float(data["normal_offset_m"].item()),
                positions=data["positions"].astype(np.float32),
                normals=data["normals"].astype(np.float32),
                uvs=data["uvs"].astype(np.float32),
                bone_ids=data["bone_ids"].astype(np.uint8),
                bone_weights=data["bone_weights"].astype(np.float32),
                indices=data["indices"].astype(np.uint32),
                ao=ao,
                bind_arm_angle_deg=arm_deg,
                metadata=metadata,
            )
    except (OSError, KeyError, ValueError) as exc:
        log.warning("Ignoring invalid garment cache %s: %s", path, exc)
        return None
