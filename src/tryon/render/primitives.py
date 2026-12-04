"""Reusable low-poly procedural mesh primitives for Phase 2 debug and occluder proxies.

All meshes are built once at startup (never per frame) as compact numpy float32/uint32 arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshData:
    """Interleaved vertex data (position xyz + normal xyz) and triangle indices."""

    vertices: np.ndarray  # (V, 6) float32: [px, py, pz, nx, ny, nz]
    indices: np.ndarray  # (T*3,) uint32 triangle indices


def _build_lat_lon_mesh(
    ring_specs: list[tuple[float, float, float, float]],
    segments: int,
) -> MeshData:
    """Build a surface of revolution from rings of (y, radius, ny, nr) around the +Y axis."""
    verts: list[list[float]] = []
    for y, r, ny, nr in ring_specs:
        for s in range(segments + 1):
            theta = (2.0 * math.pi * s) / segments
            ct, st = math.cos(theta), math.sin(theta)
            nx, nz = nr * ct, nr * st
            n_len = math.hypot(nx, ny, nz)
            if n_len > 1e-6:
                nx, ny_n, nz = nx / n_len, ny / n_len, nz / n_len
            else:
                nx, ny_n, nz = 0.0, 1.0, 0.0
            verts.append([r * ct, y, r * st, nx, ny_n, nz])

    stride = segments + 1
    indices: list[int] = []
    for r_idx in range(len(ring_specs) - 1):
        row0 = r_idx * stride
        row1 = (r_idx + 1) * stride
        for s in range(segments):
            a, b = row0 + s, row0 + s + 1
            c, d = row1 + s, row1 + s + 1
            indices.extend([a, c, b, b, c, d])

    return MeshData(
        vertices=np.asarray(verts, dtype=np.float32),
        indices=np.asarray(indices, dtype=np.uint32),
    )


def build_capsule_mesh(segments: int = 16, cap_rings: int = 4, cap_fraction: float = 0.16) -> MeshData:
    """Build a unit capsule centered at origin along +Y spanning [-0.5, +0.5] with radius 1.0."""
    body_half = 0.5 - cap_fraction
    rings: list[tuple[float, float, float, float]] = []

    # Bottom cap: phi from -pi/2 (bottom pole) to 0 (equator).
    for i in range(cap_rings + 1):
        phi = -0.5 * math.pi + (0.5 * math.pi * i) / cap_rings
        rings.append((-body_half + cap_fraction * math.sin(phi), math.cos(phi), math.sin(phi), math.cos(phi)))

    # Top cap: phi from 0 (equator) to +pi/2 (top pole).
    for i in range(cap_rings + 1):
        phi = (0.5 * math.pi * i) / cap_rings
        rings.append((body_half + cap_fraction * math.sin(phi), math.cos(phi), math.sin(phi), math.cos(phi)))

    return _build_lat_lon_mesh(rings, segments=segments)


def build_sphere_mesh(segments: int = 16, rings: int = 10) -> MeshData:
    """Build a unit sphere centered at origin with radius 1.0."""
    specs: list[tuple[float, float, float, float]] = []
    for i in range(rings + 1):
        phi = -0.5 * math.pi + (math.pi * i) / rings
        specs.append((math.sin(phi), math.cos(phi), math.sin(phi), math.cos(phi)))
    return _build_lat_lon_mesh(specs, segments=segments)


def build_fullscreen_quad() -> np.ndarray:
    """Return 2 triangles covering NDC [-1, 1] with (x, y, u, v) where v=0 is top of video."""
    # OpenCV frame row 0 is top of image -> uploaded to texture row 0 -> map top NDC y=+1 to v=0.
    return np.array(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

