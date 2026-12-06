"""Shared body measurements and garment-region classification.

This module deliberately contains category-independent facts only. Category-specific
fit profiles consume these facts at the loader/render boundary, keeping the custom
procedural garment pipeline intact.
"""

from __future__ import annotations

import numpy as np

from tryon.garments.mesh import GarmentMetadata


def metadata_from_regions(
    category: str,
    semantic_source: str,
    regions: set[str],
    source_positions: np.ndarray,
    source_vertex_count: int,
    source_triangle_count: int,
) -> GarmentMetadata:
    """Build persistent metadata and mark generic meshes for calibration review."""
    bounds = np.concatenate([source_positions.min(axis=0), source_positions.max(axis=0)])
    required = (
        {"shoulders", "torso"}
        if category in {"tshirt", "shirt", "top", "longsleeve", "hoodie", "jacket", "coat"}
        else set()
    )
    status = (
        "calibrated" if semantic_source == "mesh-names" and required.issubset(regions) else "fallback-review"
    )
    return GarmentMetadata(
        category=category,
        semantic_source=semantic_source,
        calibration_status=status,
        regions=tuple(sorted(regions)),
        has_left_sleeve="left_sleeve" in regions,
        has_right_sleeve="right_sleeve" in regions,
        has_lower_body=bool(regions & {"hips", "thighs", "calves", "skirt_body"}),
        has_hem="hem" in regions,
        has_neckline="neckline" in regions,
        source_vertex_count=source_vertex_count,
        source_triangle_count=source_triangle_count,
        source_bounds_m=tuple(float(x) for x in bounds),
    )
