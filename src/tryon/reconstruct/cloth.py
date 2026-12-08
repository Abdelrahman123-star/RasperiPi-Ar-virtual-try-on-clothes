"""Cloth sidecar for a future XPBD solver (data only, nothing is simulated in Stage B).

garment.cloth.json holds material parameters and counts; garment.cloth.npz holds the arrays.
Particles are the outer-shell vertices with front/back seam duplicates welded into one particle.
Rest lengths come from the flat panels (true fabric lengths), not from the wrapped 3D shape.
The material preset values are ESTIMATES for a cotton jersey T-shirt, not measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tryon.reconstruct.panels import LABEL_NECK, LABEL_SEAM

KNIT_COTTON = {
    "name": "knit_cotton",
    "source": "estimate (typical cotton jersey values; not measured on this garment)",
    "areal_density_kg_m2": 0.16,
    "stretch_compliance": 2.0e-6,
    "bend_compliance": 2.0e-3,
    "damping": 0.02,
    "friction": 0.4,
    "thickness_m": 0.0015,
    "collision_margin_m": 0.004,
}


def build_cloth(
    panel: np.ndarray,
    indices: np.ndarray,
    n_outer: int,
    bone_ids: np.ndarray,
    bone_w: np.ndarray,
    top_dist: np.ndarray,
) -> dict[str, np.ndarray]:
    xy = panel[:n_outer, :2].astype(np.float64)
    side = panel[:n_outer, 2]
    label = panel[:n_outer, 3].astype(np.int64)
    tri = indices.reshape(-1, 3).astype(np.int64)
    tri = tri[np.all(tri < n_outer, axis=1)]

    # weld seam duplicates (same 2D point, one on the front, one on the back)
    particle = np.arange(n_outer)
    key = np.round(xy / 1e-6).astype(np.int64)
    back_seam = {tuple(key[i]): i for i in np.flatnonzero((label == LABEL_SEAM) & (side < 0))}
    for i in np.flatnonzero((label == LABEL_SEAM) & (side > 0)):
        j = back_seam.get(tuple(key[i]))
        if j is not None:
            particle[j] = i
    uniq, vert_to_particle = np.unique(particle, return_inverse=True)
    rep = uniq  # representative vertex per particle

    # masses from triangle areas (flat panel area x areal density), a third to each corner
    e1, e2 = xy[tri[:, 1]] - xy[tri[:, 0]], xy[tri[:, 2]] - xy[tri[:, 0]]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    mass = np.zeros(len(uniq))
    for c in range(3):
        np.add.at(mass, vert_to_particle[tri[:, c]], area * KNIT_COTTON["areal_density_kg_m2"] / 3.0)

    # stretch edges (unique, particle space) with flat rest lengths
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    rest = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    pe = np.sort(vert_to_particle[e], axis=1)
    pe, first = np.unique(pe, axis=0, return_index=True)
    rest = rest[first]

    # bend pairs: the two opposite corners of every interior edge
    ev = np.sort(e, axis=1)
    opp = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]])
    order = np.lexsort((ev[:, 1], ev[:, 0]))
    ev, opp = ev[order], opp[order]
    same = np.all(ev[1:] == ev[:-1], axis=1)
    bend = np.stack([opp[:-1][same], opp[1:][same]], axis=1)
    bend = vert_to_particle[bend]
    bend_rest = np.linalg.norm(xy[rep[bend[:, 0]]] - xy[rep[bend[:, 1]]], axis=1)

    # attachments: the neckline and a 3 cm band below the shoulder seam follow the skeleton
    att = (label[rep] == LABEL_NECK) | (top_dist[rep] < 0.03)
    return {
        "particle_vertex": rep.astype(np.int32),  # outer-shell vertex index of each particle
        "vertex_particle": vert_to_particle.astype(np.int32),  # (n_outer,) particle of each vertex
        "mass_kg": mass.astype(np.float32),
        "stretch_edges": pe.astype(np.int32),
        "stretch_rest_m": rest.astype(np.float32),
        "bend_pairs": bend.astype(np.int32),
        "bend_rest_m": bend_rest.astype(np.float32),
        "attached": np.flatnonzero(att).astype(np.int32),
        "attach_bone_ids": bone_ids[rep[att]].astype(np.uint8),
        "attach_bone_w": bone_w[rep[att]].astype(np.float32),
    }


def write_cloth(out_dir: Path, cloth: dict[str, np.ndarray]) -> None:
    np.savez_compressed(out_dir / "garment.cloth.npz", **cloth)
    meta = {
        "format": "halo.cloth/1",
        "arrays": "garment.cloth.npz",
        "material": KNIT_COTTON,
        "particles": int(len(cloth["mass_kg"])),
        "stretch_edges": int(len(cloth["stretch_edges"])),
        "bend_pairs": int(len(cloth["bend_pairs"])),
        "attached_particles": int(len(cloth["attached"])),
        "total_mass_kg": round(float(cloth["mass_kg"].sum()), 4),
        "collision": {"body": "BodyProfile ellipsoid proxies (runtime)", "self_collision": False},
        "vertex_space": "particle_vertex indexes the GLB outer shell [0, n_outer)",
    }
    (out_dir / "garment.cloth.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
