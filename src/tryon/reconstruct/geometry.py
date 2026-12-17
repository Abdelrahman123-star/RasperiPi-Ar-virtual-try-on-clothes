"""Garment mesh assembly shared by the generator and the runtime HALO loader.

Vertex layout contract (also stored in the GLB as the `_HALO_PANEL` attribute):
    [0, n_outer)            outer shell: front-panel vertices, then back-panel vertices
    [n_outer, 2 * n_outer)  inner shell: same order, offset inward by the fabric thickness
`_HALO_PANEL` = (X_g, Y_g, side, code) with side +1 front / -1 back and
code = label + 16 * shell (shell 0 outer, 1 inner). Positions are a pure function of this
attribute, the template parameters and the body profile, so the loader can refit a garment to
any body and every bone weight still belongs to the same vertex.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tryon.body import BodyProfile
from tryon.reconstruct.dress import DressParams, wrap_dress
from tryon.reconstruct.panels import LABEL_SEAM, OPEN_LABELS, PanelMesh
from tryon.reconstruct.trousers import TrouserParams, wrap_trousers
from tryon.reconstruct.tshirt import (
    NECK_ABOVE_SHOULDER_M,
    NECK_CEILING_ABOVE_JOINT_M,
    SHOULDER_SEAM_ABOVE_JOINT_M,
    TeeParams,
    wrap_tee,
    zip_seams,
)

DEFAULT_THICKNESS_M = 0.0015


@dataclass
class GarmentGeometry:
    panel: np.ndarray  # (V, 4) float32 (X_g, Y_g, side, code)
    pts_px: np.ndarray  # (V, 2) front-photo pixel coords (for UVs)
    indices: np.ndarray  # (T, 3) uint32
    n_outer: int
    n_outer_tris: int


def _boundary_edges(tri: np.ndarray) -> np.ndarray:
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    es = np.sort(e, axis=1)
    _, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def build_topology(pm: PanelMesh, params: TeeParams | TrouserParams | DressParams) -> GarmentGeometry:
    """Outer front/back shells + inner shell + rims at the openings (topology only)."""
    xy = params.px_to_garment(pm.points_px)
    blocks, tris, offset = [], [], 0
    for side, tri in ((1.0, pm.tri_front), (-1.0, pm.tri_back)):
        used = np.unique(tri)
        remap = -np.ones(len(xy), dtype=np.int64)
        remap[used] = np.arange(len(used)) + offset
        blocks.append((used, side))
        tris.append(remap[tri])
        offset += len(used)
    n_outer = offset
    panel = np.zeros((2 * n_outer, 4), np.float32)
    pts = np.zeros((2 * n_outer, 2), np.float64)
    k = 0
    for used, side in blocks:
        sl = slice(k, k + len(used))
        panel[sl, 0:2] = xy[used]
        panel[sl, 2] = side
        panel[sl, 3] = pm.labels[used]
        pts[sl] = pm.points_px[used]
        k += len(used)
    panel[n_outer:] = panel[:n_outer]
    panel[n_outer:, 3] += 16.0
    pts[n_outer:] = pts[:n_outer]

    outer = np.concatenate(tris).astype(np.int64)
    # Winding: the front panel is seen from +Z (counter-clockwise in X/Y), the back panel from -Z
    # (clockwise), so every outer triangle faces away from the body after the wrap.
    pg = panel[:, :2].astype(np.float64)
    e1, e2 = pg[outer[:, 1]] - pg[outer[:, 0]], pg[outer[:, 2]] - pg[outer[:, 0]]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    flip = area * panel[outer[:, 0], 2] < 0
    outer[flip] = outer[flip][:, ::-1]
    inner = outer[:, ::-1] + n_outer
    rims = []
    for a, b in _boundary_edges(outer):
        la, lb = int(panel[a, 3]), int(panel[b, 3])
        if la in OPEN_LABELS or lb in OPEN_LABELS:
            rims.append((a, b + n_outer, b))
            rims.append((a, a + n_outer, b + n_outer))
    idx = np.concatenate([outer, inner, np.asarray(rims, np.int64).reshape(-1, 3)])
    return GarmentGeometry(panel, pts, idx.astype(np.uint32), n_outer, len(outer))


def vertex_normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Area-weighted normals, welded across vertices that share a position (seams)."""
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    acc = np.zeros_like(pos, dtype=np.float64)
    for c in range(3):
        np.add.at(acc, tri[:, c], fn)
    q = np.round(pos / 1e-4).astype(np.int64)
    _, grp = np.unique(q, axis=0, return_inverse=True)
    grp = grp.ravel()
    welded = np.zeros((int(grp.max()) + 1, 3))
    for c in range(3):
        welded[:, c] = np.bincount(grp, weights=acc[:, c])
    n = welded[grp]
    ln = np.linalg.norm(n, axis=1)
    # Where front and back meet at a sharp fold their normals cancel; fall back to the vertex's own
    # (unwelded) normal, and to the horizontal outward direction if even that is degenerate.
    acc_len = np.linalg.norm(acc, axis=1)
    weak = ln < 1e-3 * np.maximum(acc_len, 1e-12)
    n[weak] = acc[weak]
    radial = pos * np.array([1.0, 0.0, 1.0])
    still = np.linalg.norm(n, axis=1) < 1e-12
    n[still] = radial[still] + np.array([0.0, 0.0, 1e-6])
    return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)


@dataclass
class Posed:
    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    beta: np.ndarray  # (n_outer,) sleeve blend
    sleeve_s: np.ndarray
    chest_ease_m: float


def cap_neck_rise(pos: np.ndarray, profile: BodyProfile) -> None:
    """Squeeze everything above the shoulder seam so the top stays below the neck ceiling (in place).

    Collars, hoods and high necklines in a photo can rise 8-12 cm above the shoulder seam; on the body
    that lands on the chin/face. One smooth vertical squeeze (only above the seam, the same for every
    vertex) keeps the collar's look and the mesh's connectivity.
    """
    seam_y = profile.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M
    above_joint = NECK_CEILING_ABOVE_JOINT_M
    if profile.shoulder_rise_m > 0:
        above_joint = max(above_joint, profile.shoulder_rise_m + NECK_ABOVE_SHOULDER_M)
    ceiling_y = profile.torso_length_m + above_joint
    top_y = float(pos[:, 1].max())
    if top_y <= ceiling_y:
        return
    k = (ceiling_y - seam_y) / (top_y - seam_y)
    above = pos[:, 1] > seam_y
    pos[above, 1] = seam_y + (pos[above, 1] - seam_y) * k


def pose_geometry(
    panel: np.ndarray,
    indices: np.ndarray,
    params: TeeParams | TrouserParams | DressParams,
    profile: BodyProfile,
    thickness: float = DEFAULT_THICKNESS_M,
    max_ease_m: float = math.inf,
) -> Posed:
    """Positions + normals for every vertex from the panel attribute (generator and loader path).

    max_ease_m: tops only, fitted look on the wearer (see tshirt.FITTED_MAX_EASE_M)."""
    shell = (panel[:, 3] >= 16).astype(np.int64)
    n_outer = int(np.count_nonzero(shell == 0))
    if not np.all(shell[:n_outer] == 0) or not np.all(shell[n_outer:] == 1) or len(panel) != 2 * n_outer:
        raise ValueError("panel attribute does not follow the outer/inner vertex layout")
    xy = panel[:n_outer, :2].astype(np.float64)
    side = panel[:n_outer, 2].astype(np.float64)
    label = panel[:n_outer, 3].astype(np.int64)
    if isinstance(params, TrouserParams):
        wr = wrap_trousers(xy, side, params, profile)
    elif isinstance(params, DressParams):
        wr = wrap_dress(xy, side, params, profile)
    else:
        wr = wrap_tee(xy, side, params, profile, max_ease_m)
    pos = wr.positions.astype(np.float64)

    # Zip seams: pair each front seam vertex with the back vertex at the same 2D point.
    seam = label == LABEL_SEAM
    key = np.round(xy / 1e-6).astype(np.int64)
    f_idx = np.flatnonzero(seam & (side > 0))
    b_idx = np.flatnonzero(seam & (side < 0))
    b_lookup = {tuple(key[i]): i for i in b_idx}
    pairs = np.array(
        [(i, b_lookup[tuple(key[i])]) for i in f_idx if tuple(key[i]) in b_lookup], dtype=np.int64
    )
    if len(pairs):
        fp, bp = pos[pairs[:, 0]].copy(), pos[pairs[:, 1]].copy()
        zip_seams(fp, bp, np.ones(len(pairs), bool))
        pos[pairs[:, 0]], pos[pairs[:, 1]] = fp, bp

    if not isinstance(params, TrouserParams):
        cap_neck_rise(pos, profile)

    tri = indices.reshape(-1, 3).astype(np.int64)
    outer_tri = tri[np.all(tri < n_outer, axis=1)]
    n = vertex_normals(pos, outer_tri)
    full = np.concatenate([pos, pos - n * thickness]).astype(np.float32)
    normals = np.concatenate([n, -n]).astype(np.float32)
    return Posed(full, normals, wr.beta, wr.sleeve_s, wr.chest_ease_m)
