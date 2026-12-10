"""2D panel triangulation of a flat-lay silhouette, shared by the front and back panels.

Both panels use the SAME 2D vertices (front-photo frame), so their outline vertices land on the
same 3D seam positions after wrapping and can be zipped. Only the neck opening differs: the
front panel is cut below the front neckline, the back panel follows the silhouette.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tryon.reconstruct.landmarks import TeeLandmarks

LABEL_INTERIOR = 0
LABEL_SEAM = 1  # outline edge where front and back are sewn / folded together (zipped)
LABEL_HEM = 2
LABEL_NECK = 3
LABEL_CUFF_L = 4  # wearer's left sleeve opening
LABEL_CUFF_R = 5
LABEL_WAIST = 6  # trousers waistband opening
LABEL_LEG_HEM_L = 7  # wearer's left leg opening
LABEL_LEG_HEM_R = 8
OPEN_LABELS = (
    LABEL_HEM,
    LABEL_NECK,
    LABEL_CUFF_L,
    LABEL_CUFF_R,
    LABEL_WAIST,
    LABEL_LEG_HEM_L,
    LABEL_LEG_HEM_R,
)


@dataclass
class PanelMesh:
    points_px: np.ndarray  # (P, 2) float64, front-photo pixel coords
    labels: np.ndarray  # (P,) uint8 LABEL_*
    tri_front: np.ndarray  # (Tf, 3) int32 indices into points
    tri_back: np.ndarray  # (Tb, 3) int32
    spacing_px: float


def _resample_closed(contour: np.ndarray, step: float) -> np.ndarray:
    pts = np.vstack([contour, contour[:1]]).astype(np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(cum[-1] / step), 8)
    t = np.linspace(0.0, cum[-1], n, endpoint=False)
    return np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1)


# Front neck drop as a share of the neck width. A flat-lay photo shows the inside of the back and its
# label through the neck hole; the detected edge is often the label, which left them on the front.
MIN_FRONT_DROP = 0.48


def front_neckline_y(lm: TeeLandmarks, x: np.ndarray) -> np.ndarray:
    """Front neckline curve y(x) between the two HPS points: a rounded (elliptic) crew-neck U."""
    xl, yl = lm.hps_left
    xr, yr = lm.hps_right
    a = 0.5 * (xr - xl)
    c = 0.5 * (xl + xr)
    base = yl + (yr - yl) * (x - xl) / max(xr - xl, 1e-6)
    depth = max(lm.front_neck_y - 0.5 * (yl + yr), MIN_FRONT_DROP * (xr - xl))
    return base + depth * np.sqrt(np.clip(1.0 - ((x - c) / max(a, 1e-6)) ** 2, 0.0, 1.0))


def _path(n: int, i: int, j: int) -> np.ndarray:
    """Indices strictly between i and j along the shorter way round a closed loop of n points."""
    fwd = (j - i) % n
    if fwd <= n - fwd:
        return np.array([(i + k) % n for k in range(1, fwd)], dtype=np.int64)
    return np.array([(j + k) % n for k in range(1, n - fwd)], dtype=np.int64)


def path_between(n: int, i: int, j: int) -> np.ndarray:
    """Public alias of _path: contour indices strictly between i and j (shorter way round)."""
    return _path(n, i, j)


def mesh_outline(
    mask: np.ndarray, spacing_px: float, extra_fixed: np.ndarray | None = None, strict_edges: bool = False
) -> tuple[np.ndarray, int, np.ndarray]:
    """Triangulate a garment outline: (points, number of boundary points, triangles).

    Points = resampled outline (first nb), then `extra_fixed`, then an offset interior lattice.
    """
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("no outline contour")
    contour = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    boundary = _resample_closed(contour, spacing_px)
    nb = len(boundary)
    extra = np.zeros((0, 2)) if extra_fixed is None else np.asarray(extra_fixed, np.float64).reshape(-1, 2)

    # Interior lattice (offset rows -> near-equilateral triangles).
    h, w = mask.shape
    inner = cv2.erode(
        (mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(0.5 * spacing_px))
    )
    dy = spacing_px * 0.866
    grid = []
    for r, y in enumerate(np.arange(dy * 0.5, h, dy)):
        off = 0.5 * spacing_px if r % 2 else 0.0
        grid.extend((x, y) for x in np.arange(off, w, spacing_px) if inner[int(y), int(x)])
    grid_pts = np.asarray(grid, dtype=np.float64).reshape(-1, 2)
    fixed = np.vstack([boundary, extra])
    if len(grid_pts):
        d2 = ((grid_pts[:, None, :] - fixed[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        grid_pts = grid_pts[d2 > (0.55 * spacing_px) ** 2]
    points = np.vstack([boundary, extra, grid_pts])

    # Delaunay (OpenCV Subdiv2D), then keep triangles inside the silhouette.
    subdiv = cv2.Subdiv2D((-2, -2, w + 4, h + 4))
    # Subdiv2D stores float32: key the points by their exact float32 values. (Rounding the float64
    # values instead disagreed for some lattice columns and silently dropped their triangles.)
    pts32 = points.astype(np.float32)
    index_of: dict[tuple[float, float], int] = {}
    for i, (x, y) in enumerate(pts32):
        subdiv.insert((float(x), float(y)))
        index_of[(float(x), float(y))] = i
    tris = []
    for t in subdiv.getTriangleList():
        ids = []
        for k in range(3):
            key = (float(np.float32(t[2 * k])), float(np.float32(t[2 * k + 1])))
            if key not in index_of:
                break
            ids.append(index_of[key])
        if len(ids) == 3:
            tris.append(ids)
    tri = np.asarray(tris, dtype=np.int32)
    p = points[tri]
    cen = p.mean(axis=1)
    inside = (
        mask[
            np.clip(cen[:, 1].round().astype(int), 0, h - 1), np.clip(cen[:, 0].round().astype(int), 0, w - 1)
        ]
        > 0
    )
    edge = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2), axis=1)
    keep = inside & (edge < 2.4 * spacing_px)
    if strict_edges:
        # every edge midpoint must be on the garment (no triangle bridges a slit or a narrow gap)
        mids = 0.5 * (p + np.roll(p, 1, axis=1))
        mx = np.clip(mids[..., 0].round().astype(int), 0, w - 1)
        my = np.clip(mids[..., 1].round().astype(int), 0, h - 1)
        # ...except edges between neighbouring outline points: they ARE the outline. Along a concave
        # stretch (a dress waist) their midpoint lies just outside the mask, which used to drop the
        # triangle and leave a notch (see-through diamonds on the side seams of a dark dress).
        a, b = tri, np.roll(tri, 1, axis=1)
        outline_edge = (a < nb) & (b < nb) & (((a - b) % nb == 1) | ((b - a) % nb == 1))
        keep &= np.all((mask[my, mx] > 0) | outline_edge, axis=1)
    return points, nb, tri[keep].astype(np.int32)


def build_panel_mesh(mask: np.ndarray, lm: TeeLandmarks, spacing_px: float) -> PanelMesh:
    # Front neckline points (interior of the outline; boundary of the front panel only).
    xl, xr = lm.hps_left[0], lm.hps_right[0]
    # evenly spaced ALONG the curve: its ends are steep, and gaps there left holes in the mesh
    fine = np.linspace(xl, xr, 400)
    curve = np.stack([fine, front_neckline_y(lm, fine)], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    n_neck = max(int(arc[-1] / spacing_px), 6)
    nx = np.interp(np.linspace(0.0, arc[-1], n_neck + 1)[1:-1], arc, fine)
    neck_pts = np.stack([nx, front_neckline_y(lm, nx)], axis=1)
    points, nb, tri = mesh_outline(mask, spacing_px, neck_pts)
    boundary = points[:nb]

    # Front panel: drop triangles inside the front neck opening.
    cen = points[tri].mean(axis=1)
    in_neck_span = (cen[:, 0] > xl) & (cen[:, 0] < xr)
    above = cen[:, 1] < front_neckline_y(lm, cen[:, 0])
    tri_front = tri[~(in_neck_span & above)]
    tri_back = tri

    # Boundary labels along the outline.
    labels = np.zeros(len(points), dtype=np.uint8)
    labels[:nb] = LABEL_SEAM
    labels[nb : nb + len(neck_pts)] = LABEL_NECK

    def _nearest(pt: tuple[float, float]) -> int:
        return int(np.argmin(((boundary - np.asarray(pt)) ** 2).sum(axis=1)))

    labels[_path(nb, _nearest(lm.hem_left), _nearest(lm.hem_right))] = LABEL_HEM
    labels[_path(nb, _nearest(lm.hps_left), _nearest(lm.hps_right))] = LABEL_NECK
    # image-right sleeve = wearer's left on the front photo
    labels[_path(nb, _nearest(lm.sleeve_right.hem_top), _nearest(lm.sleeve_right.hem_bottom))] = LABEL_CUFF_L
    labels[_path(nb, _nearest(lm.sleeve_left.hem_top), _nearest(lm.sleeve_left.hem_bottom))] = LABEL_CUFF_R
    return PanelMesh(points, labels, tri_front.astype(np.int32), tri_back.astype(np.int32), float(spacing_px))
