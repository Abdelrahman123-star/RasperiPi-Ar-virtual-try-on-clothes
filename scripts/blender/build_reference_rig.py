"""Build the HALO reference rig (.blend + .glb) inside Blender from the exported runtime spec.

Runs INSIDE Blender (tested with Blender 5.2.3 LTS), never in the project venv:

    blender --background --factory-startup --python scripts/blender/build_reference_rig.py -- \
        --spec assets/blender/halo_reference_rig_spec.json --out-dir assets/blender

The spec JSON comes from `scripts/blender/export_rig_spec.py`, which reads the production
skeleton code. This script adds no bones and renames nothing: bone names, head/tail
positions and local axes are copied 1:1 from the spec.

Axis conversion: runtime (x, y, z) [Y-up, +Z toward camera] -> Blender (x, -z, y) [Z-up,
character faces -Y]. The glTF exporter's default +Y-up conversion maps it back exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

RIG_NAME = "HALO_Rig"  # must not contain "arm": the runtime loader's role heuristic matches substrings
PROXY_NAME = "HALO_Body_Proxy"
BL_FORWARD = Vector((0.0, -1.0, 0.0))  # runtime +Z (toward camera) in Blender space


def rt_to_bl(p) -> Vector:
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / max(e1 - e0, 1e-9), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------------------
# Proxy body geometry (runtime coordinates, meters). Weights: list of (bone_name, weight),
# at most 2 per vertex, summing to 1 - the same limit the runtime shader uses.
# --------------------------------------------------------------------------------------
class MeshBuilder:
    def __init__(self) -> None:
        self.verts: list[Vector] = []
        self.weights: list[list[tuple[str, float]]] = []
        self.faces: list[tuple[int, ...]] = []

    def _add_grid(self, rings: list[list[Vector]], ring_weights: list[list[tuple[str, float]]]) -> None:
        """Connect rings (each `seg` verts, closed loop) and close both ends with a fan cap."""
        base = len(self.verts)
        seg = len(rings[0])
        for ring, w in zip(rings, ring_weights, strict=True):
            for v in ring:
                self.verts.append(v)
                self.weights.append(_norm(w))
        for r in range(len(rings) - 1):
            for s in range(seg):
                a = base + r * seg + s
                b = base + r * seg + (s + 1) % seg
                c = base + (r + 1) * seg + (s + 1) % seg
                d = base + (r + 1) * seg + s
                self.faces.append((a, b, c, d))
        # Pole caps.
        for ring_idx, flip in ((0, True), (len(rings) - 1, False)):
            ring = rings[ring_idx]
            centre = sum(ring, Vector()) / seg
            ci = len(self.verts)
            self.verts.append(centre)
            self.weights.append(_norm(ring_weights[ring_idx]))
            off = base + ring_idx * seg
            for s in range(seg):
                tri = (off + s, off + (s + 1) % seg, ci)
                self.faces.append(tri[::-1] if flip else tri)


def _norm(w: list[tuple[str, float]]) -> list[tuple[str, float]]:
    w = [(n, x) for n, x in w if x > 1e-4]
    w = sorted(w, key=lambda nx: -nx[1])[:2]
    total = sum(x for _, x in w) or 1.0
    return [(n, x / total) for n, x in w]


def _perp_basis(d: Vector) -> tuple[Vector, Vector]:
    """Basis (u, v) perpendicular to d with v as close as possible to runtime forward (+Z)."""
    fwd = Vector((0.0, 0.0, 1.0))
    if abs(d.dot(fwd)) > 0.95:
        fwd = Vector((0.0, -1.0, 0.0))
    v = (fwd - d * d.dot(fwd)).normalized()
    u = v.cross(d).normalized()
    return u, v


def capsule(mb: MeshBuilder, a, b, r0: float, r1: float, weight_fn, seg: int = 16, rings: int = 10) -> None:
    """Tapered capsule from a to b (runtime coords) with hemispherical end caps."""
    a, b = Vector(a), Vector(b)
    axis = b - a
    length = axis.length
    d = axis / length
    u, v = _perp_basis(d)
    ring_pts: list[list[Vector]] = []
    ring_w: list[list[tuple[str, float]]] = []
    cap = 4
    params: list[tuple[float, float, float]] = []  # (t along bone in [0,1], axial offset, radius scale)
    for k in range(cap, 0, -1):
        ang = (math.pi / 2) * k / (cap + 1)
        params.append((0.0, -r0 * math.sin(ang), math.cos(ang)))
    params.extend((k / rings, 0.0, 1.0) for k in range(rings + 1))
    for k in range(1, cap + 1):
        ang = (math.pi / 2) * k / (cap + 1)
        params.append((1.0, r1 * math.sin(ang), math.cos(ang)))
    for t, ax_off, rs in params:
        r = (r0 + (r1 - r0) * t) * rs
        c = a + axis * t + d * ax_off
        ring_pts.append(
            [
                c + (u * math.cos(2 * math.pi * s / seg) + v * math.sin(2 * math.pi * s / seg)) * r
                for s in range(seg)
            ]
        )
        ring_w.append(weight_fn(t))
    mb._add_grid([[rt_to_bl(p) for p in ring] for ring in ring_pts], ring_w)


def ellipsoid(mb: MeshBuilder, centre, radii, weight, seg: int = 20, rings: int = 14) -> None:
    c = Vector(centre)
    ring_pts = []
    for k in range(1, rings):
        phi = math.pi * k / rings  # 0 = top
        y = math.cos(phi)
        s = math.sin(phi)
        ring = []
        for j in range(seg):
            th = 2 * math.pi * j / seg
            ring.append(c + Vector((radii[0] * s * math.cos(th), radii[1] * y, radii[2] * s * math.sin(th))))
        ring_pts.append([rt_to_bl(p) for p in ring])
    # rings run top -> bottom; _add_grid's first cap is flipped, so reverse for outward normals
    ring_pts.reverse()
    mb._add_grid(ring_pts, [weight] * len(ring_pts))


def torso(mb: MeshBuilder, y_bot: float, y_top: float, seg: int = 28, rings: int = 22) -> None:
    """Elliptical torso loft along +Y; pelvis -> spine weights follow the runtime's torso blend."""
    # (normalised height, half width X, half depth Z) control points.
    prof = [
        (0.0, 0.165, 0.105),
        (0.18, 0.168, 0.108),
        (0.42, 0.142, 0.095),
        (0.70, 0.168, 0.110),
        (0.86, 0.180, 0.105),
        (0.95, 0.130, 0.080),
        (1.0, 0.062, 0.058),
    ]

    def at(t: float) -> tuple[float, float]:
        for (t0, x0, z0), (t1, x1, z1) in zip(prof, prof[1:], strict=False):
            if t <= t1:
                f = smoothstep(t0, t1, t)
                return x0 + (x1 - x0) * f, z0 + (z1 - z0) * f
        return prof[-1][1], prof[-1][2]

    ring_pts, ring_w = [], []
    for k in range(rings + 1):
        t = k / rings
        y = y_bot + (y_top - y_bot) * t
        rx, rz = at(t)
        ring = [
            Vector((rx * math.cos(2 * math.pi * s / seg), y, -0.01 + rz * math.sin(2 * math.pi * s / seg)))
            for s in range(seg)
        ]
        ring_pts.append([rt_to_bl(p) for p in ring])
        w_sp = smoothstep(0.15, 0.68, t)
        ring_w.append([("pelvis", 1.0 - w_sp), ("spine", w_sp)])
    mb._add_grid(ring_pts, ring_w)


def limb_weights(root_parent: str, bone: str, child: str | None, root_share: float = 0.5):
    def fn(t: float) -> list[tuple[str, float]]:
        w_root = root_share * (1.0 - smoothstep(0.0, 0.3, t))
        if w_root > 1e-4:
            return [(bone, 1.0 - w_root), (root_parent, w_root)]
        if child is not None:
            w_child = 0.5 * smoothstep(0.75, 1.0, t)
            return [(bone, 1.0 - w_child), (child, w_child)]
        return [(bone, 1.0)]

    return fn


def build_proxy(spec: dict) -> MeshBuilder:
    lm = {k: Vector(v) for k, v in spec["landmarks"].items()}
    mb = MeshBuilder()
    sh_y = lm["left_shoulder"].y
    torso(mb, y_bot=-0.10, y_top=sh_y + 0.06)
    # Neck: shoulder centre up toward the head, spine -> neck blend.
    capsule(
        mb,
        (0.0, sh_y, -0.01),
        (0.0, sh_y + 0.12, 0.015),
        0.055,
        0.050,
        lambda t: [("neck", smoothstep(0.0, 0.5, t)), ("spine", 1.0 - smoothstep(0.0, 0.5, t))],
    )
    ellipsoid(mb, (0.0, sh_y + 0.21, 0.025), (0.075, 0.11, 0.095), [("neck", 1.0)])
    for side in ("l", "r"):
        full = "left" if side == "l" else "right"
        sh, el, wr = lm[f"{full}_shoulder"], lm[f"{full}_elbow"], lm[f"{full}_wrist"]
        hip, kn, an = lm[f"{full}_hip"], lm[f"{full}_knee"], lm[f"{full}_ankle"]
        capsule(mb, sh, el, 0.048, 0.040, limb_weights("spine", f"{side}_upper_arm", f"{side}_forearm"))
        capsule(mb, el, wr, 0.039, 0.030, lambda t, s=side: _forearm_w(s, t))
        hand_dir = (wr - el).normalized()
        capsule(
            mb,
            wr + hand_dir * 0.02,
            wr + hand_dir * 0.16,
            0.030,
            0.026,
            lambda t, s=side: [(f"{s}_forearm", 1.0)],
            seg=12,
            rings=4,
        )
        capsule(mb, hip, kn, 0.085, 0.055, limb_weights("pelvis", f"{side}_thigh", f"{side}_shin"))
        capsule(mb, kn, an, 0.052, 0.036, lambda t, s=side: _shin_w(s, t))
        capsule(
            mb,
            an + Vector((0.0, -0.03, -0.03)),
            an + Vector((0.0, -0.06, 0.15)),
            0.035,
            0.030,
            lambda t, s=side: [(f"{s}_shin", 1.0)],
            seg=12,
            rings=4,
        )
    return mb


def _forearm_w(side: str, t: float) -> list[tuple[str, float]]:
    w_up = 0.5 * (1.0 - smoothstep(0.0, 0.25, t))
    return [(f"{side}_forearm", 1.0 - w_up), (f"{side}_upper_arm", w_up)]


def _shin_w(side: str, t: float) -> list[tuple[str, float]]:
    w_up = 0.5 * (1.0 - smoothstep(0.0, 0.25, t))
    return [(f"{side}_shin", 1.0 - w_up), (f"{side}_thigh", w_up)]


# --------------------------------------------------------------------------------------
# Blender scene
# --------------------------------------------------------------------------------------
def build_scene(spec: dict) -> tuple[bpy.types.Object, bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "CENTIMETERS"

    ref_col = bpy.data.collections.new("HALO_Reference")
    scene.collection.children.link(ref_col)
    scene.collection.children.link(bpy.data.collections.new("Garment_Work"))

    arm_data = bpy.data.armatures.new(RIG_NAME)
    arm_data.display_type = "OCTAHEDRAL"
    arm_data.show_axes = True
    arm_data.show_names = True
    rig = bpy.data.objects.new(RIG_NAME, arm_data)
    rig.show_in_front = True
    ref_col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig

    bpy.ops.object.mode_set(mode="EDIT")
    ebones = {}
    for b in spec["bones"]:
        eb = arm_data.edit_bones.new(b["name"])
        eb.head = rt_to_bl(b["head"])
        eb.tail = rt_to_bl(b["tail"])
        eb.align_roll(BL_FORWARD)  # bone local Z = runtime forward (+Z), X = Y x Z, like compute_bone_frames
        eb.use_deform = True
        ebones[b["name"]] = eb
    for b in spec["bones"]:
        parent = b["blender_parent"]
        if parent is not None:
            eb = ebones[b["name"]]
            eb.parent = ebones[parent]
            eb.use_connect = (eb.head - ebones[parent].tail).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")

    rig["halo_bind_arm_angle_deg"] = float(spec["bind_arm_angle_deg"])
    rig["halo_units"] = "meters; origin = hip centre"
    rig["halo_spec_source"] = spec["source"]

    mb = build_proxy(spec)
    mesh = bpy.data.meshes.new(PROXY_NAME)
    mesh.from_pydata([tuple(v) for v in mb.verts], [], mb.faces)
    mesh.validate()
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True
    proxy = bpy.data.objects.new(PROXY_NAME, mesh)
    ref_col.objects.link(proxy)
    groups = {b["name"]: proxy.vertex_groups.new(name=b["name"]) for b in spec["bones"]}
    for vi, wlist in enumerate(mb.weights):
        for name, w in wlist:
            groups[name].add([vi], w, "REPLACE")
    proxy.parent = rig
    mod = proxy.modifiers.new("Armature", "ARMATURE")  # modifier name is not exported to glTF
    mod.object = rig

    mat = bpy.data.materials.new("HALO_Proxy_Skin")
    mat.diffuse_color = (0.72, 0.62, 0.55, 1.0)
    mesh.materials.append(mat)

    txt = bpy.data.texts.new("README_HALO")
    txt.write(
        "HALO reference rig - generated, do not edit bones by hand.\n"
        "Source of truth: src/tryon/garments/skeleton.py (via scripts/blender/export_rig_spec.py).\n"
        f"Bind arm angle: {spec['bind_arm_angle_deg']} deg from vertical.\n"
        "Units: meters. Origin: hip centre.\n"
        "Character faces -Y (Blender front view). Character's left = +X.\n"
        "Model garments in the 'Garment_Work' collection; export ONLY the garment mesh.\n"
        "See docs/BLENDER_GARMENT_GUIDE.md.\n"
    )
    return rig, proxy


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default="halo_reference_rig")
    args = ap.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    rig, proxy = build_scene(spec)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    glb = (args.out_dir / f"{args.name}.glb").resolve()
    blend = (args.out_dir / f"{args.name}.blend").resolve()

    bpy.ops.export_scene.gltf(
        filepath=str(glb),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_influence_nb=4,
        export_def_bones=False,
        export_rest_position_armature=True,
        export_animations=False,
        export_morph=False,
        export_extras=True,
        export_materials="EXPORT",
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    print(
        f"HALO_RIG_OK bones={len(rig.data.bones)} proxy_verts={len(proxy.data.vertices)} "
        f"proxy_faces={len(proxy.data.polygons)} glb={glb} blend={blend}"
    )
    return 0


if __name__ == "__main__":
    main()
