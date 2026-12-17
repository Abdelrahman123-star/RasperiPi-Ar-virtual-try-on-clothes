"""GPU garment rendering pass (1 VAO per garment, 2-bone vertex-shader skinning)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import moderngl
import numpy as np

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyProfile,
    BodyShape,
)
from tryon.garments.cloth_sim import CLOTH_RINGS, CLOTH_SEGS, ClothProxySim, compute_arm_bend_factors
from tryon.garments.mesh import GarmentMesh, fabric_softness
from tryon.garments.skeleton import MAX_SHADER_BONES, GarmentRig, default_body_profile, sleeve_end_fraction
from tryon.garments.textures import MAX_TEXTURE_SIZE, GarmentTexture
from tryon.render.camera_math import to_gl_matrix_array
from tryon.render.shader_source import SHADER_DIR, load_shader

GarmentInput = (
    tuple[GarmentMesh, tuple[float, float, float]]
    | tuple[GarmentMesh, tuple[float, float, float], GarmentTexture | None]
)

_LIGHT_DIR = (0.25, 0.65, 0.72)
_MIN_VIS = 0.30
_MASK_RELEASE_DECAY = 0.45


def hang_directions(joints_cam: np.ndarray, vis: np.ndarray) -> list[tuple[float, float, float]]:
    """Unit directions of the left and right upper arm and of the torso (hips to shoulders).

    A part that is not clearly visible gets the neutral direction (arm hanging, torso upright), so a
    guessed joint never makes cloth move.
    """
    down, up = np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])
    out = []
    for shoulder, elbow in ((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW)):
        v = joints_cam[elbow] - joints_cam[shoulder]
        out.append(_unit(v, down) if min(vis[shoulder], vis[elbow]) >= 0.5 else down)
    ids = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
    torso = (joints_cam[ids[:2]].sum(axis=0) - joints_cam[ids[2:]].sum(axis=0)) / 2
    out.append(_unit(torso, up) if min(vis[i] for i in ids) >= 0.5 else up)
    return [(float(v[0]), float(v[1]), float(v[2])) for v in out]


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-4 else fallback


def smooth_person_mask(
    mask: np.ndarray,
    prev_smooth: np.ndarray | None,
    kernel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate, lightly feather, and apply fast-attack/gentle-release temporal smoothing.

    Fast attack (``maximum(blurred, decay * prev)``) prevents the mask from lagging behind
    the forward-predicted garment and slicing the leading edge during movement.
    """
    arr_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
    dilated = cv2.dilate(arr_u8, kernel, iterations=1)
    blurred = cv2.GaussianBlur(dilated, (3, 3), 0.9).astype(np.float32)
    if prev_smooth is None or prev_smooth.shape != blurred.shape:
        smooth = blurred
    else:
        smooth = np.maximum(blurred, _MASK_RELEASE_DECAY * prev_smooth)
    out_u8 = np.ascontiguousarray(np.clip(smooth, 0.0, 255.0), dtype=np.uint8)
    return smooth, out_u8


@dataclass
class _GpuGarment:
    mesh: GarmentMesh
    color: tuple[float, float, float]
    rig: GarmentRig
    vbo: moderngl.Buffer
    ibo: moderngl.Buffer
    vao: moderngl.VertexArray
    tex: moderngl.Texture | None = None
    normal_tex: moderngl.Texture | None = None
    orm_tex: moderngl.Texture | None = None
    tex_bytes: int = 0
    y_min: float = -0.1
    y_max: float = 0.5
    sleeve_end: float = 0.0

    texture_key: tuple | None = None  # (texture name, source file): same garment, same pictures

    def release(self, keep_textures: bool = False) -> None:
        self.vao.release()
        self.vbo.release()
        self.ibo.release()
        if keep_textures:
            return
        if self.tex is not None:
            self.tex.release()
        if self.normal_tex is not None:
            self.normal_tex.release()
        if self.orm_tex is not None:
            self.orm_tex.release()


class GarmentRenderPass:
    """Owns the garment shader, cached VAOs, and GarmentRig for zero-allocation per-frame draws."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self._ctx = ctx
        self._prog = ctx.program(
            vertex_shader=load_shader("garment.vert", ctx.version_code, SHADER_DIR),
            fragment_shader=load_shader("garment.frag", ctx.version_code, SHADER_DIR),
        )
        self._items: list[_GpuGarment] = []
        # Diagnostics for the session summary, per garment type: draws vs skips (part not visible).
        self.draw_counts: dict[str, list[int]] = {}
        self._rig = GarmentRig(default_body_profile())
        self._mask_tex: moderngl.Texture | None = None
        self._front_tex: moderngl.Texture | None = None
        self.use_front_mask = False
        self._mask_size: tuple[int, int] = (0, 0)
        self._last_mask_id: int = -1
        self._smooth_mask: np.ndarray | None = None
        self._mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        # Lightweight 8x12 Verlet proxy-cage cloth simulator uploaded as a tiny 12x8 RGB32F texture.
        self._cloth_sim = ClothProxySim(rings=CLOTH_RINGS, segs=CLOTH_SEGS)
        self._cloth_tex = ctx.texture((CLOTH_SEGS, CLOTH_RINGS), 3, dtype="f4")
        self._cloth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._cloth_tex.repeat_x = True
        self._cloth_tex.repeat_y = False
        self._cloth_tex.write(self._cloth_sim.disp.tobytes())

    @property
    def garment_count(self) -> int:
        return len(self._items)

    @property
    def sleeve_end(self) -> float:
        """Where the longest worn sleeve stops, in upper-arm lengths from the shoulder."""
        return max((item.sleeve_end for item in self._items), default=0.0)

    @property
    def has_long_sleeves(self) -> bool:
        return any(item.mesh.garment_type in ("longsleeve", "hoodie", "jacket") for item in self._items)

    @property
    def total_texture_bytes(self) -> int:
        return sum(item.tex_bytes for item in self._items)

    def _upload_rgb_map(self, rgb: np.ndarray | None, name: str) -> tuple[moderngl.Texture | None, int]:
        if rgb is None:
            return None, 0
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if w > MAX_TEXTURE_SIZE or h > MAX_TEXTURE_SIZE:
            raise ValueError(f"Texture {name} ({w}x{h}) exceeds {MAX_TEXTURE_SIZE}px budget")
        # Flip vertically once on upload so row 0 of PNG maps to v=1.0 (top/collar).
        flipped = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
        tex = self._ctx.texture((w, h), 3, data=flipped.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = True
        tex.repeat_y = False
        return tex, int(flipped.nbytes)

    def _upload_pbr_textures(
        self, gtex: GarmentTexture | None
    ) -> tuple[moderngl.Texture | None, moderngl.Texture | None, moderngl.Texture | None, int]:
        if gtex is None:
            return None, None, None, 0
        albedo, b_a = self._upload_rgb_map(gtex.rgb, gtex.name)
        nrm, b_n = self._upload_rgb_map(gtex.normal_rgb, f"{gtex.name}_normal")
        orm, b_o = self._upload_rgb_map(gtex.orm_rgb, f"{gtex.name}_orm")
        return albedo, nrm, orm, b_a + b_n + b_o

    def set_outfit(
        self,
        garments: Sequence[GarmentInput],
        profile: BodyProfile,
        keep_textures: bool = False,
    ) -> None:
        """Upload one VAO (and optional mipmapped texture) per garment sorted by layer.

        keep_textures: the same garments refitted to a new body; their pictures are already on the GPU
        (re-uploading them took most of a 20-36 ms refit hand-over)."""
        reuse = {item.texture_key: item for item in self._items if keep_textures and item.texture_key}
        for item in self._items:
            item.release(keep_textures=item.texture_key in reuse)
        self._items.clear()
        self._rig = GarmentRig(profile)
        normalized: list[tuple[GarmentMesh, tuple[float, float, float], GarmentTexture | None]] = []
        for entry in garments:
            if len(entry) == 3:
                normalized.append((entry[0], entry[1], entry[2]))
            else:
                normalized.append((entry[0], entry[1], None))
        for mesh, color, gtex in sorted(normalized, key=lambda item: item[0].layer):
            vbo = self._ctx.buffer(mesh.pack_interleaved().tobytes())
            ibo = self._ctx.buffer(mesh.indices.astype(np.uint32).tobytes())
            vao = self._ctx.vertex_array(
                self._prog,
                [
                    (
                        vbo,
                        "3f 3f 2f 2f 2f 1f",
                        "in_pos",
                        "in_normal",
                        "in_uv",
                        "in_bone_ids",
                        "in_bone_weights",
                        "in_ao",
                    )
                ],
                index_buffer=ibo,
            )
            rig = GarmentRig(profile, bind_arm_angle_deg=mesh.bind_arm_angle_deg)
            key = (gtex.name, str(gtex.cache_path)) if gtex is not None and gtex.cache_path else None
            old = reuse.pop(key, None)
            if old is not None:
                tex, nrm_tex, orm_tex, tex_bytes = old.tex, old.normal_tex, old.orm_tex, old.tex_bytes
            else:
                tex, nrm_tex, orm_tex, tex_bytes = self._upload_pbr_textures(gtex)
            self._items.append(
                _GpuGarment(
                    mesh=mesh,
                    color=color,
                    rig=rig,
                    vbo=vbo,
                    ibo=ibo,
                    vao=vao,
                    tex=tex,
                    normal_tex=nrm_tex,
                    orm_tex=orm_tex,
                    tex_bytes=tex_bytes,
                    texture_key=key,
                    y_min=float(mesh.positions[:, 1].min()),
                    y_max=float(mesh.positions[:, 1].max()),
                    sleeve_end=sleeve_end_fraction(
                        mesh.positions, mesh.bone_ids, mesh.bone_weights, profile, mesh.bind_arm_angle_deg
                    ),
                )
            )
        for unused in reuse.values():  # kept for reuse but not in the new outfit
            for t in (unused.tex, unused.normal_tex, unused.orm_tex):
                if t is not None:
                    t.release()

    def clear(self) -> None:
        for item in self._items:
            item.release()
        self._items.clear()

    def _should_draw(self, garment_type: str, vis: np.ndarray) -> bool:
        if garment_type in ("pants", "shorts"):
            # Hips are enough: knees below the frame (close to a laptop camera) are posed hanging
            # straight down by GarmentRig._sanitize_low_vis_limbs. Requiring a visible knee hid the
            # jeans in 39 % of frames of a live session.
            return min(float(vis[LEFT_HIP]), float(vis[RIGHT_HIP])) >= 0.45
        # One clearly visible shoulder is enough: when the user turns sideways the far shoulder is
        # hidden behind the body and its visibility drops, which used to erase the whole top.
        return max(float(vis[LEFT_SHOULDER]), float(vis[RIGHT_SHOULDER])) >= _MIN_VIS

    def _upload_mask(self, mask: np.ndarray | None) -> bool:
        if mask is None or mask.ndim != 2 or mask.size == 0:
            return False
        mh, mw = mask.shape
        if self._mask_tex is None or self._mask_size != (mw, mh):
            if self._mask_tex is not None:
                self._mask_tex.release()
            self._mask_tex = self._ctx.texture((mw, mh), 1, alignment=1)
            self._mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._mask_tex.repeat_x = False
            self._mask_tex.repeat_y = False
            self._mask_size = (mw, mh)
            self._last_mask_id = -1
        mid = id(mask)
        if mid != self._last_mask_id:
            self._smooth_mask, out_u8 = smooth_person_mask(mask, self._smooth_mask, self._mask_kernel)
            self._mask_tex.write(out_u8.tobytes())
            self._last_mask_id = mid
        return True

    def reset_motion(self) -> None:
        self._cloth_sim.reset()

    def set_front_mask(self, mask: np.ndarray | None) -> None:
        """Pixels where a real arm/hand is in front (from depth); None = no information."""
        self.use_front_mask = mask is not None
        if mask is None:
            return
        h, w = mask.shape
        if self._front_tex is None or self._front_tex.size != (w, h):
            if self._front_tex is not None:
                self._front_tex.release()
            self._front_tex = self._ctx.texture((w, h), 1, alignment=1)
            self._front_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._front_tex.repeat_x = False
            self._front_tex.repeat_y = False
        self._front_tex.write(np.ascontiguousarray(mask).tobytes())

    def render(
        self,
        proj_bytes: bytes,
        joints_cam: np.ndarray,
        vis: np.ndarray,
        brightness: float,
        ambient_tint: tuple[float, float, float],
        confidence: float,
        person_mask: np.ndarray | None = None,
        use_mask_clipping: bool = False,
        light_dir: tuple[float, float, float] | None = None,
        black_floor: float = 0.05,
        white_ceil: float = 0.96,
        frame_seed: float = 0.0,
        env_tex: moderngl.Texture | None = None,
        light_tex: moderngl.Texture | None = None,
        fold_tex: moderngl.Texture | None = None,
        body_shape: BodyShape | None = None,
    ) -> None:
        """Step cloth proxy cage, compute DQS bone matrices, and draw contact shadows + garments."""
        if not self._items:
            return
        has_mask = use_mask_clipping and self._upload_mask(person_mask)
        if has_mask and self._mask_tex is not None:
            self._mask_tex.use(location=1)
            self._prog["u_person_mask"].value = 1
            self._prog["u_use_mask"].value = 1.0
        else:
            self._prog["u_use_mask"].value = 0.0

        if self.use_front_mask and self._front_tex is not None:
            self._front_tex.use(location=7)
            self._prog["u_front_mask"].value = 7
            self._prog["u_use_front"].value = 1.0
        else:
            self._prog["u_use_front"].value = 0.0

        # Step 96-particle Verlet cloth cage (<0.5 ms) and upload tiny 1.1 KB displacement grid.
        cloth_disp = self._cloth_sim.step(joints_cam, time.perf_counter())
        self._cloth_tex.write(np.ascontiguousarray(cloth_disp, dtype=np.float32).tobytes())
        self._cloth_tex.use(location=5)
        self._prog["u_cloth_tex"].value = 5

        if env_tex is not None:
            env_tex.use(location=6)
            self._prog["u_env_tex"].value = 6
            self._prog["u_has_env"].value = 1.0
        else:
            self._prog["u_has_env"].value = 0.0

        if light_tex is not None:
            light_tex.use(location=8)
            self._prog["u_light_map"].value = 8
            self._prog["u_has_light_map"].value = 1.0
        else:
            self._prog["u_has_light_map"].value = 0.0

        if fold_tex is not None:
            fold_tex.use(location=9)
            self._prog["u_fold_map"].value = 9
            self._prog["u_has_fold_map"].value = 1.0
        else:
            self._prog["u_has_fold_map"].value = 0.0

        self._prog["u_proj"].write(proj_bytes)
        self._prog["u_brightness"].value = float(brightness)
        self._prog["u_ambient_tint"].value = ambient_tint
        self._prog["u_light_dir"].value = light_dir or _LIGHT_DIR
        self._prog["u_alpha"].value = float(np.clip(confidence, 0.0, 1.0))
        self._prog["u_black_floor"].value = float(black_floor)
        self._prog["u_white_ceil"].value = float(white_ceil)
        self._prog["u_frame_seed"].value = float(frame_seed)
        self._prog["u_bend_factors"].value = compute_arm_bend_factors(joints_cam, vis)
        for name, value in zip(
            ("u_arm_l", "u_arm_r", "u_torso_up"), hang_directions(joints_cam, vis), strict=True
        ):
            self._prog[name].value = value

        for item in self._items:
            counts = self.draw_counts.setdefault(item.mesh.garment_type, [0, 0])
            if not self._should_draw(item.mesh.garment_type, vis):
                counts[1] += 1
                continue
            counts[0] += 1
            skin_mats = item.rig.compute_skin_matrices(joints_cam, visibility=vis)
            self._prog["u_bones"].write(to_gl_matrix_array(skin_mats, pad_to=MAX_SHADER_BONES))
            self._prog["u_color"].value = item.color
            self._prog["u_hem_y_bounds"].value = (item.y_min, item.y_max)
            self._prog["u_use_cloth"].value = 1.0 if item.mesh.layer > 0 else 0.0
            self._prog["u_softness"].value = fabric_softness(item.mesh.garment_type)
            if body_shape is not None and item.mesh.garment_type not in ("pants", "shorts"):
                self._prog["u_shape"].value = (
                    body_shape.chest_scale,
                    body_shape.waist_scale,
                    body_shape.hip_scale,
                    body_shape.confidence,
                )
            else:
                self._prog["u_shape"].value = (1.0, 1.0, 1.0, 0.0)

            # Main PBR garment pass (no expanded-silhouette halo onto background walls).
            self._prog["u_shadow_pass"].value = 0.0
            self._prog["u_normal_offset"].value = float(item.mesh.normal_offset_m)
            if item.tex is not None:
                item.tex.use(location=2)
                self._prog["u_albedo_tex"].value = 2
                self._prog["u_has_tex"].value = 1.0
            else:
                self._prog["u_has_tex"].value = 0.0
            if item.normal_tex is not None:
                item.normal_tex.use(location=3)
                self._prog["u_normal_tex"].value = 3
                self._prog["u_has_normal"].value = 1.0
            else:
                self._prog["u_has_normal"].value = 0.0
            if item.orm_tex is not None:
                item.orm_tex.use(location=4)
                self._prog["u_orm_tex"].value = 4
                self._prog["u_has_orm"].value = 1.0
            else:
                self._prog["u_has_orm"].value = 0.0
            item.vao.render()

    def close(self) -> None:
        self.clear()
        if self._mask_tex is not None:
            self._mask_tex.release()
            self._mask_tex = None
        if self._front_tex is not None:
            self._front_tex.release()
            self._front_tex = None
        self._cloth_tex.release()
        self._prog.release()
