"""GPU garment rendering pass (1 VAO per garment, 2-bone vertex-shader skinning)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np

from tryon.body import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER, BodyProfile
from tryon.garments.mesh import GarmentMesh
from tryon.garments.skeleton import MAX_SHADER_BONES, GarmentRig, default_body_profile
from tryon.render.camera_math import to_gl_matrix_array

SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_LIGHT_DIR = (0.25, 0.65, 0.72)
_MIN_VIS = 0.30


@dataclass
class _GpuGarment:
    mesh: GarmentMesh
    color: tuple[float, float, float]
    vbo: moderngl.Buffer
    ibo: moderngl.Buffer
    vao: moderngl.VertexArray

    def release(self) -> None:
        self.vao.release()
        self.vbo.release()
        self.ibo.release()


class GarmentRenderPass:
    """Owns the garment shader, cached VAOs, and GarmentRig for zero-allocation per-frame draws."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self._ctx = ctx
        self._prog = ctx.program(
            vertex_shader=(SHADER_DIR / "garment.vert").read_text(encoding="utf-8"),
            fragment_shader=(SHADER_DIR / "garment.frag").read_text(encoding="utf-8"),
        )
        self._items: list[_GpuGarment] = []
        self._rig = GarmentRig(default_body_profile())

    @property
    def garment_count(self) -> int:
        return len(self._items)

    def set_outfit(
        self,
        garments: list[tuple[GarmentMesh, tuple[float, float, float]]],
        profile: BodyProfile,
    ) -> None:
        """Upload one VAO per garment (sorted by layer) and update the skinning bind rig."""
        self.clear()
        self._rig = GarmentRig(profile)
        for mesh, color in sorted(garments, key=lambda item: item[0].layer):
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
            self._items.append(_GpuGarment(mesh=mesh, color=color, vbo=vbo, ibo=ibo, vao=vao))

    def clear(self) -> None:
        for item in self._items:
            item.release()
        self._items.clear()

    def _should_draw(self, garment_type: str, vis: np.ndarray) -> bool:
        if garment_type == "pants":
            return min(float(vis[LEFT_HIP]), float(vis[RIGHT_HIP])) >= _MIN_VIS
        return min(float(vis[LEFT_SHOULDER]), float(vis[RIGHT_SHOULDER])) >= _MIN_VIS

    def render(
        self,
        proj_bytes: bytes,
        joints_cam: np.ndarray,
        vis: np.ndarray,
        brightness: float,
        ambient_tint: tuple[float, float, float],
        confidence: float,
    ) -> None:
        """Compute LBS bone matrices and draw all active garments in layer order."""
        if not self._items:
            return
        skin_mats = self._rig.compute_skin_matrices(joints_cam, visibility=vis)
        bones_bytes = to_gl_matrix_array(skin_mats, pad_to=MAX_SHADER_BONES)

        self._prog["u_proj"].write(proj_bytes)
        self._prog["u_bones"].write(bones_bytes)
        self._prog["u_brightness"].value = float(brightness)
        self._prog["u_ambient_tint"].value = ambient_tint
        self._prog["u_light_dir"].value = _LIGHT_DIR
        self._prog["u_alpha"].value = float(np.clip(confidence, 0.0, 1.0))

        for item in self._items:
            if not self._should_draw(item.mesh.garment_type, vis):
                continue
            self._prog["u_color"].value = item.color
            self._prog["u_normal_offset"].value = float(item.mesh.normal_offset_m)
            item.vao.render()

    def close(self) -> None:
        self.clear()
        self._prog.release()
