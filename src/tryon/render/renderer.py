"""moderngl + GLFW renderer (Phase 2 core: video quad, depth-only occluders, 3D debug capsules)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import glfw
import moderngl
import numpy as np

from tryon.body import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
    BodyProfile,
    BodyState,
)
from tryon.render.camera_math import (
    compute_fold_map,
    compute_frame_ambient_rgb,
    compute_frame_black_white_levels,
    compute_frame_light_dir,
    compute_frame_luminance,
    compute_light_map,
    perspective_matrix,
    place_body_joints_in_camera_space,
    segment_transform_matrix,
    sphere_transform_matrix,
    to_gl_matrix,
    unproject_joint_at_depth,
)
from tryon.render.garment_pass import GarmentInput, GarmentRenderPass
from tryon.render.primitives import MeshData, build_capsule_mesh, build_fullscreen_quad, build_sphere_mesh
from tryon.render.shader_source import load_shader

log = logging.getLogger(__name__)


# (joint_a, joint_b, radius_key, RGB color in [0..1])
_LIMB_SPECS: tuple[tuple[int, int, str, tuple[float, float, float]], ...] = (
    (LEFT_SHOULDER, LEFT_ELBOW, "upper_arm", (0.95, 0.55, 0.18)),
    (RIGHT_SHOULDER, RIGHT_ELBOW, "upper_arm", (0.95, 0.55, 0.18)),
    (LEFT_ELBOW, LEFT_WRIST, "forearm", (0.98, 0.80, 0.25)),
    (RIGHT_ELBOW, RIGHT_WRIST, "forearm", (0.98, 0.80, 0.25)),
    (LEFT_HIP, LEFT_KNEE, "thigh", (0.35, 0.45, 0.90)),
    (RIGHT_HIP, RIGHT_KNEE, "thigh", (0.35, 0.45, 0.90)),
    (LEFT_KNEE, LEFT_ANKLE, "shin", (0.25, 0.72, 0.92)),
    (RIGHT_KNEE, RIGHT_ANKLE, "shin", (0.25, 0.72, 0.92)),
)

_TORSO_COLOR = (0.16, 0.68, 0.72)
_HEAD_COLOR = (0.78, 0.78, 0.82)
_LIGHT_DIR = (0.25, 0.65, 0.72)
_MIN_JOINT_VIS = 0.30


def compute_cover_viewport(fb_w: int, fb_h: int, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Centered (x, y, w, h) viewport that fills (fb_w, fb_h); what sticks out is cropped by the GPU."""
    if min(fb_w, fb_h, frame_w, frame_h) <= 0:
        return (0, 0, max(fb_w, 0), max(fb_h, 0))
    scale = max(fb_w / frame_w, fb_h / frame_h)
    vp_w, vp_h = round(frame_w * scale), round(frame_h * scale)
    return ((fb_w - vp_w) // 2, (fb_h - vp_h) // 2, vp_w, vp_h)


def compute_aspect_viewport(fb_w: int, fb_h: int, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Return a centered (x, y, w, h) viewport preserving frame_w/frame_h inside (fb_w, fb_h)."""
    if fb_w <= 0 or fb_h <= 0:
        return (0, 0, max(fb_w, 0), max(fb_h, 0))
    if frame_w <= 0 or frame_h <= 0:
        return (0, 0, fb_w, fb_h)
    target_aspect = frame_w / frame_h
    fb_aspect = fb_w / fb_h
    if abs(fb_aspect - target_aspect) < 1e-3:
        return (0, 0, fb_w, fb_h)
    if fb_aspect > target_aspect:
        vp_h = fb_h
        vp_w = max(1, int(round(fb_h * target_aspect)))
        vp_x = (fb_w - vp_w) // 2
        return (vp_x, 0, vp_w, vp_h)
    vp_w = fb_w
    vp_h = max(1, int(round(fb_w / target_aspect)))
    vp_y = (fb_h - vp_h) // 2
    return (0, vp_y, vp_w, vp_h)


@dataclass(frozen=True)
class CapsuleRadii:
    """Debug and occluder capsule radii in meters."""

    torso_x: float = 0.15
    torso_z: float = 0.09
    upper_arm: float = 0.048
    forearm: float = 0.040
    thigh: float = 0.072
    shin: float = 0.052
    head: float = 0.105


@dataclass(frozen=True)
class RenderConfig:
    """Renderer startup parameters."""

    width: int = 1280
    height: int = 720
    fullscreen: bool = False
    vsync: bool = True
    fov_horizontal_deg: float = 70.0
    near_m: float = 0.1
    far_m: float = 20.0
    mask_clipping: bool = False
    occluder_scale: float = 0.92
    radii: CapsuleRadii = CapsuleRadii()
    visible: bool = True
    title: str = "AR Virtual Try-On Mirror - Phase 2 Renderer"


class Renderer(Protocol):
    """Minimal renderer interface so the graphics backend can be swapped if needed."""

    def render_frame(self, frame_id: int, frame_bgr: np.ndarray, state: BodyState | None) -> None:
        """Draw the camera background and 3D scene for one display frame."""
        ...

    def poll_events(self) -> None:
        """Process window/input events."""
        ...

    def should_close(self) -> bool:
        """Return True if the user requested closing the window."""
        ...

    def pop_actions(self) -> list[str]:
        """Return and clear pending keyboard actions ('calibrate', 'reset', 'quit')."""
        ...

    def set_title(self, title: str) -> None:
        """Update the window title text."""
        ...

    def close(self) -> None:
        """Release GPU and window resources."""
        ...


_VIEW_MODES: tuple[str, ...] = ("garments", "limbs", "occtest")


class ModernGLRenderer:
    """Three-pass OpenGL renderer (video background -> depth-only occluders -> 3D garments/meshes)."""

    def __init__(self, config: RenderConfig) -> None:
        self.config = config
        self.occluders_enabled = True
        self.mask_clipping = config.mask_clipping
        self.view_mode = "garments"
        self._actions: list[str] = []
        self._last_frame_id = -1
        self._last_luminance = 0.65
        self._light_tex: moderngl.Texture | None = None
        self._light_map: np.ndarray | None = None
        self._fold_tex: moderngl.Texture | None = None
        self._last_ambient_tint = (1.0, 1.0, 1.0)
        self._last_light_dir = (0.25, 0.65, 0.72)
        self._last_levels = (0.05, 0.96)
        self._video_tex: moderngl.Texture | None = None
        self._video_size: tuple[int, int] = (0, 0)
        self._env_tex: moderngl.Texture | None = None
        self._overlay_tex: moderngl.Texture | None = None
        self._overlay_on = False
        self._closed = False
        # Set by the interface: fill the window (tall screens), and draw the overlay over all of it.
        self.cover = False
        self.overlay_full_window = False
        self._clicked = False
        self._mouse_moved_s = -1e9

        self._neck_radius_m = 0.0
        self._window = self._create_window(config)
        self._ctx = moderngl.create_context(require=310)
        fb_w, fb_h = glfw.get_framebuffer_size(self._window)
        self._ctx.viewport = (0, 0, fb_w, fb_h)

        self._video_prog = self._compile_program("video.vert", "video.frag")
        self._occ_prog = self._compile_program("occluder.vert", "occluder.frag")
        self._mesh_prog = self._compile_program("debug_mesh.vert", "debug_mesh.frag")
        self._garment_pass = GarmentRenderPass(self._ctx)

        self._overlay_prog = self._compile_program("video.vert", "overlay.frag")
        quad_vbo = self._ctx.buffer(build_fullscreen_quad().tobytes())
        self._overlay_vao = self._ctx.vertex_array(
            self._overlay_prog, [(quad_vbo, "2f 2f", "in_pos", "in_uv")]
        )
        self._video_vao = self._ctx.vertex_array(self._video_prog, [(quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self._capsule_occ_vao, self._capsule_mesh_vao = self._upload_mesh(build_capsule_mesh())
        self._sphere_occ_vao, self._sphere_mesh_vao = self._upload_mesh(build_sphere_mesh())
        self._buffers = [quad_vbo]

        log.info(
            "ModernGLRenderer ready (%dx%d, vsync=%s, GL=%s)",
            config.width,
            config.height,
            config.vsync,
            self._ctx.info.get("GL_VERSION"),
        )

    @property
    def occlusion_test_mode(self) -> bool:
        return self.view_mode == "occtest"

    @occlusion_test_mode.setter
    def occlusion_test_mode(self, enabled: bool) -> None:
        self.view_mode = "occtest" if enabled else "limbs"

    @property
    def texture_memory_bytes(self) -> int:
        return self._garment_pass.total_texture_bytes

    def set_garments(
        self,
        garments: Sequence[GarmentInput],
        profile: BodyProfile,
        keep_textures: bool = False,
    ) -> None:
        """Upload one VAO (and optional texture) per garment (never called per frame).

        keep_textures: the same garments refitted to a new body (their textures are reused)."""
        self._neck_radius_m = profile.neck_width_m / 2  # 0 = not measured
        self._garment_pass.set_outfit(garments, profile, keep_textures)

    def reset_motion(self) -> None:
        """Still the swaying cloth (used to redraw a snapshot the same way every time)."""
        self._garment_pass.reset_motion()

    def _create_window(self, cfg: RenderConfig) -> Any:
        if not glfw.init():
            raise RuntimeError("glfw.init() failed — no OpenGL display available")
        glfw.window_hint(glfw.DEPTH_BITS, 24)
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if cfg.visible else glfw.FALSE)
        monitor = glfw.get_primary_monitor() if (cfg.fullscreen and cfg.visible) else None
        window = None
        # OpenGL 3.3 core first (laptop); 3.1 for the Raspberry Pi's driver. 4x MSAA if accepted.
        for minor, profile, samples in (
            (3, glfw.OPENGL_CORE_PROFILE, 4),
            (3, glfw.OPENGL_CORE_PROFILE, 0),
            (1, glfw.OPENGL_ANY_PROFILE, 4),
            (1, glfw.OPENGL_ANY_PROFILE, 0),
        ):
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, minor)
            glfw.window_hint(glfw.OPENGL_PROFILE, profile)
            glfw.window_hint(glfw.SAMPLES, samples)
            window = glfw.create_window(cfg.width, cfg.height, cfg.title, monitor, None)
            if window:
                break
        if not window:
            glfw.terminate()
            raise RuntimeError("glfw.create_window() failed: need OpenGL 3.1 or newer")
        glfw.make_context_current(window)
        glfw.swap_interval(1 if cfg.vsync else 0)
        glfw.set_key_callback(window, self._on_key)
        glfw.set_mouse_button_callback(window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(window, self._on_mouse_move)
        return window

    def _on_mouse_button(self, _window: Any, button: int, action: int, _mods: int) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self._clicked = True
            self._mouse_moved_s = glfw.get_time()

    def _on_mouse_move(self, _window: Any, _x: float, _y: float) -> None:
        self._mouse_moved_s = glfw.get_time()

    def pop_mouse(self) -> tuple[float, float, bool] | None:
        """(x, y as fractions of the window, clicked) while the mouse is in use, else None."""
        clicked, self._clicked = self._clicked, False
        if glfw.get_time() - self._mouse_moved_s > 2.5:
            return None
        w, h = glfw.get_window_size(self._window)
        x, y = glfw.get_cursor_pos(self._window)
        if w <= 0 or h <= 0 or not (0 <= x < w and 0 <= y < h):
            return None
        return (x / w, y / h, clicked)

    def framebuffer_size(self) -> tuple[int, int]:
        return glfw.get_framebuffer_size(self._window)

    def set_window_shape(self, shape: str) -> None:
        """ "Tall" or "Wide" window for trying both screen orientations; "Auto" is the configured size."""
        if self.config.fullscreen:
            return
        size = {"Tall": (540, 900), "Wide": (1200, 750)}.get(shape, (self.config.width, self.config.height))
        glfw.set_window_size(self._window, *size)

    def _compile_program(self, vert_name: str, frag_name: str) -> moderngl.Program:
        return self._ctx.program(
            vertex_shader=load_shader(vert_name, self._ctx.version_code),
            fragment_shader=load_shader(frag_name, self._ctx.version_code),
        )

    def _upload_mesh(self, mesh: MeshData) -> tuple[moderngl.VertexArray, moderngl.VertexArray]:
        vbo = self._ctx.buffer(mesh.vertices.tobytes())
        ibo = self._ctx.buffer(mesh.indices.tobytes())
        occ_vao = self._ctx.vertex_array(self._occ_prog, [(vbo, "3f 12x", "in_pos")], index_buffer=ibo)
        mesh_vao = self._ctx.vertex_array(
            self._mesh_prog, [(vbo, "3f 3f", "in_pos", "in_normal")], index_buffer=ibo
        )
        return occ_vao, mesh_vao

    def _on_key(self, _window: Any, key: int, _scancode: int, action: int, _mods: int) -> None:
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            self._actions.append("quit")
            glfw.set_window_should_close(self._window, True)
        elif key == glfw.KEY_C:
            self._actions.append("calibrate")
        elif key == glfw.KEY_S:
            self._actions.append("snapshot")
        elif key == glfw.KEY_R:
            self._actions.append("reset")
        elif key == glfw.KEY_O:
            self.occluders_enabled = not self.occluders_enabled
            log.info("Depth-only occluders: %s", "ON" if self.occluders_enabled else "OFF")
        elif key == glfw.KEY_K:
            self.mask_clipping = not self.mask_clipping
            log.info("Person-mask silhouette clipping: %s", "ON" if self.mask_clipping else "OFF")
        elif key == glfw.KEY_M:
            idx = (_VIEW_MODES.index(self.view_mode) + 1) % len(_VIEW_MODES)
            self.view_mode = _VIEW_MODES[idx]
            log.info("Render view mode: %s", self.view_mode)
        elif key == glfw.KEY_G:
            self._actions.append("next_outfit")
        elif key == glfw.KEY_B:
            self._actions.append("toggle_groom")
        elif key == glfw.KEY_T:
            self._actions.append("next_top")
        elif key == glfw.KEY_1:
            self._actions.append("next_top_item")
        elif key == glfw.KEY_2:
            self._actions.append("next_bottom_item")
        elif key == glfw.KEY_3:
            self._actions.append("next_outer_item")

    def _upload_video_if_new(
        self, frame_id: int, frame_bgr: np.ndarray, person_mask: np.ndarray | None = None
    ) -> None:
        h, w = frame_bgr.shape[:2]
        if self._video_tex is None or self._video_size != (w, h):
            if self._video_tex is not None:
                self._video_tex.release()
            self._video_tex = self._ctx.texture((w, h), 3)
            self._video_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._video_size = (w, h)
            self._last_frame_id = -1
        if frame_id != self._last_frame_id:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._video_tex.write(rgb.tobytes())
            # Tiny 16x9 blurred room environment map for live IBL bounce (<0.05 ms).
            env_small = cv2.resize(rgb, (16, 9), interpolation=cv2.INTER_AREA)
            env_blur = cv2.GaussianBlur(env_small, (5, 5), 1.8)
            if self._env_tex is None:
                self._env_tex = self._ctx.texture((16, 9), 3)
                self._env_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._env_tex.repeat_x = False
                self._env_tex.repeat_y = False
            self._env_tex.write(np.ascontiguousarray(env_blur, dtype=np.uint8).tobytes())
            self._last_luminance = compute_frame_luminance(frame_bgr)
            light = compute_light_map(frame_bgr, person_mask).astype(np.float32)
            if self._light_map is None or self._light_map.shape != light.shape:
                self._light_map = light
            else:  # eased over a few frames, so camera noise does not make the clothes flicker
                self._light_map += 0.35 * (light - self._light_map)
            lh, lw = light.shape
            if self._light_tex is None:
                self._light_tex = self._ctx.texture((lw, lh), 1)
                self._light_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._light_tex.repeat_x = False
                self._light_tex.repeat_y = False
            self._light_tex.write(self._light_map.astype(np.uint8).tobytes())
            folds = compute_fold_map(frame_bgr, person_mask)
            if self._fold_tex is None:
                self._fold_tex = self._ctx.texture((folds.shape[1], folds.shape[0]), 1)
                self._fold_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._fold_tex.repeat_x = False
                self._fold_tex.repeat_y = False
            self._fold_tex.write(folds.tobytes())
            self._last_ambient_tint = compute_frame_ambient_rgb(frame_bgr, person_mask)
            ld = compute_frame_light_dir(frame_bgr)
            a = 0.12
            px, py, pz = self._last_light_dir
            self._last_light_dir = (
                px + a * (ld[0] - px),
                py + a * (ld[1] - py),
                pz + a * (ld[2] - pz),
            )
            bf, wc = compute_frame_black_white_levels(frame_bgr)
            self._last_levels = (
                self._last_levels[0] + 0.15 * (bf - self._last_levels[0]),
                self._last_levels[1] + 0.15 * (wc - self._last_levels[1]),
            )
            self._last_frame_id = frame_id

    def _build_limb_transforms(
        self, joints_cam: np.ndarray, vis: np.ndarray, radius_scale: float, extend_hands: bool = False
    ) -> list[tuple[np.ndarray, tuple[float, float, float]]]:
        transforms: list[tuple[np.ndarray, tuple[float, float, float]]] = []
        for a, b, radius_key, color in _LIMB_SPECS:
            if vis[a] < _MIN_JOINT_VIS or vis[b] < _MIN_JOINT_VIS:
                continue
            r = getattr(self.config.radii, radius_key) * radius_scale
            p_a, p_b = joints_cam[a], joints_cam[b]
            if extend_hands and radius_key == "forearm":
                # Extend forearm proxy past the wrist so raised hands also occlude the torso.
                p_b = p_b + 0.30 * (p_b - p_a)
            mat = segment_transform_matrix(p_a, p_b, r)
            if mat is not None:
                transforms.append((mat, color))
        return transforms

    def _build_torso_transform(self, joints_cam: np.ndarray, vis: np.ndarray) -> np.ndarray | None:
        if min(vis[LEFT_SHOULDER], vis[RIGHT_SHOULDER], vis[LEFT_HIP], vis[RIGHT_HIP]) < _MIN_JOINT_VIS:
            return None
        hip_c = 0.5 * (joints_cam[LEFT_HIP] + joints_cam[RIGHT_HIP])
        sh_c = 0.5 * (joints_cam[LEFT_SHOULDER] + joints_cam[RIGHT_SHOULDER])
        right_hint = joints_cam[LEFT_SHOULDER] - joints_cam[RIGHT_SHOULDER]
        sh_width = float(np.linalg.norm(right_hint))
        rx = max(0.58 * sh_width, self.config.radii.torso_x)
        rz = max(0.32 * sh_width, self.config.radii.torso_z)
        # Extend slightly beyond joint centers so rounded capsule caps still cover shoulders & waist.
        spine = sh_c - hip_c
        return segment_transform_matrix(
            hip_c - 0.08 * spine, sh_c + 0.08 * spine, rx, rz, right_hint=right_hint
        )

    def _set_write_masks(self, color: bool, depth: bool) -> None:
        # moderngl applies Framebuffer color_mask / depth_mask to OpenGL state on use().
        self._ctx.screen.color_mask = (color, color, color, color)
        self._ctx.screen.depth_mask = depth
        self._ctx.screen.use()

    def _joint_pos_for_occluder(
        self,
        idx: int,
        joints_cam: np.ndarray,
        img_px: np.ndarray | None,
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray:
        """Return pixel-exact 3D occluder position when 2D image pixels are available."""
        if img_px is not None and img_px.shape[0] > idx and bool(np.any(img_px[idx] != 0.0)):
            return unproject_joint_at_depth(
                img_px[idx], float(joints_cam[idx, 2]), frame_w, frame_h, self.config.fov_horizontal_deg
            )
        return joints_cam[idx]

    def _render_garment_occluders(
        self,
        joints_cam: np.ndarray,
        vis: np.ndarray,
        img_px: np.ndarray | None,
        frame_w: int,
        frame_h: int,
    ) -> None:
        # Pixel-exact forearm + real hand landmarks (pinky/index/thumb) so raised arms/hands
        # cleanly occlude the shirt without carving holes beside the arm.
        arm_chains = (
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, (LEFT_PINKY, LEFT_INDEX, LEFT_THUMB)),
            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, (RIGHT_PINKY, RIGHT_INDEX, RIGHT_THUMB)),
        )
        bicep_r = self.config.radii.upper_arm * 0.85
        forearm_r = self.config.radii.forearm * 0.90
        hand_r = self.config.radii.forearm * 1.05
        skip_forearm = self._garment_pass.has_long_sleeves
        if self._garment_pass.use_front_mask:
            arm_chains = ()  # the depth sensor shows the real arms; no estimated shapes needed
        for sh_i, el_i, wr_i, hand_ids in arm_chains:
            if vis[el_i] < _MIN_JOINT_VIS:
                continue
            p_el = self._joint_pos_for_occluder(el_i, joints_cam, img_px, frame_w, frame_h)
            if not skip_forearm and self._garment_pass.sleeve_end < 1.0 and vis[sh_i] >= _MIN_JOINT_VIS:
                # Bare lower upper-arm (below short-sleeve cuff to elbow) so in 90 deg side views
                # the real arm exits the short sleeve in front of the torso without piercing the sleeve.
                p_sh = self._joint_pos_for_occluder(sh_i, joints_cam, img_px, frame_w, frame_h)
                # the capsule's round end sticks out by its radius, so start that far below the cuff
                reach = bicep_r / max(float(np.linalg.norm(p_el - p_sh)), 1e-3)
                p_cuff = p_sh + min(self._garment_pass.sleeve_end + reach, 0.99) * (p_el - p_sh)
                b_mat = segment_transform_matrix(p_cuff, p_el, bicep_r)
                if b_mat is not None:
                    self._occ_prog["u_model"].write(to_gl_matrix(b_mat))
                    self._capsule_occ_vao.render()
            if vis[wr_i] < _MIN_JOINT_VIS:
                continue
            p_wr = self._joint_pos_for_occluder(wr_i, joints_cam, img_px, frame_w, frame_h)
            if not skip_forearm:
                mat = segment_transform_matrix(p_el, p_wr, forearm_r)
                if mat is not None:
                    self._occ_prog["u_model"].write(to_gl_matrix(mat))
                    self._capsule_occ_vao.render()

            # Use real hand landmarks (pinky, index, thumb) when visible; else short wrist extension.
            valid_h = [h_i for h_i in hand_ids if vis[h_i] >= _MIN_JOINT_VIS]
            if valid_h:
                h_pts = [
                    self._joint_pos_for_occluder(h_i, joints_cam, img_px, frame_w, frame_h) for h_i in valid_h
                ]
                p_hand = np.mean(h_pts, axis=0).astype(np.float32)
                # Extend from wrist through palm to fingertips (clamped to human hand length).
                h_vec = 1.35 * (p_hand - p_wr)
                h_len = float(np.linalg.norm(h_vec))
                if h_len > 0.18:
                    h_vec = h_vec * (0.18 / h_len)
                p_tip = p_wr + h_vec
            else:
                p_tip = p_wr + 0.32 * (p_wr - p_el)
            h_mat = segment_transform_matrix(p_wr, p_tip, hand_r)
            if h_mat is not None:
                self._occ_prog["u_model"].write(to_gl_matrix(h_mat))
                self._capsule_occ_vao.render()

        # Neck cylinder sits INSIDE the collar opening (behind the front chest in -Z) so it hides
        # only the back collar without carving into the front crew-neck or chest.
        if min(vis[LEFT_SHOULDER], vis[RIGHT_SHOULDER], vis[NOSE]) >= _MIN_JOINT_VIS:
            sh_c = 0.5 * (joints_cam[LEFT_SHOULDER] + joints_cam[RIGHT_SHOULDER])
            sh_w = float(np.linalg.norm(joints_cam[LEFT_SHOULDER] - joints_cam[RIGHT_SHOULDER]))
            if min(vis[LEFT_EAR], vis[RIGHT_EAR]) >= _MIN_JOINT_VIS:
                neck_top = 0.5 * (joints_cam[LEFT_EAR] + joints_cam[RIGHT_EAR])
            else:
                neck_top = joints_cam[NOSE] + np.array([0.0, -0.02, -0.04], dtype=np.float32)
            neck_bot = sh_c + np.array([0.0, 0.025, -0.028], dtype=np.float32)
            neck_top = neck_top + np.array([0.0, 0.0, -0.020], dtype=np.float32)
            radius = self._neck_radius_m or max(0.15 * sh_w, 0.048)
            neck_mat = segment_transform_matrix(neck_bot, neck_top, radius)
            if neck_mat is not None:
                self._occ_prog["u_model"].write(to_gl_matrix(neck_mat))
                self._capsule_occ_vao.render()

        if vis[NOSE] >= _MIN_JOINT_VIS:
            head_center = joints_cam[NOSE] + np.array([0.0, 0.04, -0.03], dtype=np.float32)
            head_mat = sphere_transform_matrix(head_center, self.config.radii.head * 0.90)
            self._occ_prog["u_model"].write(to_gl_matrix(head_mat))
            self._sphere_occ_vao.render()

    def _render_occluders(
        self,
        proj_bytes: bytes,
        joints_cam: np.ndarray,
        vis: np.ndarray,
        img_px: np.ndarray | None = None,
        frame_w: int = 1280,
        frame_h: int = 720,
    ) -> None:
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.BLEND)
        self._set_write_masks(color=False, depth=True)
        self._occ_prog["u_proj"].write(proj_bytes)

        if self.view_mode == "garments" and self._garment_pass.garment_count > 0:
            self._render_garment_occluders(joints_cam, vis, img_px, frame_w, frame_h)
            return

        scale = 1.15 if self.occlusion_test_mode else self.config.occluder_scale
        for mat, _ in self._build_limb_transforms(
            joints_cam, vis, radius_scale=scale, extend_hands=self.occlusion_test_mode
        ):
            self._occ_prog["u_model"].write(to_gl_matrix(mat))
            self._capsule_occ_vao.render()

        if vis[NOSE] >= _MIN_JOINT_VIS:
            head_mat = sphere_transform_matrix(joints_cam[NOSE], self.config.radii.head * scale)
            self._occ_prog["u_model"].write(to_gl_matrix(head_mat))
            self._sphere_occ_vao.render()

    def _render_debug_meshes(
        self,
        proj_bytes: bytes,
        joints_cam: np.ndarray,
        vis: np.ndarray,
        confidence: float,
    ) -> None:
        self._ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self._ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._set_write_masks(color=True, depth=True)

        self._mesh_prog["u_proj"].write(proj_bytes)
        self._mesh_prog["u_brightness"].value = self._last_luminance
        self._mesh_prog["u_light_dir"].value = _LIGHT_DIR
        self._mesh_prog["u_alpha"].value = float(np.clip(0.92 * confidence, 0.0, 1.0))

        torso_mat = self._build_torso_transform(joints_cam, vis)
        if torso_mat is not None:
            self._mesh_prog["u_color"].value = _TORSO_COLOR
            self._mesh_prog["u_model"].write(to_gl_matrix(torso_mat))
            self._capsule_mesh_vao.render()

        if self.occlusion_test_mode:
            return

        for mat, color in self._build_limb_transforms(joints_cam, vis, radius_scale=1.0):
            self._mesh_prog["u_color"].value = color
            self._mesh_prog["u_model"].write(to_gl_matrix(mat))
            self._capsule_mesh_vao.render()

        if vis[NOSE] >= _MIN_JOINT_VIS:
            head_mat = sphere_transform_matrix(joints_cam[NOSE], self.config.radii.head)
            self._mesh_prog["u_color"].value = _HEAD_COLOR
            self._mesh_prog["u_model"].write(to_gl_matrix(head_mat))
            self._sphere_mesh_vao.render()

    @property
    def has_long_sleeves(self) -> bool:
        return self._garment_pass.has_long_sleeves

    @property
    def sleeve_end(self) -> float:
        return self._garment_pass.sleeve_end

    def set_front_mask(self, mask: np.ndarray | None) -> None:
        """Depth-based arm pixels for the next frames; None falls back to the estimated shapes."""
        self._garment_pass.set_front_mask(mask if self.occluders_enabled else None)

    def render_frame(
        self,
        frame_id: int,
        frame_bgr: np.ndarray,
        state: BodyState | None,
        swap_buffers: bool = True,
    ) -> None:
        """Render video background, depth-only occluders, and 3D debug proxies."""
        fb_w, fb_h = glfw.get_framebuffer_size(self._window)
        if fb_w > 0 and fb_h > 0:
            self._ctx.viewport = (0, 0, fb_w, fb_h)

        self._set_write_masks(color=True, depth=True)
        self._ctx.screen.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        h, w = frame_bgr.shape[:2]
        if fb_w > 0 and fb_h > 0:
            fit = compute_cover_viewport if self.cover else compute_aspect_viewport
            self._ctx.viewport = fit(fb_w, fb_h, w, h)

        # Pass 1: Video background (depth write OFF).
        self._upload_video_if_new(frame_id, frame_bgr, state.mask if state is not None else None)
        assert self._video_tex is not None
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.BLEND)
        self._set_write_masks(color=True, depth=False)
        self._video_tex.use(location=0)
        self._video_prog["u_video"].value = 0
        self._video_vao.render()

        # Passes 2 & 3: Depth-only occluders + 3D debug capsules.
        if state is not None and state.tracking_confidence > 0.01:
            h, w = frame_bgr.shape[:2]
            # Use video aspect so 3D geometry matches the fullscreen video quad at any window aspect.
            proj = perspective_matrix(
                self.config.fov_horizontal_deg, w / max(h, 1), self.config.near_m, self.config.far_m
            )
            proj_bytes = to_gl_matrix(proj)
            joints_cam = place_body_joints_in_camera_space(state, w, h, self.config.fov_horizontal_deg)
            if self.occluders_enabled:
                self._render_occluders(
                    proj_bytes,
                    joints_cam,
                    state.visibility,
                    img_px=state.image_joints_px,
                    frame_w=w,
                    frame_h=h,
                )
            if self.view_mode == "garments" and self._garment_pass.garment_count > 0:
                self._ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
                self._ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                self._set_write_masks(color=True, depth=True)
                self._garment_pass.render(
                    proj_bytes,
                    joints_cam,
                    state.visibility,
                    self._last_luminance,
                    self._last_ambient_tint,
                    state.tracking_confidence,
                    person_mask=state.mask,
                    use_mask_clipping=self.mask_clipping,
                    light_dir=self._last_light_dir,
                    black_floor=self._last_levels[0],
                    white_ceil=self._last_levels[1],
                    frame_seed=float(frame_id % 1000),
                    env_tex=self._env_tex,
                    light_tex=self._light_tex,
                    fold_tex=self._fold_tex,
                    body_shape=state.shape,
                )
            else:
                self._render_debug_meshes(proj_bytes, joints_cam, state.visibility, state.tracking_confidence)

        if self._overlay_on and self._overlay_tex is not None:
            if self.overlay_full_window and fb_w > 0 and fb_h > 0:
                self._ctx.viewport = (0, 0, fb_w, fb_h)
            self._ctx.disable(moderngl.DEPTH_TEST)
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA  # premultiplied
            self._set_write_masks(color=True, depth=False)
            self._overlay_tex.use(location=0)
            self._overlay_prog["u_overlay"].value = 0
            self._overlay_vao.render()

        if swap_buffers:
            glfw.swap_buffers(self._window)

    def set_overlay(self, bgra: np.ndarray | None, new_frame: bool = True) -> None:
        """Text and buttons drawn over everything, clothes included. Premultiplied BGRA, or None.

        new_frame=False: the picture has not changed since the last call, so nothing is uploaded."""
        if bgra is None:
            self._overlay_on = False
            return
        size = (bgra.shape[1], bgra.shape[0])
        if self._overlay_tex is None or self._overlay_tex.size != size:
            if self._overlay_tex is not None:
                self._overlay_tex.release()
            self._overlay_tex = self._ctx.texture(size, 4)
            new_frame = True
        if new_frame or not self._overlay_on:
            self._overlay_tex.write(bgra)
        self._overlay_on = True

    @property
    def garment_stats(self) -> dict[str, tuple[int, int]]:
        """Per garment type since start: (frames drawn, frames hidden because the part was not visible)."""
        return {k: (v[0], v[1]) for k, v in self._garment_pass.draw_counts.items()}

    def read_framebuffer_rgb(self) -> np.ndarray:
        """Read back current framebuffer pixels as (H, W, 3) uint8 RGB (top-to-bottom, tests only)."""
        w, h = glfw.get_framebuffer_size(self._window)
        raw = self._ctx.fbo.read(components=3)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        return np.flipud(img).copy()

    def poll_events(self) -> None:
        glfw.poll_events()

    def should_close(self) -> bool:
        return bool(glfw.window_should_close(self._window))

    def pop_actions(self) -> list[str]:
        actions = list(self._actions)
        self._actions.clear()
        return actions

    def set_title(self, title: str) -> None:
        glfw.set_window_title(self._window, title)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._garment_pass.close()
        if self._video_tex is not None:
            self._video_tex.release()
            self._video_tex = None
        if self._env_tex is not None:
            self._env_tex.release()
            self._env_tex = None
        if self._overlay_tex is not None:
            self._overlay_tex.release()
            self._overlay_tex = None
        self._ctx.release()
        glfw.destroy_window(self._window)
        glfw.terminate()


def create_renderer(
    cfg: dict[str, Any],
    visible: bool = True,
    vsync_override: bool | None = None,
) -> ModernGLRenderer:
    """Build a ModernGLRenderer from the merged YAML config dict."""
    r = cfg["render"]
    rad = r["capsule_radii_m"]
    config = RenderConfig(
        width=int(r["width"]),
        height=int(r["height"]),
        fullscreen=bool(r["fullscreen"]),
        vsync=bool(r["vsync"]) if vsync_override is None else vsync_override,
        fov_horizontal_deg=float(cfg["camera"]["fov_horizontal_deg"]),
        near_m=float(r["near_m"]),
        far_m=float(r["far_m"]),
        mask_clipping=bool(r.get("mask_clipping", False)),
        occluder_scale=float(r["occluder_scale"]),
        radii=CapsuleRadii(
            torso_x=float(rad["torso_x"]),
            torso_z=float(rad["torso_z"]),
            upper_arm=float(rad["upper_arm"]),
            forearm=float(rad["forearm"]),
            thigh=float(rad["thigh"]),
            shin=float(rad["shin"]),
            head=float(rad["head"]),
        ),
        visible=visible,
    )
    return ModernGLRenderer(config)
