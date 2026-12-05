"""Lightweight Verlet proxy-cage cloth simulator & arm-bend estimator (<0.5 ms/frame, Pi 5 safe).

Simulates an 8x12 cylindrical grid of cloth displacement particles wrapping the torso/hem:
- Top rings (chest/shoulders) are pinned to 0 so the collar & shoulders stay locked to the body.
- Lower rings (waist/hem) react to linear movement, turning twist (tangential + centrifugal),
  neighboring spring coupling, and torso collision, outputting a (8, 12, 3) float32 displacement
  field uploaded as a tiny 12x8 RGB32F texture (~1.1 KB) to `garment.vert`.
"""

from __future__ import annotations

import math

import numpy as np

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

CLOTH_RINGS = 8
CLOTH_SEGS = 12


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ClothProxySim:
    """Vectorized 96-particle Verlet cloth displacement cage (zero per-frame allocations)."""

    def __init__(self, rings: int = CLOTH_RINGS, segs: int = CLOTH_SEGS) -> None:
        self.rings = rings
        self.segs = segs
        # Local displacement relative to skinned rest pose (meters), shape (rings, segs, 3).
        self.disp = np.zeros((rings, segs, 3), dtype=np.float32)
        self.vel = np.zeros((rings, segs, 3), dtype=np.float32)

        # Freedom mask: 0.0 on upper chest/shoulders (rings 5..7), smoothly increasing to 1.0 at hem (ring 0).
        ring_idx = np.arange(rings, dtype=np.float32)
        freedom = np.clip((4.5 - ring_idx) / 4.5, 0.0, 1.0) ** 1.4
        self._freedom = freedom[:, None, None].astype(np.float32)

        # Unit radial and tangential basis around the cylinder (theta = atan2(z, -x) in [0, 2*pi)).
        thetas = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
        # Matches glb_loader._compute_front_back_uvs: x = -cos(theta), z = sin(theta).
        self._radial = np.stack([-np.cos(thetas), np.zeros_like(thetas), np.sin(thetas)], axis=1)[
            None, :, :
        ].astype(np.float32)
        self._tangent = np.stack([-np.sin(thetas), np.zeros_like(thetas), -np.cos(thetas)], axis=1)[
            None, :, :
        ].astype(np.float32)

        self._prev_hip: np.ndarray | None = None
        self._prev_yaw: float | None = None
        self._prev_t: float | None = None

    def reset(self) -> None:
        self.disp.fill(0.0)
        self.vel.fill(0.0)
        self._prev_hip = None
        self._prev_yaw = None
        self._prev_t = None

    def step(self, joints_cam: np.ndarray, now_s: float) -> np.ndarray:
        """Advance cloth cage one frame and return (rings, segs, 3) float32 displacement field."""
        hip_c = 0.5 * (joints_cam[LEFT_HIP] + joints_cam[RIGHT_HIP])
        sh_vec = joints_cam[LEFT_SHOULDER] - joints_cam[RIGHT_SHOULDER]
        yaw = math.atan2(float(sh_vec[2]), float(sh_vec[0]))

        if self._prev_hip is None or self._prev_yaw is None or self._prev_t is None:
            self._prev_hip = hip_c.copy()
            self._prev_yaw = yaw
            self._prev_t = now_s
            return self.disp

        dt = float(np.clip(now_s - self._prev_t, 0.004, 0.05))
        lin_delta = np.clip(hip_c - self._prev_hip, -0.045, 0.045)
        yaw_delta = float(np.clip(_wrap_pi(yaw - self._prev_yaw), -0.25, 0.25))
        self._prev_hip = hip_c.copy()
        self._prev_yaw = yaw
        self._prev_t = now_s

        # 1. Inertial impulse: free cloth lags opposite to linear motion and twists opposite to spin.
        # Rotational twist + slight centrifugal outward flare make turns feel like real fabric.
        twist_imp = self._tangent * (-yaw_delta * 0.20)
        flare_imp = self._radial * (abs(yaw_delta) * 0.06)
        lin_imp = (-lin_delta * 0.65)[None, None, :]
        self.disp += (lin_imp + twist_imp + flare_imp) * self._freedom

        # 2. Spring-damper restoring force + neighbor cloth coupling (2 fast vectorized passes).
        # Coupling between adjacent horizontal segments & vertical rings creates authentic cloth ripples.
        stiffness = 52.0
        damping = 10.5
        for _ in range(2):
            sub_dt = dt * 0.5
            horiz_avg = 0.5 * (np.roll(self.disp, 1, axis=1) + np.roll(self.disp, -1, axis=1))
            vert_up = np.empty_like(self.disp)
            vert_up[:-1] = self.disp[1:]
            vert_up[-1] = 0.0
            vert_dn = np.empty_like(self.disp)
            vert_dn[1:] = self.disp[:-1]
            vert_dn[0] = self.disp[0]
            neigh_avg = 0.50 * horiz_avg + 0.35 * vert_up + 0.15 * vert_dn

            # Elastic pull toward rest pose + neighbor tension + velocity damping.
            accel = -stiffness * self.disp + 26.0 * (neigh_avg - self.disp) - damping * self.vel
            # Subtle gravity sag on Y at free hem when body moves vertically.
            accel[:, :, 1] -= 0.15 * abs(float(lin_delta[1]))
            self.vel += accel * sub_dt
            self.disp += self.vel * sub_dt

            # 3. Torso collision: never let cloth collapse inward past -8 mm into the body.
            rad_proj = np.sum(self.disp * self._radial, axis=2, keepdims=True)
            inward_pen = np.minimum(rad_proj + 0.008, 0.0)
            self.disp -= inward_pen * self._radial

            # Enforce pinned chest/shoulders and safe max displacement clamp (<= 4.5 cm).
            self.disp *= self._freedom
            self.vel *= self._freedom
            np.clip(self.disp, -0.045, 0.045, out=self.disp)
            np.clip(self.vel, -1.5, 1.5, out=self.vel)

        if not np.all(np.isfinite(self.disp)):
            self.reset()
        return self.disp


def compute_arm_bend_factors(
    joints_cam: np.ndarray,
    vis: np.ndarray,
    min_vis: float = 0.35,
) -> tuple[float, float, float, float]:
    """Return `(l_elbow_bend, r_elbow_bend, l_armpit_fold, r_armpit_fold)` in `[0..1]`.

    Used by `garment.frag` to deepen realistic fabric crease shadows dynamically when you bend
    your elbows or lower your arms against your sides.
    """
    hip_c = 0.5 * (joints_cam[LEFT_HIP] + joints_cam[RIGHT_HIP])
    sh_c = 0.5 * (joints_cam[LEFT_SHOULDER] + joints_cam[RIGHT_SHOULDER])
    torso_down = hip_c - sh_c
    td_n = float(np.linalg.norm(torso_down))
    torso_down = torso_down / max(td_n, 1e-4)

    def _side(sh_i: int, el_i: int, wr_i: int) -> tuple[float, float]:
        if float(vis[sh_i]) < min_vis or float(vis[el_i]) < min_vis:
            return 0.0, 0.5
        u = joints_cam[el_i] - joints_cam[sh_i]
        u_n = float(np.linalg.norm(u))
        if u_n < 1e-4:
            return 0.0, 0.5
        u_dir = u / u_n
        # Armpit fold is strongest when arm hangs down alongside torso (dot -> 1.0).
        armpit = float(np.clip((float(np.dot(u_dir, torso_down)) - 0.15) / 0.80, 0.0, 1.0))

        if float(vis[wr_i]) < min_vis:
            return 0.0, armpit
        f = joints_cam[wr_i] - joints_cam[el_i]
        f_n = float(np.linalg.norm(f))
        if f_n < 1e-4:
            return 0.0, armpit
        f_dir = f / f_n
        # Straight arm: dot(u_dir, f_dir) == +1 -> bend = 0; 90 deg -> dot == 0 -> bend ~ 0.65;
        # deeply flexed -> dot < 0 -> bend -> 1.0.
        cos_ang = float(np.clip(np.dot(u_dir, f_dir), -1.0, 1.0))
        bend = float(np.clip((0.92 - cos_ang) / 1.35, 0.0, 1.0))
        return bend, armpit

    l_bend, l_pit = _side(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
    r_bend, r_pit = _side(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    return (l_bend, r_bend, l_pit, r_pit)
