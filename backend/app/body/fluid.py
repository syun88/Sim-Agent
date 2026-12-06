"""First-principles fluid physics solver for Brain -> Body pouring control.

Computes free-surface hydrostatics, spillover-onset tilt angle as remaining
liquid volume drains, hydrostatic orifice exit speed, parabolic jet trajectory,
and slosh-bounded angular kinematics from vessel geometry and live fluid state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Sequence

import numpy as np

GRAVITY = 9.81


@dataclass(frozen=True)
class VesselProfile:
    """Axisymmetric inner cavity profile of a pouring vessel in its local frame."""

    inner_z: np.ndarray
    inner_r: np.ndarray
    mouth_local: np.ndarray
    throat_z: float
    outer_radius: float
    particle_size: float = 0.0035

    @classmethod
    def wine_bottle(cls, particle_size: float = 0.0035) -> "VesselProfile":
        # Exact inner profile of bottle_collision.obj (scale 0.70, z offset -0.085).
        inner_z = np.array([0.007, 0.012, 0.208, 0.233, 0.257, 0.300], dtype=float) * 0.70 - 0.085
        inner_r = np.array([0.0, 0.035, 0.035, 0.0285, 0.010, 0.010], dtype=float) * 0.70
        return cls(
            inner_z=inner_z,
            inner_r=inner_r,
            mouth_local=np.array([0.0, 0.0, 0.125], dtype=float),
            throat_z=float(0.257 * 0.70 - 0.085),
            outer_radius=0.02625,
            particle_size=particle_size,
        )

    @classmethod
    def from_bounds(
        cls,
        lower: Sequence[float],
        upper: Sequence[float],
        origin: Sequence[float],
        particle_size: float = 0.0035,
    ) -> "VesselProfile":
        """Generic cylindrical-cavity approximation from an arbitrary vessel AABB."""
        lo = np.asarray(lower, float)
        hi = np.asarray(upper, float)
        org = np.asarray(origin, float)
        z_bot = float(lo[2] - org[2])
        z_top = float(hi[2] - org[2])
        outer_r = max(0.015, 0.5 * float(max(hi[0] - lo[0], hi[1] - lo[1])))
        inner_r = max(0.006, outer_r - 0.002)
        z_pts = np.array([z_bot + 0.004, z_bot + 0.008, z_top], dtype=float)
        r_pts = np.array([0.0, inner_r, inner_r], dtype=float)
        return cls(
            inner_z=z_pts,
            inner_r=r_pts,
            mouth_local=np.array([0.0, 0.0, z_top], dtype=float),
            throat_z=z_top,
            outer_radius=outer_r,
            particle_size=particle_size,
        )


@dataclass(frozen=True)
class FluidPourState:
    """Instantaneous physical state of liquid in the tilted vessel."""

    tilt_deg: float
    volume_ml: float
    onset_deg: float
    head_m: float
    exit_speed_m_s: float
    est_flow_ml_s: float
    jet_carry_m: float
    flight_time_s: float


class FluidPourModel:
    """Automatic fluid hydrostatics & ballistic jet solver for pouring."""

    def __init__(
        self,
        vessel: VesselProfile,
        target_inner_radius_m: float = 0.019,
        discharge_coeff: float = 0.72,
    ) -> None:
        self.vessel = vessel
        self.target_inner_radius_m = float(max(0.006, target_inner_radius_m))
        self.discharge_coeff = float(discharge_coeff)
        self._build_quadrature()

    def _build_quadrature(self, nz: int = 56, nx: int = 28) -> None:
        z_min = float(self.vessel.inner_z[0])
        z_max = float(self.vessel.inner_z[-1])
        z_edges = np.linspace(z_min, z_max, nz + 1)
        z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
        dz = np.diff(z_edges)
        r_at_z = np.interp(z_centers, self.vessel.inner_z, self.vessel.inner_r)

        u_list = []
        z_list = []
        dv_list = []
        du_list = []
        for zc, dzk, rz in zip(z_centers, dz, r_at_z):
            if rz <= 1e-6:
                continue
            x_edges = np.linspace(-rz, rz, nx + 1)
            x_c = 0.5 * (x_edges[:-1] + x_edges[1:])
            dx = np.diff(x_edges)
            chord_y = 2.0 * np.sqrt(np.maximum(0.0, rz * rz - x_c * x_c))
            dv = dzk * dx * chord_y
            u_list.append(x_c)
            z_list.append(np.full_like(x_c, zc))
            dv_list.append(dv)
            du_list.append(dx)

        self._q_u = np.concatenate(u_list)
        self._q_z = np.concatenate(z_list)
        self._q_dv = np.concatenate(dv_list)
        self._q_du = np.concatenate(du_list)
        self.total_cavity_ml = float(self._q_dv.sum()) * 1e6

        # Discretize the lower wall along the neck (throat -> mouth) for crest height
        z_neck = np.linspace(self.vessel.throat_z, float(self.vessel.mouth_local[2]), 16)
        r_neck = np.interp(z_neck, self.vessel.inner_z, self.vessel.inner_r)
        # Account for finite SPH coupling layer (~0.35 * particle_size) narrowing effective neck crest
        r_eff = np.maximum(0.002, r_neck - 0.35 * self.vessel.particle_size)
        self._neck_z = z_neck
        self._neck_r_eff = r_eff
        self._mouth_r_eff = float(r_eff[-1])

        # Precompute critical spillover volume V_crit(theta) = volume below lip crest at tilt theta.
        # Because surface_height(theta, V) >= h_lip(theta) iff V >= V_crit(theta), inverting this
        # monotonic curve via np.interp avoids ~728 2D bisection passes per onset query.
        thetas = np.linspace(0.0, 160.0, 321, dtype=float)
        rads = np.deg2rad(thetas)
        s_arr = np.sin(rads)
        c_arr = np.cos(rads)
        h_lip_arr = np.max(-self._neck_r_eff[None, :] * s_arr[:, None] + self._neck_z[None, :] * c_arr[:, None], axis=1)
        h_cells = -self._q_u[None, :] * s_arr[:, None] + self._q_z[None, :] * c_arr[:, None]
        dh = np.maximum(0.0015, np.abs(s_arr)[:, None] * self._q_du[None, :] + np.abs(c_arr)[:, None] * 0.003)
        frac = np.clip((h_lip_arr[:, None] - (h_cells - 0.5 * dh)) / dh, 0.0, 1.0)
        v_crit = (frac @ self._q_dv) * 1e6
        # Enforce non-increasing monotonicity so reversed array is strictly non-decreasing for np.interp
        self._onset_thetas = thetas
        self._onset_vols_ml = np.minimum.accumulate(v_crit)

    def _lip_crest_height(self, tilt_deg: float) -> float:
        rad = math.radians(tilt_deg)
        s = math.sin(rad)
        c = math.cos(rad)
        # World height along lower edge of neck/lip: u = +r_eff, z = z_neck
        heights = -self._neck_r_eff * s + self._neck_z * c
        return float(np.max(heights))

    def _volume_below_height(self, tilt_deg: float, h_plane: float) -> float:
        rad = math.radians(tilt_deg)
        s = math.sin(rad)
        c = math.cos(rad)
        h_cells = -self._q_u * s + self._q_z * c
        # Smooth sub-cell thickness along gravity direction
        dh = np.maximum(0.0015, abs(s) * self._q_du + abs(c) * 0.003)
        frac = np.clip((h_plane - (h_cells - 0.5 * dh)) / dh, 0.0, 1.0)
        return float(np.dot(frac, self._q_dv)) * 1e6

    def surface_height(self, tilt_deg: float, volume_ml: float) -> float:
        """Equilibrium planar free-surface height h_surf in vessel frame at tilt_deg."""
        target_ml = float(np.clip(volume_ml, 0.0, max(0.0, self.total_cavity_ml - 0.1)))
        rad = math.radians(tilt_deg)
        s = math.sin(rad)
        c = math.cos(rad)
        h_cells = -self._q_u * s + self._q_z * c
        lo = float(h_cells.min()) - 0.005
        hi = float(h_cells.max()) + 0.005
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if self._volume_below_height(tilt_deg, mid) < target_ml:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def hydrostatic_head_m(self, tilt_deg: float, volume_ml: float) -> float:
        """Height of free surface above neck/mouth spillover crest (>= 0 when pouring)."""
        if volume_ml <= 0.05:
            return 0.0
        h_surf = self.surface_height(tilt_deg, volume_ml)
        h_lip = self._lip_crest_height(tilt_deg)
        return float(max(0.0, h_surf - h_lip))

    def spillover_onset_angle_deg(self, volume_ml: float) -> float:
        """Minimum tilt angle (deg from upright) at which liquid reaches the neck crest."""
        if volume_ml <= 0.05:
            return 145.0
        target_ml = float(np.clip(volume_ml, 0.0, max(0.0, self.total_cavity_ml - 0.1)))
        if target_ml >= self._onset_vols_ml[0]:
            return float(self._onset_thetas[0])
        if target_ml <= self._onset_vols_ml[-1]:
            return float(self._onset_thetas[-1])
        return float(np.interp(target_ml, self._onset_vols_ml[::-1], self._onset_thetas[::-1]))

    def estimate_exit_and_flow(self, tilt_deg: float, volume_ml: float) -> tuple[float, float, float]:
        """Return (head_m, exit_speed_m_s, est_flow_ml_s) from Torricelli + neck slope."""
        head = self.hydrostatic_head_m(tilt_deg, volume_ml)
        if head <= 1e-5:
            return 0.0, 0.0, 0.0
        rad = math.radians(tilt_deg)
        neck_len = max(0.0, float(self.vessel.mouth_local[2]) - self.vessel.throat_z)
        neck_drop = max(0.0, neck_len * (-math.cos(rad)))
        # Effective gravity acceleration down neck + hydrostatic head at crest
        total_head = head + 0.5 * neck_drop
        v_exit = self.discharge_coeff * math.sqrt(2.0 * GRAVITY * total_head)
        # Active flow cross-section scales with head fraction across effective mouth diameter
        d_eff = 2.0 * self._mouth_r_eff
        fill_frac = min(1.0, head / max(0.004, d_eff))
        area = 0.5 * math.pi * (self._mouth_r_eff ** 2) * (fill_frac ** 1.25)
        flow_ml_s = v_exit * area * 1e6
        return head, v_exit, flow_ml_s

    def predict_jet_carry(
        self,
        tilt_deg: float,
        volume_ml: float,
        drop_height_m: float,
        mouth_speed_xy: float = 0.0,
    ) -> FluidPourState:
        """Compute parabolic jet horizontal carry from mouth to target catching plane."""
        onset = self.spillover_onset_angle_deg(volume_ml)
        head, v_exit, flow_ml_s = self.estimate_exit_and_flow(tilt_deg, volume_ml)
        rad = math.radians(tilt_deg)
        # Mouth axis points along (sin(theta), -cos(theta)) in (radial_pour, -z)
        vx = v_exit * math.sin(rad) + mouth_speed_xy
        vz_down = v_exit * (-math.cos(rad))  # positive downward
        dz = max(0.004, float(drop_height_m))
        # 0.5*g*t^2 + vz_down*t - dz = 0
        disc = max(0.0, vz_down * vz_down + 2.0 * GRAVITY * dz)
        t_flight = (-vz_down + math.sqrt(disc)) / GRAVITY if v_exit > 1e-4 or dz > 0 else 0.0
        carry = max(0.0, vx * t_flight)
        return FluidPourState(
            tilt_deg=float(tilt_deg),
            volume_ml=float(volume_ml),
            onset_deg=float(onset),
            head_m=float(head),
            exit_speed_m_s=float(v_exit),
            est_flow_ml_s=float(flow_ml_s),
            jet_carry_m=float(carry),
            flight_time_s=float(t_flight),
        )

    def recommended_mouth_offset_xy(
        self,
        tilt_deg: float,
        volume_ml: float,
        drop_height_m: float,
        *,
        closing: bool = False,
        mouth_speed_xy: float = 0.0,
    ) -> float:
        """Signed upstream radial offset from target rim center (positive = toward holder side).

        Positions the mouth so the ballistic jet lands near the target center while keeping
        the upright bottle body outside the target rim until tilted past safe clearance.
        """
        state = self.predict_jet_carry(tilt_deg, volume_ml, drop_height_m, mouth_speed_xy=mouth_speed_xy)
        onset = state.onset_deg
        # Reference active-pour carry so mouth settles cleanly upstream BEFORE flow erupts
        ref_state = self.predict_jet_carry(max(tilt_deg, onset + 6.0), volume_ml, drop_height_m)
        max_aim = 0.62 * self.target_inner_radius_m
        active_aim = min(max_aim, max(0.005, 0.85 * ref_state.jet_carry_m))
        live_aim = min(max_aim, max(0.005, 0.85 * state.jet_carry_m)) if state.head_m > 1e-4 else active_aim

        standoff_rad = self.target_inner_radius_m + self.vessel.outer_radius + 0.035
        pre_margin = max(14.0, 0.22 * onset)
        if closing:
            if tilt_deg >= onset - 8.0:
                return live_aim
            s = min(1.0, max(0.0, (onset - 8.0 - tilt_deg) / max(18.0, onset - 8.0)))
            return active_aim + (standoff_rad * 0.65) * (s * s)

        if tilt_deg <= onset - pre_margin:
            frac = max(0.0, min(1.0, tilt_deg / max(1.0, onset - pre_margin)))
            blend = 0.5 * (1.0 - math.cos(math.pi * frac))
            return standoff_rad * (1.0 - 0.72 * blend) + active_aim * (0.72 * blend)
        if tilt_deg < onset:
            frac = (tilt_deg - (onset - pre_margin)) / max(1.0, pre_margin)
            blend = 0.5 * (1.0 - math.cos(math.pi * frac))
            start_off = 0.28 * standoff_rad + 0.72 * active_aim
            return start_off * (1.0 - blend) + active_aim * blend
        return live_aim

    def slosh_angular_limits(self) -> tuple[float, float]:
        """Return (max_omega_deg_s, max_alpha_deg_s2) bounded by first slosh natural mode."""
        r_eff = max(0.012, float(np.max(self.vessel.inner_r)))
        omega_slosh = math.sqrt(1.841 * GRAVITY / r_eff)  # rad/s (~27 rad/s for wine bottle)
        # Keep dynamic wave amplitude < 0.08 * R_eff over lever arm ~ 0.12 m
        lever = max(0.05, abs(float(self.vessel.mouth_local[2])) * 0.8)
        max_alpha_rad = min(1.6, 0.08 * GRAVITY / lever)
        max_omega_rad = min(1.2, 0.06 * omega_slosh * r_eff / lever)
        return math.degrees(max_omega_rad), math.degrees(max_alpha_rad)

    def adaptive_closing_reserve_ml(
        self,
        tilt_deg: float,
        volume_ml: float,
        measured_flow_ml_s: float,
        in_flight_ml: float,
        target_volume_ml: float,
        close_rate_deg_s: float = 40.0,
    ) -> float:
        """Predict additional volume that enters target while tilting back below onset."""
        onset = self.spillover_onset_angle_deg(volume_ml)
        _, _, est_flow = self.estimate_exit_and_flow(tilt_deg, volume_ml)
        active_flow = max(float(measured_flow_ml_s), 0.35 * est_flow)
        delta_deg = max(2.0, tilt_deg - max(0.0, onset - 5.0))
        t_close = delta_deg / max(10.0, close_rate_deg_s)
        # Triangular drain integral during angular closure + already airborne fluid
        drain_ml = 0.5 * active_flow * t_close + 0.15 * float(in_flight_ml)
        return float(min(max(0.6, drain_ml), max(0.8, 0.38 * target_volume_ml)))


_SMALL_POUR_RE = re.compile(r"少し|ちょっと|少々|\ba\s+little\b|\bsplash\b|\bsip\b|\btaste\b", re.I)
_ALL_POUR_RE = re.compile(r"全部|すべて|全て|残り全部|空になるまで|\b(?:all|everything|empty)\b", re.I)


def recommended_pour_volume_ml(state: dict | None = None, instruction: str = "") -> tuple[float, str]:
    """Compute a spill-safe, comfortable default pour volume from glass capacity and bottle reserve.

    Caps at the receiving glass's comfortable drinking fill level (`glass_comfortable_ml`,
    widest-bowl freeboard line ~73 mL) bounded by the bottle's pourable volume (`bottle_pourable_ml`),
    or uses nearly the full remaining bottle volume when the user explicitly asks to pour all.
    """
    from backend.app.simulation.genesis_backend.wine import (
        BOTTLE_POUR_RESERVE_ML,
        GLASS_COMFORTABLE_CAPACITY_ML,
        GLASS_RIM_CAPACITY_ML,
    )

    fluid = (state or {}).get("fluid") or {}
    glass_rim = float(fluid.get("glass_capacity_ml") or GLASS_RIM_CAPACITY_ML)
    glass_comfortable = float(fluid.get("glass_comfortable_ml") or GLASS_COMFORTABLE_CAPACITY_ML)
    glass_ml = float(fluid.get("glass_ml", 0.0) or 0.0)
    glass_headroom = max(0.0, glass_comfortable - glass_ml)
    glass_max_headroom = max(0.0, glass_rim - glass_ml - 5.0)
    wants_all = bool(_ALL_POUR_RE.search(instruction or ""))

    if "bottle_pourable_ml" in fluid or "bottle_ml" in fluid:
        bottle_ml = float(fluid.get("bottle_ml", 0.0) or 0.0)
        if wants_all:
            bottle_cap = max(0.0, bottle_ml - 0.5)
            upper_ml = min(glass_max_headroom, bottle_cap)
        else:
            max_feasible = max(0.0, bottle_ml - 1.0)
            pourable = (
                max(0.0, float(fluid["bottle_pourable_ml"]))
                if "bottle_pourable_ml" in fluid
                else max(0.0, bottle_ml - BOTTLE_POUR_RESERVE_ML)
            )
            bottle_cap = pourable if pourable >= 2.0 else max_feasible
            upper_ml = min(glass_headroom, bottle_cap)
    else:
        upper_ml = glass_max_headroom if wants_all else glass_headroom

    if _SMALL_POUR_RE.search(instruction or ""):
        raw = min(upper_ml, max(5.0, round(0.30 * glass_comfortable, 1)))
        vol = max(2.0, min(glass_rim, math.floor(raw * 2.0) / 2.0))
        return float(vol), f"少量の注水指定のため、グラス安全上限内の {vol:g} mL に設定しました。"

    raw = upper_ml
    vol = max(2.0, min(glass_rim, math.floor(raw * 2.0) / 2.0))
    if wants_all:
        return (
            float(vol),
            f"全量注水の指定のため、ボトル残量とグラス上限から {vol:g} mL に設定しました。",
        )
    return (
        float(vol),
        f"注水量が未指定のため、グラスの溢れにくい適量上限（{glass_comfortable:.1f} mL・空き {glass_headroom:.1f} mL）と"
        f"ボトル残量から {vol:g} mL に設定しました。",
    )

