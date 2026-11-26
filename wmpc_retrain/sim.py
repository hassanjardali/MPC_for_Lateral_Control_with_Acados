"""wmpc_retrain/sim.py -- the closed loop: planner model -> deployed lateral MPC -> ASM plant, one 10 ms tick at a time.

Each tick: project the car on the raceline, build the planner's local path, assemble x0 / the horizon sweep / the
observation with the stack's own code (wmpc_preproc), choose theta (anchor, policy, or a fixed vector), load the
deployed OCP through the controller object (WmpcController: weights in p_global; stable.StableController: weights in
the stage parameters, with the stable controller's references), solve it once (SQP-RTI, as the car), integrate the
command as the car does (current_delta += u0 * Tf/N), and advance the plant. A speed loop makes the car follow the
published speed.

`Loop.run_lap` drives from the current state to the next start/finish crossing and returns the lap's metrics and its
per-tick log. Metrics follow utils/scripts/wmpc_experiments/metrics.py (n_rms over MPC ticks, the controller's n).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .plant import AsmBicycle, PlantParams
from .track import Track, Profile, Pose

SPEED_BINS = [(0.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 99.0)]   # [m/s]
FAIL_N_MAX = 2.5            # [m] |n| above this is a failure (fail_n_max in the campaign)
MPC_SWITCH_V = 9.0          # [m/s] mpc_switching_velocity in the paper-sims PP_sim config
LOG_COLS = ["lap", "t", "s_planner", "v", "v_ref", "vy", "r", "ax", "ay", "beta", "n", "ndot", "psi", "psidot",
            "delta_cmd", "delta_meas", "u0", "lat", "status", "clip_mask"] + \
           [f"obs_{i}" for i in range(6)] + [f"theta_{i}" for i in range(7)] + [f"g_{i}" for i in range(7)]


@dataclass
class SpeedLoop:
    """Longitudinal tracking of the published speed (stands in for the stack's speed controller)."""
    k_v: float = 2.0          # [1/s] speed-error gain
    a_min: float = -15.0      # [m/s^2]
    a_max: float = 12.0       # [m/s^2]

    def __call__(self, v: float, v_target: float, a_ff: float) -> float:
        """Returns: acceleration command [m/s^2]."""
        return float(np.clip(a_ff + self.k_v * (v_target - v), self.a_min, self.a_max))


def lap_metrics(d: pd.DataFrame) -> Dict:
    """Metrics of one lap's log (MPC ticks only).

    Args:
        d: per-tick log rows of one lap.
    Returns:
        n_rms, n_abs_max, n_abs_p95, psi_rms [rad], delta_rate_rms [rad/s], u0_rms, v_mean/v_max [m/s],
        ay_max [m/s^2], beta_max [deg], clip_frac, solver failures, and n_rms per speed bin (with tick counts).
    """
    a = d[d.v >= MPC_SWITCH_V]
    if a.empty:
        return {"n_ticks": 0}
    rate = np.gradient(a.delta_cmd.values, a.t.values) if len(a) > 2 else np.zeros(1)
    out = {"n_ticks": int(len(a)), "duration_s": float(a.t.iloc[-1] - a.t.iloc[0]),
           "v_mean": float(a.v.mean()), "v_max": float(a.v.max()),
           "n_rms": float(np.sqrt(np.mean(a.n ** 2))), "n_abs_max": float(a.n.abs().max()),
           "n_abs_p95": float(np.percentile(a.n.abs(), 95)), "psi_rms": float(np.sqrt(np.mean(a.psi ** 2))),
           "delta_rate_rms": float(np.sqrt(np.mean(rate ** 2))), "u0_rms": float(np.sqrt(np.mean(a.u0 ** 2))),
           "ay_max": float(a.ay.abs().max()), "beta_max_deg": float(np.degrees(a.beta.abs().max())),
           "clip_frac": float((a.clip_mask != 0).mean()), "solver_fail": int((a.status != 0).sum()),
           "g_mean": [float(a[f"g_{i}"].mean()) for i in range(7)]}
    for lo, hi in SPEED_BINS:
        b = a[(a.v >= lo) & (a.v < hi)]
        key = f"n_rms_v{int(lo)}_{int(hi)}"
        out[key] = float(np.sqrt(np.mean(b.n ** 2))) if len(b) else float("nan")
        out[key + "_ticks"] = int(len(b))
    return out


@dataclass
class SensorModel:
    """How the plant's state reaches the controller (localization, planner path)."""
    hold_ticks: int = 1               # localization updates every this many 10 ms ticks, held in between
    yaw_rate_scale: float = 1.0       # controller yaw rate = this x the yaw rate averaged since the last update; the
                                      # dSPACE odometry divides a 100 ms yaw change by 0.01 s (fitted 8.5x)
    vy_measured: bool = True          # False: the controller gets v_y = 0
    heading_lead: float = 1.0         # [m] path heading = raceline tangent this far ahead (segment headings, ~spacing/2)
    loc_ref_x: float = 2.0            # [m] the localization reports a point this far ahead of the centre of gravity, and
                                      # the controller steers that point onto the path. Fitted on the 10 ms dSPACE
                                      # anchor: psi = -(loc_ref_x + heading_lead) kappa plus sideslip reproduces its psi
                                      # RMS (0.0309 vs 0.0307 rad) and n(s) (corr 0.97); the May-19 car shows the same
                                      # psi ~ -4.1 kappa, so the car preset uses the same value

    @classmethod
    def dspace_campaign(cls) -> "SensorModel":
        """The Sep-2026 dSPACE wMPC campaign: INSPVA every 100 ms, yaw rate by differencing over dt 0.01 s (8.5x)."""
        return cls(hold_ticks=10, yaw_rate_scale=8.5, vy_measured=False)

    @classmethod
    def car(cls) -> "SensorModel":
        """The car: 100 Hz state estimate with a measured yaw rate and lateral velocity."""
        return cls()

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


class WmpcController:
    """The weighted MPC's per-tick solver loading: stage parameters as wmpc_preproc builds them, theta in p_global."""

    kind = "wmpc"

    def __init__(self, nominal):
        """Args:
            nominal: the weighted MPC's nominal solver.
        """
        self.nominal = nominal

    def load_nominal(self, hz, theta: np.ndarray):
        """Writes x0, the stage parameters and theta into the nominal solver.

        Args:
            hz: the tick's wmpc_preproc.Horizon.
            theta: (7,) weights (p_global).
        """
        nom = self.nominal
        nom.set(0, "lbx", hz.x0)
        nom.set(0, "ubx", hz.x0)
        nom.set_flat("p", hz.p.ravel())
        nom.set_p_global_and_precompute_dependencies(theta)

    def seed_sensitivity(self, sens, hz, theta: np.ndarray):
        """Seeds the sensitivity solver with the nominal iterate, x0, the shared stage parameters and theta.

        Args:
            sens: the sensitivity solver (same parameter layout as the nominal).
            hz: the tick's Horizon.
            theta: the weights of the nominal solve.
        """
        for f in ("x", "u", "pi", "p"):
            sens.set_flat(f, self.nominal.get_flat(f))
        sens.set(0, "lbx", hz.x0)
        sens.set(0, "ubx", hz.x0)
        sens.set_p_global_and_precompute_dependencies(theta)


class Loop:
    """One car on one track with one controller instance."""

    def __init__(self, track: Track, plant_prm: PlantParams, nominal, pre, cprm, theta_base: np.ndarray,
                 speed: Optional[SpeedLoop] = None, clamp_delta_cmd: bool = False,
                 sensors: Optional["SensorModel"] = None, ctrl=None):
        """Args:
            track: raceline.
            plant_prm: plant constants.
            nominal: the deployed nominal acados solver.
            pre: the stack's wmpc_preproc module.
            cprm: wmpc_preproc.ControllerParams.
            theta_base: (7,) anchor weights.
            speed: speed loop (default SpeedLoop()).
            clamp_delta_cmd: clamp the integrated command at the actuator stop (the windup fix flag).
            sensors: the measurement chain between the plant and the controller (default SensorModel.car()).
            ctrl: the controller's solver loading (load_nominal); default WmpcController(nominal).
        """
        self.sens = sensors or SensorModel.car()
        self.track, self.nominal, self.pre, self.cprm = track, nominal, pre, cprm
        self.ctrl = ctrl or WmpcController(nominal)
        self.plant = AsmBicycle(plant_prm)
        self.theta_base = np.asarray(theta_base, float)
        self.speed = speed or SpeedLoop()
        self.clamp = clamp_delta_cmd
        self.profile: Optional[Profile] = None
        self._table = None

    def set_profile(self, profile: Profile):
        """Sets the published speed profile (recomputes the local-path timing table)."""
        self.profile = profile
        self._table = self.track.arrival_table(profile)

    def place(self, s_planner: float, lateral: float = 0.0, v: Optional[float] = None):
        """Puts the car on the raceline at a planner station, at the profile speed, steering at the feedforward,
        and resets the controller state (integrated command, kappa_prev).

        Args:
            s_planner: planner-frame station [m].
            lateral: initial offset, left positive [m].
            v: initial speed [m/s]; default the profile speed there.
        """
        s = float(self.track.chord_s(s_planner))
        pose = self.track.pose_at(s, lateral)
        v0 = float(self.profile(s_planner)) if v is None else v
        k = float(self.track.curvature(s))
        d0 = math.atan(k * self.cprm.wheelbase)
        r0 = v0 * k
        self.plant.reset(pose.X, pose.Y, pose.yaw, v0, 0.0, r0, d0 / self.plant.prm.steer_ratio_factor)
        self.delta_cmd = d0 / self.plant.prm.steer_ratio_factor
        self.kappa_prev = 0.0
        self.track.reset_projection()
        self.s_chord, _ = self.track.project(pose.X, pose.Y)
        self._proj_i = self.track._last_i          # each loop keeps its own projection hint (the Track is shared)
        self.odo = 0.0
        self.t = 0.0
        self.tick = 0
        self._snap = None
        self._yaw_prev = pose.yaw

    def run_lap(self, theta_fn: Callable, lap: int, on_solve: Optional[Callable] = None,
                max_s: float = 400.0, record: bool = True, stop_at_line: bool = True):
        """Drives until the next start/finish crossing (or a failure).

        Args:
            theta_fn: obs -> (theta clipped, clip_mask, g) for this tick.
            lap: lap number written to the log.
            on_solve: callback(hz, theta, odo) after each successful nominal solve (training hook).
            max_s: give-up time [s].
            record: keep the per-tick log.
            stop_at_line: end at the start/finish crossing (False: run max_s).
        Returns:
            (status str "lap" | "fail_n" | "fail_solver" | "timeout", log DataFrame or None).
        """
        tr, pl, prm, pre = self.track, self.plant, self.cprm, self.pre
        rows: List = []
        s_pl_prev = float(tr.planner_s(self.s_chord))
        n_solver_fail = 0
        t_end = self.t + max_s
        while self.t < t_end:
            tr._last_i = self._proj_i
            s_chord, lat = tr.project(pl.X, pl.Y)
            self._proj_i = tr._last_i
            ds = (s_chord - self.s_chord + 0.5 * tr.length) % tr.length - 0.5 * tr.length
            self.odo += ds
            self.s_chord = s_chord
            s_pl = float(tr.planner_s(s_chord))
            if stop_at_line and s_pl_prev > tr.length - 50.0 and s_pl < 50.0:
                return "lap", (pd.DataFrame(rows, columns=LOG_COLS) if record else None)
            s_pl_prev = s_pl
            sm = self.sens
            if self._snap is None or self.tick % sm.hold_ticks == 0:      # localization update
                cy, sy = math.cos(pl.yaw), math.sin(pl.yaw)
                pose = Pose(pl.X + sm.loc_ref_x * cy, pl.Y + sm.loc_ref_x * sy, pl.yaw)
                s_ref = (s_chord + sm.loc_ref_x) % tr.length
                x, y, h, vel = tr.local_path_fast(pose, s_ref, self.profile, self._table, sm.heading_lead)
                if self._snap is not None:
                    dyaw = math.atan2(math.sin(pl.yaw - self._yaw_prev), math.cos(pl.yaw - self._yaw_prev))
                    omega = sm.yaw_rate_scale * dyaw / (AsmBicycle.TICK * sm.hold_ticks)
                else:
                    omega = sm.yaw_rate_scale * pl.r
                self._yaw_prev = pl.yaw
                self._snap = (pre.LocalPath(x, y, h, vel),
                              pre.VehicleState(v_x=pl.vx, v_y=pl.vy if sm.vy_measured else 0.0, omega_yaw=omega))
            path, st = self._snap
            vel = path.velocity
            self.tick += 1
            hz = pre.build_horizon(path, st, self.delta_cmd, self.kappa_prev, prm)
            theta, cmask, g = theta_fn(hz.obs)
            nom = self.nominal
            self.ctrl.load_nominal(hz, theta)
            status = nom.solve()
            u0 = 0.0
            if status == 0:
                u0 = float(nom.get(0, "u")[0])
                if on_solve is not None:
                    on_solve(hz, theta, self.odo)
            else:
                n_solver_fail += 1
            self.delta_cmd += u0 * prm.dt
            if self.clamp:
                self.delta_cmd = max(-pl.prm.act_stop, min(pl.prm.act_stop, self.delta_cmd))
            self.kappa_prev = float(hz.kappa_pred[1])
            v_t = float(vel[0])
            v_next = float(vel[min(5, len(vel) - 1)])
            a_ff = (v_next - v_t) / (5 * 0.02)
            ax = self.speed(pl.vx, v_t, a_ff)
            if record:
                rows.append((lap, self.t, s_pl, pl.vx, v_t, pl.vy, pl.r, pl.ax, pl.ay, pl.beta, hz.x0[0], hz.x0[1],
                             hz.x0[2], hz.x0[3], self.delta_cmd, pl.delta_meas, u0, lat, status, cmask,
                             *hz.obs, *theta, *g))
            pl.step(self.delta_cmd, ax)
            self.t += AsmBicycle.TICK
            if abs(hz.x0[0]) > FAIL_N_MAX or not np.isfinite(pl.vy):
                return "fail_n", (pd.DataFrame(rows, columns=LOG_COLS) if record else None)
            if n_solver_fail > 50:
                return "fail_solver", (pd.DataFrame(rows, columns=LOG_COLS) if record else None)
        return "timeout", (pd.DataFrame(rows, columns=LOG_COLS) if record else None)


def anchor_theta_fn(theta_base: np.ndarray, lo=0.1, hi=40.0) -> Callable:
    """A theta_fn that always answers theta_base (lambda = 0).

    Args:
        theta_base: (7,) anchor weights.
        lo, hi: clip bounds (scalars or (7,)); the defaults are the weighted MPC's, the stable controller passes its
            own (theta_base * exp(-+c)), which leave the anchor untouched.
    Returns:
        obs -> (theta, clip mask 0, g = 0).
    """
    tb = np.clip(np.asarray(theta_base, float), lo, hi)
    z = np.zeros(7)
    return lambda obs: (tb, 0, z)


def fixed_theta_fn(theta: np.ndarray, theta_base: np.ndarray, lo=0.1, hi=40.0) -> Callable:
    """A theta_fn answering a fixed (clipped) theta, with g = ln(theta / theta_base).

    Args:
        theta: (7,) weights.
        theta_base: (7,) anchor weights.
        lo, hi: clip bounds (scalars or (7,)); defaults are the weighted MPC's.
    Returns:
        obs -> (theta clipped, clip mask, g).
    """
    th_u = np.asarray(theta, float)
    th = np.clip(th_u, lo, hi)
    from .policy import clip_mask
    g = np.log(th / np.asarray(theta_base, float))
    m = clip_mask(th_u, np.broadcast_to(lo, 7), np.broadcast_to(hi, 7))
    return lambda obs: (th, m, g)
