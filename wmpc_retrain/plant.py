"""wmpc_retrain/plant.py -- the dSPACE ASM race car as a dynamic bicycle, the training plant.

Lateral: per-wheel MF6.2 pure lateral force (the Firestone Firehawk set the ASM car runs, data/tyre_firehawk_rc2024_
mf62.json) at per-side wheel loads from the fitted ASM load model, axle force and stiffness scales, static toe-out,
and an effective trail on the yaw lever arms -- the same physics as generate_mpc_pacejka.py, whose values were read from
the sim over XIL and fitted on sim corners (2026-10-29). Steering: the controller's road-wheel command passes through
a dead time, a first-order lag and a rate limit (fitted from the dSPACE delta_cmd -> delta_meas logs), is clamped at the
actuator stop, and is scaled by the stack-to-ASM steering-ratio factor (stack assumes 15:1, ASM steers 16.16:1).
Longitudinal: the speed follows a commanded acceleration (the trainer's speed loop); only its effect on load transfer
enters the lateral dynamics.

Frame: body FLU; yaw counter-clockwise from the track's +X. Every parameter lives in `PlantParams` with its source.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

TYRE_JSON = Path(__file__).resolve().parent / "data" / "tyre_firehawk_rc2024_mf62.json"


@dataclass
class PlantParams:
    """ASM car constants. Sources in `sources`."""
    m: float = 766.0                 # [kg]
    Iz: float = 800.0                # [kg m^2]
    lf: float = 1.6785               # [m]
    lr: float = 1.2635               # [m]
    trail: float = 0.0644            # [m] shortens the front, lengthens the rear yaw lever arm
    scale_f: float = 0.97            # [-] front tyre force scale (peak and stiffness)
    scale_r: float = 0.88            # [-] rear
    kscale_f: float = 0.74           # [-] front cornering-stiffness scale on top of scale_f
    kscale_r: float = 0.95           # [-] rear
    toe_f: float = 0.000349          # [rad] static toe-out per wheel, front
    toe_r: float = 0.003211          # [rad] rear
    load: List[float] = field(default_factory=lambda: [3181.0, 4322.0, 0.543, 1.293, 113.3, 102.0, 115.6])
    # load = [Fz front axle static N, Fz rear static N, front aero N/(m/s)^2, rear aero N/(m/s)^2,
    #         front lateral transfer N/(m/s^2), rear lateral transfer N/(m/s^2), longitudinal transfer N/(m/s^2)]
    steer_ratio_factor: float = 15.0 / 16.16   # [-] physical road wheel / stack road-wheel units
    act_delay_s: float = 0.0         # [s] steering dead time (multiple of the 10 ms tick)
    act_tau_s: float = 0.0           # [s] steering first-order lag time constant; 0 = none
    act_rate_max: float = 10.0       # [rad/s] steering rate limit in stack units
    act_stop: float = 0.267617152    # [rad] actuator stop in stack units (max_road_wheel_angle, 230 deg wheel / 15)
    substeps: int = 5                # RK4 substeps per 10 ms tick
    sources: Dict[str, str] = field(default_factory=lambda: {
        "vehicle": "ASM_Traffic vehicle parameters read over XIL 2026-10-29 (iulart-research utils/scripts/pp_tracking/asm_xil); values as in envelope_learner/sim/pp_lateral_tuning_q2.yaml pacejka_vehicle",
        "tyre_scales_toe_trail": "pp_lateral_tuning_q2.yaml pacejka_tyre (axle calibration vs sim corners)",
        "load": "pp_lateral_tuning_q2.yaml tyre_load_model (fit of ASM wheel loads)",
        "steer_ratio_factor": "stack ratio 15 vs ASM 16.16 (wheel toe vs steering-wheel fit)",
        "actuator": "defaults until calibrate/fit_actuator.py writes the fit",
    })

    def to_dict(self) -> Dict:
        """Returns: all constants and their sources (for manifests and plant_params.json)."""
        return asdict(self)

    @classmethod
    def from_json(cls, path: str) -> "PlantParams":
        """Returns: PlantParams from a plant_params.json written by `to_json` (unknown keys are an error)."""
        return cls(**json.load(open(path)))

    def to_json(self, path: str):
        """Writes the constants and their sources."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n")


def _load_tyres():
    d = json.load(open(TYRE_JSON))
    return d["front"], d["rear"]


def _mf_fy0(c, alpha: float, Fz: float, scale: float, kscale: float) -> float:
    """MF6.2 pure lateral force [N], camber 0, nominal inflation, ISO sign (generate_mpc_pacejka.mf62_fy0)."""
    Fz = max(Fz, 1.0)
    Fz0 = c["LFZO"] * c["FNOMIN"]
    dfz = (Fz - Fz0) / Fz0
    Kya = c["PKY1"] * Fz0 * math.sin(c["PKY4"] * math.atan(Fz / (c["PKY2"] * Fz0))) * c["LKY"] * scale * kscale
    SHy = (c["PHY1"] + c["PHY2"] * dfz) * c["LHY"]
    SVy = Fz * (c["PVY1"] + c["PVY2"] * dfz) * c["LVY"] * c["LMUY"] * scale
    a_y = math.tan(alpha) + SHy
    C_y = c["PCY1"] * c["LCY"]
    D_y = (c["PDY1"] + c["PDY2"] * dfz) * c["LMUY"] * scale * Fz
    sgn = 1.0 if a_y > 0 else (-1.0 if a_y < 0 else 0.0)
    E_y = min((c["PEY1"] + c["PEY2"] * dfz) * (1 - c["PEY3"] * sgn) * c["LEY"], 1.0)
    B_y = Kya / (C_y * D_y)
    return D_y * math.sin(C_y * math.atan(B_y * a_y - E_y * (B_y * a_y - math.atan(B_y * a_y)))) + SVy


class AsmBicycle:
    """Dynamic bicycle with MF6.2 wheels and the steering actuator; advanced in 10 ms ticks."""

    TICK = 0.01   # [s]

    def __init__(self, prm: PlantParams):
        """Args:
            prm: plant constants.
        """
        self.prm = prm
        self.tf, self.tr = _load_tyres()
        n_delay = int(round(prm.act_delay_s / self.TICK))
        self._delay = deque([0.0] * n_delay, maxlen=n_delay) if n_delay > 0 else None
        self.reset(0.0, 0.0, 0.0, 20.0)

    def reset(self, X: float, Y: float, yaw: float, vx: float, vy: float = 0.0, r: float = 0.0, delta: float = 0.0):
        """Places the car. delta [rad, stack units] fills the actuator (dead time, lag) at steady state."""
        self.X, self.Y, self.yaw, self.vx, self.vy, self.r = X, Y, yaw, vx, vy, r
        self.delta_meas = delta          # actuator output, stack units [rad]
        self.ax = 0.0                    # [m/s^2] last longitudinal acceleration
        self.ay = 0.0                    # [m/s^2] last lateral acceleration (load transfer input)
        if self._delay is not None:
            self._delay.extend([delta] * self._delay.maxlen)

    def axle_forces(self, delta_phys: float, vx: float, vy: float, r: float, ax: float, ay: float):
        """Front and rear axle lateral force [N] (positive left) and the slip angles [rad]."""
        p = self.prm
        v = max(vx, 1.0)
        af = delta_phys - (vy + p.lf * r) / v
        ar = -(vy - p.lr * r) / v
        L = p.load
        tot_f = L[0] + L[2] * vx * vx - L[6] * ax
        tot_r = L[1] + L[3] * vx * vx + L[6] * ax
        fl, fr = max(0.5 * tot_f - L[4] * ay, 100.0), max(0.5 * tot_f + L[4] * ay, 100.0)
        rl, rr = max(0.5 * tot_r - L[5] * ay, 100.0), max(0.5 * tot_r + L[5] * ay, 100.0)
        Fyf = _mf_fy0(self.tf, -(af + p.toe_f), fl, p.scale_f, p.kscale_f) - _mf_fy0(self.tf, af - p.toe_f, fr, p.scale_f, p.kscale_f)
        Fyr = _mf_fy0(self.tr, -(ar + p.toe_r), rl, p.scale_r, p.kscale_r) - _mf_fy0(self.tr, ar - p.toe_r, rr, p.scale_r, p.kscale_r)
        return Fyf, Fyr, af, ar

    def _deriv(self, s, delta_phys: float, ax: float):
        X, Y, yaw, vx, vy, r = s
        p = self.prm
        Fyf, Fyr, _, _ = self.axle_forces(delta_phys, vx, vy, r, ax, self.ay)
        cd = math.cos(delta_phys)
        vy_dot = (Fyf * cd + Fyr) / p.m - vx * r
        r_dot = ((p.lf - p.trail) * Fyf * cd - (p.lr + p.trail) * Fyr) / p.Iz
        c, si = math.cos(yaw), math.sin(yaw)
        return (vx * c - vy * si, vx * si + vy * c, r, ax + vy * r, vy_dot, r_dot)

    def _actuator(self, delta_cmd: float) -> float:
        p = self.prm
        u = delta_cmd
        if self._delay is not None:
            u = self._delay[0]
            self._delay.append(delta_cmd)
        target = u
        if p.act_tau_s > 0.0:
            target = self.delta_meas + (u - self.delta_meas) * (1.0 - math.exp(-self.TICK / p.act_tau_s))
        step = max(-p.act_rate_max * self.TICK, min(p.act_rate_max * self.TICK, target - self.delta_meas))
        self.delta_meas = max(-p.act_stop, min(p.act_stop, self.delta_meas + step))
        return self.delta_meas

    def step(self, delta_cmd: float, ax_cmd: float):
        """Advances one 10 ms tick.

        Args:
            delta_cmd: controller steering command, road wheel in stack units [rad].
            ax_cmd: longitudinal acceleration [m/s^2] from the speed loop.
        """
        delta_phys = self._actuator(delta_cmd) * self.prm.steer_ratio_factor
        h = self.TICK / self.prm.substeps
        s = (self.X, self.Y, self.yaw, self.vx, self.vy, self.r)
        for _ in range(self.prm.substeps):
            k1 = self._deriv(s, delta_phys, ax_cmd)
            k2 = self._deriv(tuple(a + 0.5 * h * b for a, b in zip(s, k1)), delta_phys, ax_cmd)
            k3 = self._deriv(tuple(a + 0.5 * h * b for a, b in zip(s, k2)), delta_phys, ax_cmd)
            k4 = self._deriv(tuple(a + h * b for a, b in zip(s, k3)), delta_phys, ax_cmd)
            s = tuple(a + h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4))
            # lateral acceleration for the next substep's load transfer: vy_dot + vx r
            d = self._deriv(s, delta_phys, ax_cmd)
            self.ay = d[4] + s[3] * s[5]
        self.X, self.Y, self.yaw, self.vx, self.vy, self.r = s
        self.ax = ax_cmd

    @property
    def beta(self) -> float:
        """Returns: body sideslip angle [rad]."""
        return math.atan2(self.vy, max(self.vx, 0.1))
