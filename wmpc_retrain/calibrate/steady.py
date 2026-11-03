"""wmpc_retrain/calibrate/steady.py -- steady-state cornering of the plant, and the understeer fit to the ASM car.

The ASM car's steady steering law, measured on dSPACE anchor laps (quasi-steady segments: |a_y| > 2 m/s^2, steering
and yaw rate nearly constant), is delta_meas = c_L * L * kappa + c_ay * a_y (stack steering units, L = 2.942 m,
kappa = r / v from the true yaw rate). `steady_coeffs` computes the same two coefficients for the plant by solving the
steady corner exactly at the measured (v, kappa) points, and `fit` adjusts the steering-ratio factor (which sets c_L)
and the front cornering-stiffness scale (which sets c_ay) until both match.

    python3 -m wmpc_retrain.calibrate.steady RUN_DIR [RUN_DIR ...] [--write plant_params.json]
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
from scipy.optimize import fsolve, least_squares

from ..plant import AsmBicycle, PlantParams
from .replay import load_uniform

L_ASM = 2.942   # [m] lf + lr of the ASM car


def measured_coeffs(d, ratio_units: bool = True):
    """Steady steering law of a logged run.

    Args:
        d: uniform log (replay.load_uniform).
    Returns:
        (c_L [-], c_ay [rad per m/s^2], n_samples, the (v, kappa) samples used) in stack steering units.
    """
    v, r, delta = d.v.values, d.yaw_rate_true.values, d.delta_meas.values
    ay, kap = v * r, r / v
    dd, dr = np.gradient(delta) / 0.01, np.gradient(r) / 0.01
    s = (v > 15) & (np.abs(ay) > 2) & (np.abs(dd) < 0.02) & (np.abs(dr) < 0.05)
    A = np.vstack([L_ASM * kap[s], ay[s], np.ones(s.sum())]).T
    c = np.linalg.lstsq(A, delta[s], rcond=None)[0]
    return c[0], c[1], int(s.sum()), np.vstack([v[s], kap[s]]).T


def steady_delta(prm: PlantParams, v: float, kappa: float) -> float:
    """Steering command (stack units) that holds a steady corner of curvature kappa at speed v.

    Args:
        prm: plant constants.
        v: speed [m/s].
        kappa: path curvature [1/m] (left positive).
    Returns:
        delta_meas [rad] at steady state.
    """
    pl = AsmBicycle(prm)
    r = v * kappa
    pl.ay = v * r

    def eq(z):
        d_phys, vy = z
        Fyf, Fyr, _, _ = pl.axle_forces(d_phys, v, vy, r, 0.0, v * r)
        cd = np.cos(d_phys)
        return [(Fyf * cd + Fyr) / prm.m - v * r,
                ((prm.lf - prm.trail) * Fyf * cd - (prm.lr + prm.trail) * Fyr) / prm.Iz]
    d_phys, _ = fsolve(eq, [L_ASM * kappa, 0.0], xtol=1e-12)
    return float(d_phys / prm.steer_ratio_factor)


def steady_coeffs(prm: PlantParams, vk: np.ndarray):
    """The plant's (c_L, c_ay) over the given (v, kappa) samples, fitted the same way as measured_coeffs."""
    dm = np.array([steady_delta(prm, v, k) for v, k in vk])
    ay = vk[:, 0] ** 2 * vk[:, 1]
    A = np.vstack([L_ASM * vk[:, 1], ay, np.ones(len(vk))]).T
    c = np.linalg.lstsq(A, dm, rcond=None)[0]
    return c[0], c[1]


def fit(prm: PlantParams, vk: np.ndarray, target_cL: float, target_cay: float) -> PlantParams:
    """Adjusts steer_ratio_factor and kscale_f so the plant's steady law matches the target coefficients."""
    def res(z):
        p = replace(prm, steer_ratio_factor=z[0], kscale_f=z[1])
        cL, cay = steady_coeffs(p, vk)
        return [(cL - target_cL) / target_cL, (cay - target_cay) / target_cay]
    sol = least_squares(res, [prm.steer_ratio_factor, prm.kscale_f], bounds=([0.7, 0.2], [1.3, 2.0]), xtol=1e-6)
    return replace(prm, steer_ratio_factor=float(sol.x[0]), kscale_f=float(sol.x[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--base", default=None, help="plant_params.json to start from (default PlantParams())")
    ap.add_argument("--write", default=None)
    ap.add_argument("--n-sub", type=int, default=150, help="(v, kappa) samples used per run")
    a = ap.parse_args()
    prm = PlantParams.from_json(a.base) if a.base else PlantParams()
    cLs, cays, vks = [], [], []
    rng = np.random.default_rng(0)
    for r in a.runs:
        cL, cay, n, vk = measured_coeffs(load_uniform(r))
        cLs.append(cL); cays.append(cay)
        vks.append(vk[rng.choice(len(vk), size=min(a.n_sub, len(vk)), replace=False)])
        print(f"{r.split('/')[-1][:24]}: c_L {cL:.4f}  c_ay {np.degrees(cay) * 9.81:.4f} deg/g  (n={n})")
    tL, tay = float(np.mean(cLs)), float(np.mean(cays))
    vk = np.vstack(vks)
    c0 = steady_coeffs(prm, vk)
    print(f"target c_L {tL:.4f} c_ay {np.degrees(tay) * 9.81:.4f} deg/g; plant now c_L {c0[0]:.4f} c_ay {np.degrees(c0[1]) * 9.81:.4f}")
    new = fit(prm, vk, tL, tay)
    c1 = steady_coeffs(new, vk)
    print(f"fitted steer_ratio_factor {new.steer_ratio_factor:.4f} kscale_f {new.kscale_f:.4f}: "
          f"c_L {c1[0]:.4f} c_ay {np.degrees(c1[1]) * 9.81:.4f} deg/g")
    if a.write:
        new.sources["steer_ratio_factor"] = new.sources["kscale_f"] = (
            f"calibrate/steady.py: steady steering law of {len(a.runs)} dSPACE anchor laps, "
            f"c_L {tL:.4f}, c_ay {np.degrees(tay) * 9.81:.4f} deg/g (stack units)")
        new.to_json(a.write)
        print("wrote", a.write)


if __name__ == "__main__":
    main()
