"""wmpc_retrain/calibrate/replay.py -- open-loop replay of dSPACE logs through the plant (calibration gate C3).

Each window starts the plant from the logged state (speed v, sideslip beta_true -> v_y, yaw rate yaw_rate_true,
steering at delta_meas), then drives it for `win_s` with the logged steering command through the plant's actuator and
the logged speed (imposed tick by tick), and compares the plant's yaw rate, lateral acceleration and sideslip with the
ASM truth columns. Errors are normalized by the RMS of the truth signal over the same windows.

Also used by fit_plant.py to choose the actuator dead time and the steering-ratio factor that minimize the yaw-rate
error. Columns used: stamp, mpc_active, v, delta_cmd, delta_meas, yaw_rate_true [rad/s], ay_true [m/s^2],
beta_true [deg].
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..plant import AsmBicycle, PlantParams


def load_uniform(run_dir: str) -> pd.DataFrame:
    """The run's MPC ticks of its eval laps, resampled on a uniform 10 ms grid.

    Returns:
        DataFrame with t [s] from 0 and the replay columns.
    """
    d = pd.read_csv(Path(run_dir) / "control_debug.csv")
    man = json.loads((Path(run_dir) / "run_manifest.json").read_text())
    laps = man.get("eval_lap_numbers") or []
    if laps:
        d = d[d.lap.isin(laps)]
    d = d[d.mpc_active == 1]
    t = d.stamp.values
    tu = np.arange(t[0], t[-1], 0.01)
    out = {"t": tu - tu[0]}
    for c in ("v", "delta_cmd", "delta_meas", "yaw_rate_true", "ay_true", "beta_true", "s", "kappa", "n"):
        out[c] = np.interp(tu, t, d[c].values)
    return pd.DataFrame(out)


def windows(d: pd.DataFrame, win_s: float, n_win: int, v_min: float, rng: np.random.Generator) -> List[int]:
    """Returns: start indices of n_win non-overlapping windows with v >= v_min throughout."""
    w = int(win_s / 0.01)
    ok = (d.v.values >= v_min).astype(int)
    good = np.convolve(ok, np.ones(w, int), "valid") == w
    starts = np.where(good)[0]
    rng.shuffle(starts)
    chosen: List[int] = []
    for s in starts:
        if all(abs(s - c) >= w for c in chosen):
            chosen.append(int(s))
        if len(chosen) >= n_win:
            break
    return sorted(chosen)


def replay(d: pd.DataFrame, starts: List[int], prm: PlantParams, win_s: float, drive: str = "cmd") -> Dict:
    """Runs the windows and returns per-window traces.

    Args:
        d: uniform log (load_uniform).
        starts: window start indices.
        prm: plant constants.
        win_s: window length [s].
        drive: "cmd" (delta_cmd through the actuator) or "meas" (delta_meas applied directly, no actuator).
    Returns:
        {"r", "ay", "beta" (plant, deg), "r_true", "ay_true", "beta_true", "v"}: arrays (n_win, steps).
    """
    w = int(win_s / 0.01)
    keys = ("r", "ay", "beta", "r_true", "ay_true", "beta_true", "v")
    out = {k: np.zeros((len(starts), w)) for k in keys}
    p_meas = replace(prm, act_delay_s=0.0, act_tau_s=0.0)
    for j, i0 in enumerate(starts):
        pl = AsmBicycle(prm if drive == "cmd" else p_meas)
        v0 = d.v.values[i0]
        b0 = np.radians(d.beta_true.values[i0])
        pl.reset(0.0, 0.0, 0.0, v0, v0 * np.tan(b0), d.yaw_rate_true.values[i0], d.delta_meas.values[i0])
        if drive == "cmd" and pl._delay is not None:        # actuator history = the logged commands before i0
            nd = pl._delay.maxlen
            hist = d.delta_cmd.values[max(0, i0 - nd):i0]
            pl._delay.clear()
            pl._delay.extend(list(np.concatenate([np.full(nd - len(hist), hist[0] if len(hist) else 0.0), hist])))
        for k in range(w):
            i = i0 + k
            out["r"][j, k], out["ay"][j, k], out["beta"][j, k] = pl.r, pl.ay, np.degrees(pl.beta)
            out["r_true"][j, k], out["ay_true"][j, k] = d.yaw_rate_true.values[i], d.ay_true.values[i]
            out["beta_true"][j, k], out["v"][j, k] = d.beta_true.values[i], d.v.values[i]
            u = d.delta_cmd.values[i] if drive == "cmd" else d.delta_meas.values[i]
            ax = (d.v.values[min(i + 1, len(d) - 1)] - d.v.values[i]) / 0.01
            pl.step(u, ax)
            pl.vx = d.v.values[min(i + 1, len(d) - 1)]          # speed imposed from the log
    return out


def scores(o: Dict, skip: int = 20) -> Dict:
    """Normalized errors over all windows (first `skip` ticks of each window dropped: the load-transfer state
    starts from zero lateral acceleration).

    Returns:
        {"r_nrmse", "ay_nrmse" [-], "beta_rmse_deg", "r_bias", "per_bin": {...}}.
    """
    def nr(a, b):
        e, t = a[:, skip:] - b[:, skip:], b[:, skip:]
        return float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(t ** 2)))
    res = {"r_nrmse": nr(o["r"], o["r_true"]), "ay_nrmse": nr(o["ay"], o["ay_true"]),
           "beta_rmse_deg": float(np.sqrt(np.mean((o["beta"][:, skip:] - o["beta_true"][:, skip:]) ** 2))),
           "r_bias": float(np.mean(o["r"][:, skip:] - o["r_true"][:, skip:]))}
    vm = o["v"].mean(axis=1)
    per = {}
    for lo, hi in [(15, 25), (25, 35), (35, 45), (45, 99)]:
        sel = (vm >= lo) & (vm < hi)
        if sel.sum() >= 3:
            sub = {k: v[sel] for k, v in o.items()}
            per[f"{lo}-{hi}"] = {"n_win": int(sel.sum()), "r_nrmse": nr(sub["r"], sub["r_true"]),
                                 "ay_nrmse": nr(sub["ay"], sub["ay_true"])}
    res["per_bin"] = per
    return res
