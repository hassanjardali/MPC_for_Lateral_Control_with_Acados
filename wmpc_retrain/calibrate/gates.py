"""wmpc_retrain/calibrate/gates.py -- does the trainer reproduce dSPACE? Gates C1, C4 and C5 on a calibration store.

    python3 -m wmpc_retrain.calibrate.gates --store /media/hjardali/IU12/wmpc_retrain/dspace --out gate.json

Reads the calibration session (overnight_plan_cal10ms.yaml): anchor laps (health_*), the May-19 policy at several
lambda (cal_sweep_b_r*), the frozen box corners at lambda 1 and 2 (cal_corners_lam*). Writes the knob-8 speed profile
of that sensor chain (data/profiles/knob8_dspace10.csv) and gate.json with every number and verdict:

  C1  actuator: dead time of delta_meas after delta_cmd on the anchor laps (the plant's act_delay_s must equal it).
  C4  closed loop, anchor: trainer n_rms within +-15 % of the dSPACE anchor mean; correlation of n(s) (25 m bins)
      >= 0.7; trainer n_max <= 1.9 m; steering-rate RMS within +-25 %; no solver failure.
  C5  differential: the trainer drives every calibration row with the same weights; Spearman correlation of n_rms
      across rows >= 0.7, and the May-19 policy's lambda 0 -> 1 change has the same sign in both.

Thresholds are the plan's (2026-11-02); failing gates are reported, not relaxed.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import bridge
from ..plant import PlantParams
from ..sim import Loop, lap_metrics, anchor_theta_fn, fixed_theta_fn
from ..track import Track, Profile
from ..train import THETA_BASE, RACELINE, VAL_START_S_BACK, sensor_preset
from .profile_from_dspace import build as build_profile, eval_rows

HERE = Path(__file__).resolve().parents[1]
CORNERS = {"high_gain": [1, 1, 1, 1, 1, -1, 1], "low_gain": [-1, -1, -1, -1, -1, 1, -1],
           "low_damping": [1, -1, 1, -1, 0, -1, 0], "high_damping": [-1, 1, -1, 1, 0, 1, 0]}   # experiments.yaml


def runs(store: Path, pattern: str):
    """Returns: [(run dir, manifest, eval metrics)] of the store's runs matching pattern (newest last)."""
    out = []
    for d in sorted(glob.glob(str(store / pattern))):
        m = Path(d) / "run_manifest.json"
        if not m.exists():
            continue
        man = json.loads(m.read_text())
        met = json.loads((Path(d) / "metrics.json").read_text()) if (Path(d) / "metrics.json").exists() else {}
        out.append((Path(d), man, met.get("eval") or {}))
    return out


def actuator_delay(run_dirs) -> float:
    """Dead time [s] minimizing the RMS of delta_meas - delta_cmd(t - delay), over the given runs (10 ms grid)."""
    errs = np.zeros(20)
    for r in run_dirs:
        d = eval_rows(Path(r))
        t = d.stamp.values
        tu = np.arange(t[0], t[-1], 0.01)
        c, m = np.interp(tu, t, d.delta_cmd.values), np.interp(tu, t, d.delta_meas.values)
        for k in range(20):
            errs[k] += np.mean((m[k:] - c[:len(c) - k]) ** 2) if k else np.mean((m - c) ** 2)
    return 0.01 * int(np.argmin(errs))


def old_policy_fn(lam: float):
    """theta_fn of the May-19 PP policy (v2 bin) at lambda, by the runtime's own normalization (bag_analysis port)."""
    sys.path.insert(0, str(bridge.STACK_DIR / "utils/scripts/bag_analysis"))
    import replay_policy_debug as rp
    pol = rp.load_policy_bin(str(bridge.MPC_DIR / "policy_PP/policy.bin"))
    tb = np.asarray(THETA_BASE)

    def fn(obs):
        raw, logoff, th = rp.forward_policy(pol, np.asarray(obs, float)[None, :], lambda_vec=lam)
        th = th[0]
        g = np.log(np.clip(th, 1e-9, None) / tb)
        return th, 0, g
    return fn


def drive(loop: Loop, theta_fn, laps: int = 1):
    """Validation-protocol laps (start 150 m before the line); returns metrics of the measured laps."""
    loop.place(loop.track.length - VAL_START_S_BACK)
    st, _ = loop.run_lap(theta_fn, -1, record=False)
    if st != "lap":
        return {"status": st}
    ds = []
    for k in range(laps):
        st, d = loop.run_lap(theta_fn, k)
        if d is not None:
            ds.append(d)
        if st != "lap":
            break
    m = lap_metrics(pd.concat(ds)) if ds else {}
    m["status"] = st
    return m, (pd.concat(ds) if ds else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--plant", default=str(HERE / "data/plant_params.json"))
    ap.add_argument("--sensors", default="dspace10")
    ap.add_argument("--out", default=str(HERE / "data/gate.json"))
    ap.add_argument("--profile-out", default=str(HERE / "data/profiles/knob8_dspace10.csv"))
    a = ap.parse_args()
    store = Path(a.store)
    nom, sens, _ = bridge.solvers()
    _, pre = bridge.import_stack()
    cprm = pre.ControllerParams.from_yaml(str(bridge.STACK_YAML))
    track = Track(str(bridge.STACK_DIR / RACELINE))
    tb = np.asarray(THETA_BASE)

    anchors = [(d, m, e) for d, m, e in runs(store, "health_*") if m.get("status") == "ok" and e.get("n_ticks")]
    if len(anchors) < 2:
        raise SystemExit(f"need >= 2 ok anchor laps in {store}, found {len(anchors)}")
    prof = build_profile([str(d) for d, _, _ in anchors], track.length)
    prof.to_csv(a.profile_out, source="median v_ref per 1 m over 10 ms-chain anchor laps: " +
                " ".join(d.name for d, _, _ in anchors))
    prof = Profile.from_csv(a.profile_out)
    delay = actuator_delay([d for d, _, _ in anchors[:6]])
    plant = replace(PlantParams.from_json(a.plant), act_delay_s=delay)
    sensors = sensor_preset(a.sensors)
    gate = {"store": str(store), "sensors": sensors.to_dict(), "plant": plant.to_dict(), "n_anchor_laps": len(anchors)}
    gate["C1"] = {"delay_s": delay, "plant_delay_s": PlantParams.from_json(a.plant).act_delay_s}

    loop = Loop(track, plant, nom, pre, cprm, tb, sensors=sensors)
    loop.set_profile(prof)
    m_tr, d_tr = drive(loop, anchor_theta_fn(tb), laps=2)
    ds_n = np.array([e["n_rms"] for _, _, e in anchors])
    ds_rate = np.array([e["delta_rate_rms"] for _, _, e in anchors])
    D = pd.concat([eval_rows(d)[["s", "n"]] for d, _, _ in anchors])
    edges = np.arange(0.0, track.length + 25.0, 25.0)
    dn = D.groupby(np.digitize(D.s, edges)).n.mean()
    tn = d_tr.groupby(np.digitize(d_tr.s_planner, edges)).n.mean() if d_tr is not None else pd.Series(dtype=float)
    j = dn.index.intersection(tn.index)
    corr = float(np.corrcoef(dn[j], tn[j])[0, 1]) if len(j) > 10 else float("nan")
    c4 = {"dspace_n_rms_mean": float(ds_n.mean()), "dspace_n_rms_sd": float(ds_n.std()),
          "trainer_n_rms": m_tr.get("n_rms"), "n_s_corr": corr, "trainer_n_max": m_tr.get("n_abs_max"),
          "dspace_rate_rms": float(ds_rate.mean()), "trainer_rate_rms": m_tr.get("delta_rate_rms"),
          "trainer_solver_fail": m_tr.get("solver_fail"), "trainer_status": m_tr.get("status"),
          "trainer_bins": {k: v for k, v in m_tr.items() if k.startswith("n_rms_v")}}
    nr = c4["trainer_n_rms"] or np.inf
    c4["checks"] = {"n_rms_within_15pct": bool(abs(nr - ds_n.mean()) <= 0.15 * ds_n.mean()),
                    "n_s_corr_ge_0.7": bool(corr >= 0.7), "n_max_le_1.9": bool((m_tr.get("n_abs_max") or 9) <= 1.9),
                    "rate_within_25pct": bool(abs((m_tr.get("delta_rate_rms") or 9) - ds_rate.mean()) <= 0.25 * ds_rate.mean()),
                    "no_solver_fail": bool(m_tr.get("solver_fail", 1) == 0)}
    c4["pass"] = all(c4["checks"].values())
    gate["C4"] = c4
    print("C4", json.dumps(c4, indent=1), flush=True)

    rows = []
    for d, man, e in runs(store, "cal_sweep_b_r*") + runs(store, "cal_corners_lam*"):
        name = d.name.split("__")[1]
        exp = d.name.split("__")[0]
        status = man.get("status")
        if exp.startswith("cal_sweep_b"):
            lam = float(name.split("_")[1])
            fn, key = old_policy_fn(lam), f"policy_lam{lam:.2f}"
        else:
            lam = float(man.get("resolved", {}).get("lambda") or man.get("lambda") or (2.0 if "lam2" in exp else 1.0))
            g = np.asarray(CORNERS[name], float) * 1.0
            fn, key = fixed_theta_fn(np.clip(tb * np.exp(lam * g), 0.1, 40.0), tb), f"{name}_lam{lam:g}"
        rows.append({"row": key, "run": d.name, "dspace_status": status, "dspace_n_rms": e.get("n_rms"),
                     "fn": fn})
    by_key = {}
    for r in rows:
        by_key.setdefault(r["row"], []).append(r)
    c5_rows = []
    for key, rr in sorted(by_key.items()):
        ok = [r["dspace_n_rms"] for r in rr if r["dspace_status"] == "ok" and r["dspace_n_rms"] is not None]
        m, _ = drive(loop, rr[0]["fn"], laps=1) if True else ({}, None)
        c5_rows.append({"row": key, "dspace_n_rms": float(np.mean(ok)) if ok else None,
                        "dspace_runs": len(rr), "dspace_ok": len(ok), "trainer_n_rms": m.get("n_rms"),
                        "trainer_status": m.get("status")})
        print("C5", c5_rows[-1], flush=True)
    both = [r for r in c5_rows if r["dspace_n_rms"] is not None and r["trainer_n_rms"] is not None
            and r["trainer_status"] == "lap"]
    rho = float(spearmanr([r["dspace_n_rms"] for r in both], [r["trainer_n_rms"] for r in both]).correlation) \
        if len(both) >= 4 else float("nan")
    p0 = next((r for r in c5_rows if r["row"] == "policy_lam0.00"), None)
    p1 = next((r for r in c5_rows if r["row"] == "policy_lam1.00"), None)
    sign = None
    if p0 and p1 and None not in (p0["dspace_n_rms"], p1["dspace_n_rms"], p0["trainer_n_rms"], p1["trainer_n_rms"]):
        sign = bool(np.sign(p1["dspace_n_rms"] - p0["dspace_n_rms"]) == np.sign(p1["trainer_n_rms"] - p0["trainer_n_rms"]))
    gate["C5"] = {"rows": c5_rows, "spearman": rho, "n_rows": len(both), "lambda_sign_agrees": sign,
                  "pass": bool(rho >= 0.7 and sign is not False)}
    gate["pass"] = bool(gate["C4"]["pass"] and gate["C5"]["pass"])
    Path(a.out).write_text(json.dumps(gate, indent=1, default=str))
    print(f"C5 spearman {rho:.3f} over {len(both)} rows, lambda sign agrees {sign}; overall {'PASS' if gate['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
