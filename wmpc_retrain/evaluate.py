"""wmpc_retrain/evaluate.py -- trainer-sim test of trained policies, the anchor and the May-19 policy.

    python3 -m wmpc_retrain.evaluate --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR [--profiles P.csv ...]
                                     [--sensors dspace10 car] [--laps 2]

For every policy (each run's best.pt), the anchor (lambda 0) and, for the weighted MPC, the May-19 PP bin at lambda 1,
on every speed profile and sensor chain (`--controller stable`: the stable lateral MPC around its YAML weights; the
runs must have been trained on it): `--laps` measured laps under the validation protocol (fixed start, no updates, no jitter). Writes
OUT_DIR/eval.csv (one row per policy x profile x sensors, with n_rms per speed bin, steering-rate RMS, clip fraction,
and the time spent near (|g| >= 0.95 c) and at (|g| >= 0.999 c) the box edge) and OUT_DIR/eval_ticks/ (per-tick logs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .plant import PlantParams
from .policy import PolicyNet
from .sim import Loop, lap_metrics, anchor_theta_fn
from .track import Track, Profile
from .train import RACELINE, VAL_START_S_BACK, sensor_preset, controller_context
from .tuner import Tuner, TrainCfg, LossCfg
from .calibrate.gates import old_policy_fn

HERE = Path(__file__).resolve().parent


def policy_fn(ckpt_path: str, lam: float = None):
    """theta_fn of a trained checkpoint (the training forward pass); lam None = its training lambda."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = PolicyNet(np.asarray(ck["mask"], float))
    pol.load_state_dict(ck["state_dict"])
    t = Tuner(pol, np.asarray(ck["theta_base"]), np.asarray(ck["obs_norm"]["mean"]), np.asarray(ck["obs_norm"]["std"]),
              TrainCfg(**ck["train_cfg"]), LossCfg())
    return (lambda obs: t.theta(obs, lam)[:3]), ck


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--profiles", nargs="+", default=[str(HERE / "data/profiles/knob8_dspace10.csv")])
    ap.add_argument("--sensors", nargs="+", default=["dspace10", "car"])
    ap.add_argument("--plant", default=str(HERE / "data/plant_params.json"))
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--no-runs", action="store_true", help="evaluate only the anchor and the May-19 policy")
    ap.add_argument("--controller", default="wmpc", choices=["wmpc", "stable"])
    a = ap.parse_args()
    out = Path(a.out)
    (out / "eval_ticks").mkdir(parents=True, exist_ok=True)
    cc = controller_context(a.controller, 1.0)
    nom, pre, cprm, ctrl = cc["nom"], cc["pre"], cc["cprm"], cc["ctrl"]
    track = Track(str(cc["stack_dir"] / RACELINE))
    plant = PlantParams.from_json(a.plant)
    tb = np.asarray(cc["theta_base"])

    subjects = []
    if not a.no_baselines:
        subjects.append(("anchor", "lam0", anchor_theta_fn(tb, cc["lo"], cc["hi"]), {"c": 1.0}))
        if a.controller == "wmpc":
            subjects.append(("may19_pp", "lam1", old_policy_fn(1.0), {"c": 1.0}))
    for r in a.runs:
        ckp = Path(r) / "best.pt"
        if not ckp.exists():
            continue
        fn, ck = policy_fn(str(ckp))
        man = json.loads((Path(r) / "manifest.json").read_text())
        subjects.append((f"{man['arm']}_s{man['args']['seed']}", f"lap{ck['lap']}", fn, ck["train_cfg"]))

    rows = []
    path_csv = out / "eval.csv"
    for prof_path in a.profiles:
        prof = Profile.from_csv(prof_path)
        for sname in a.sensors:
            loop = Loop(track, plant, nom, pre, cprm, tb, sensors=sensor_preset(sname), ctrl=ctrl)
            loop.set_profile(prof)
            for name, tag, fn, tc in subjects:
                loop.place(track.length - VAL_START_S_BACK)
                st, _ = loop.run_lap(fn, -1, record=False)
                ds = []
                for k in range(a.laps if st == "lap" else 0):
                    st, d = loop.run_lap(fn, k)
                    if d is not None:
                        ds.append(d)
                    if st != "lap":
                        break
                d = pd.concat(ds) if ds else pd.DataFrame()
                m = lap_metrics(d) if len(d) else {}
                c = float(tc.get("c", 1.0))
                if len(d):
                    G = d[[f"g_{i}" for i in range(7)]].abs().values
                    m["near_edge_frac"] = float((G >= 0.95 * c).any(axis=1).mean())
                    m["at_edge_frac"] = float((G >= 0.999 * c).any(axis=1).mean())
                    m["near_edge_frac_per_weight"] = (G >= 0.95 * c).mean(axis=0).round(4).tolist()
                    d.to_csv(out / "eval_ticks" / f"{name}__{Path(prof_path).stem}__{sname}.csv.gz", index=False)
                m.update({"subject": name, "tag": tag, "profile": Path(prof_path).stem, "sensors": sname,
                          "status": st})
                rows.append(m)
                pd.DataFrame(rows).to_csv(path_csv, index=False)
                print(f"{name:14s} {Path(prof_path).stem:22s} {sname:9s} {st:6s} n_rms {m.get('n_rms', float('nan')):.4f}",
                      flush=True)


if __name__ == "__main__":
    main()
