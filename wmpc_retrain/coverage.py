"""wmpc_retrain/coverage.py -- does training cover what the car and dSPACE feed the policy?

    python3 -m wmpc_retrain.coverage --runs RUN_DIR [...] --out OUT_DIR [--dspace-store STORE]

Collects the six raw policy inputs (speed, curvature at stages 0/11/22/33/44) from the training laps of the given runs,
from field sessions A (2026-05-19 09:02, lambda 0.5) and B (10:59, lambda 0.75) ControlDebug logs, and from the dSPACE
anchor laps of a store. For each input: the training 0.05-99.95 % range (its support, without single outliers) and the
fraction of field / dSPACE samples inside it. Coverage passes when every input covers >= 99 % of the field samples above the MPC switching speed.
Writes OUT_DIR/coverage.json and OUT_DIR/coverage.png (per-input histograms, training vs A vs B vs dSPACE).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = {
    "A": "/media/hjardali/IU12/may19_hassan_csv/csv_data 20260519_090218/system_bag_excluding_vimbax_cameras/"
         "ControlDebug_system_bag_excluding_vimbax_cameras.csv",
    "B": "/media/hjardali/IU12/may19_hassan_csv/csv_data 20260519_105952/system_bag_excluding_vimbax_cameras/"
         "ControlDebug_system_bag_excluding_vimbax_cameras (1).csv",
}
OBS = [f"obs_{i}" for i in range(6)]
LABELS = ["v [m/s]", "kappa st 0 [1/m]", "kappa st 11", "kappa st 22", "kappa st 33", "kappa st 44"]
V_MIN = 11.0   # [m/s] MPC switching speed on the car


def load_training(runs):
    """Returns: (n, 6) raw observations of every training lap of the runs (per-tick logs)."""
    parts = []
    for r in runs:
        for f in sorted(glob.glob(str(Path(r) / "laps" / "lap_*.csv.gz"))):
            parts.append(pd.read_csv(f, usecols=OBS).values)
    return np.vstack(parts) if parts else np.zeros((0, 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dspace-store", default="/media/hjardali/IU12/wmpc_retrain/dspace")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = load_training(a.runs)
    tr = tr[tr[:, 0] >= V_MIN]
    sets = {"training": tr}
    for k, f in FIELD.items():
        d = pd.read_csv(f, usecols=OBS).values
        sets[f"field_{k}"] = d[d[:, 0] >= V_MIN]
    ds = [pd.read_csv(f, usecols=OBS + ["mpc_active"]) for f in glob.glob(str(Path(a.dspace_store) / "health_*" / "control_debug.csv"))]
    if ds:
        d = pd.concat(ds)
        sets["dspace"] = d[d.mpc_active == 1][OBS].values
    lo, hi = np.percentile(tr, 0.05, axis=0), np.percentile(tr, 99.95, axis=0)
    res = {"training_ticks": int(len(tr)), "ranges": {}, "covered": {}}
    for i, lab in enumerate(LABELS):
        res["ranges"][lab] = [float(lo[i]), float(hi[i])]
    for name, x in sets.items():
        if name == "training":
            continue
        inside = (x >= lo) & (x <= hi)
        res["covered"][name] = {lab: float(inside[:, i].mean()) for i, lab in enumerate(LABELS)}
        res["covered"][name]["all_inputs"] = float(inside.all(axis=1).mean())
    res["pass"] = all(res["covered"][k][lab] >= 0.99 for k in res["covered"] if k.startswith("field")
                      for lab in LABELS)
    (out / "coverage.json").write_text(json.dumps(res, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 3, figsize=(12, 6))
        colors = {"training": "#4a4a4a", "field_A": "#1f77b4", "field_B": "#ff7f0e", "dspace": "#2ca02c"}
        for i, ax in enumerate(axs.ravel()):
            allx = np.concatenate([x[:, i] for x in sets.values()])
            bins = np.linspace(np.percentile(allx, 0.1), np.percentile(allx, 99.9), 60)
            for name, x in sets.items():
                ax.hist(x[:, i], bins=bins, density=True, histtype="step", lw=1.4, color=colors.get(name), label=name)
            ax.axvspan(lo[i], hi[i], color="#4a4a4a", alpha=0.08)
            ax.set_title(LABELS[i], fontsize=9)
        axs[0, 0].legend(fontsize=8)
        fig.suptitle("Policy inputs: training (0.05-99.95 % shaded) vs field sessions A, B and dSPACE", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "coverage.png", dpi=130)
    except Exception as e:  # the json is the deliverable; the figure is a convenience
        print("figure skipped:", e)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
