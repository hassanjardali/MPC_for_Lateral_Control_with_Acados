"""wmpc_retrain/report.py -- the night's results: tables, figures and REPORT.md.

    python3 -m wmpc_retrain.report --root /media/hjardali/IU12/wmpc_retrain/<tag> --tag <tag>

Reads ROOT/train/*/ (val_curve.csv, summary.json, manifest.json), ROOT/eval/eval.csv, ROOT/coverage/coverage.json,
the calibration gate (data/gate.json) and the dSPACE rows of the night in /media/hjardali/IU12/wmpc_retrain/dspace
(<tag>_policies / <tag>_anchor). Writes ROOT/report/:
  * table_trainer.csv / .md   n_rms mean +- sd over seeds per arm, profile and sensor chain, overall and per speed bin
  * table_dspace.csv / .md    per policy row: n_rms of its eval laps and the change against the mean of the anchor rows
                              run immediately before and after it (same simulator instance); per arm mean +- sd
  * surrogate_vs_realized.csv Spearman correlation, across each run's checkpoints, of the surrogate loss on the
                              validation lap with the validation n_rms
  * val_curves.png            validation n_rms against training lap, every run, one panel per arm
  * REPORT.md                 all of the above with the gate and coverage verdicts
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STORE = Path("/media/hjardali/IU12/wmpc_retrain/dspace")
ARMS = ["anchor", "static", "speed", "full", "may19_pp"]
BINS = ["n_rms_v0_20", "n_rms_v20_30", "n_rms_v30_40", "n_rms_v40_99"]


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Returns: df as a GitHub markdown table (floats formatted with floatfmt)."""
    def cell(x):
        if isinstance(x, float):
            return "-" if not np.isfinite(x) else format(x, floatfmt)
        return str(x)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def arm_of(subject: str) -> str:
    return subject.split("_s")[0] if subject not in ("anchor", "may19_pp") else subject


def fmt(m, s):
    return "-" if not np.isfinite(m) else (f"{m:.3f}" if not np.isfinite(s) else f"{m:.3f} ± {s:.3f}")


def trainer_table(root: Path):
    e = pd.read_csv(root / "eval/eval.csv")
    e["arm"] = e.subject.map(arm_of)
    rows = []
    for (prof, sens, arm), g in e.groupby(["profile", "sensors", "arm"]):
        ok = g[g.status == "lap"]
        r = {"profile": prof, "sensors": sens, "arm": arm, "n": len(ok), "failed": int((g.status != "lap").sum())}
        for c in ["n_rms"] + BINS + ["delta_rate_rms", "near_edge_frac", "at_edge_frac"]:
            if c in ok:
                r[c + "_mean"] = ok[c].mean()
                r[c + "_sd"] = ok[c].std(ddof=1) if len(ok) > 1 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t["arm"] = pd.Categorical(t.arm, ARMS, ordered=True)
    return t.sort_values(["profile", "sensors", "arm"])


def dspace_table(tag: str):
    rows = []
    for d in sorted(glob.glob(str(STORE / f"{tag}_*__*"))):
        mf, me = Path(d) / "run_manifest.json", Path(d) / "metrics.json"
        if not mf.exists():
            continue
        man = json.loads(mf.read_text())
        met = json.loads(me.read_text()) if me.exists() else {}
        e = met.get("eval") or {}
        rows.append({"run": Path(d).name, "kind": "anchor" if "_anc__" in Path(d).name else "policy",
                     "row": Path(d).name.split("__")[1], "status": man.get("status"), "n_rms": e.get("n_rms"),
                     "delta_rate_rms": e.get("delta_rate_rms"), "v_mean": e.get("v_mean"),
                     "t": Path(d).name.split("__")[-1]})
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    d = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    anc = d[(d.kind == "anchor") & (d.status == "ok")]
    out = []
    for i, r in d[d.kind == "policy"].iterrows():
        before = anc[anc.index < i].tail(1)
        after = anc[anc.index > i].head(1)
        ref = pd.concat([before, after]).n_rms.mean() if len(before) + len(after) else np.nan
        out.append({**r.to_dict(), "anchor_ref": ref,
                    "delta_pct": 100 * (r.n_rms - ref) / ref if r.n_rms is not None and np.isfinite(ref) else np.nan})
    rows = pd.DataFrame(out)
    rows["arm"] = rows.row.map(arm_of)
    agg = rows[rows.status == "ok"].groupby("arm").agg(n=("delta_pct", "size"), n_rms_mean=("n_rms", "mean"),
                                                      n_rms_sd=("n_rms", "std"), delta_pct_mean=("delta_pct", "mean"),
                                                      delta_pct_sd=("delta_pct", "std")).reset_index()
    return rows, agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rep = root / "report"
    rep.mkdir(exist_ok=True)
    md = [f"# wMPC retrain {a.tag}: results\n"]

    gate = json.loads((HERE / "data/gate.json").read_text()) if (HERE / "data/gate.json").exists() else {}
    if gate:
        c4, c5 = gate.get("C4", {}), gate.get("C5", {})
        md += ["## Calibration gate\n",
               f"- C4 closed loop: trainer anchor n_rms {c4.get('trainer_n_rms', float('nan')):.3f} vs dSPACE "
               f"{c4.get('dspace_n_rms_mean', float('nan')):.3f} ± {c4.get('dspace_n_rms_sd', float('nan')):.3f}, "
               f"n(s) correlation {c4.get('n_s_corr', float('nan')):.2f} -> {'PASS' if c4.get('pass') else 'FAIL'}",
               f"- C5 differential: Spearman {c5.get('spearman', float('nan')):.2f} over {c5.get('n_rows')} rows, "
               f"lambda sign agrees {c5.get('lambda_sign_agrees')} -> {'PASS' if c5.get('pass') else 'FAIL'}\n"]

    runs = sorted(glob.glob(str(root / "train/*/val_curve.csv")))
    sur = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arms = ["static", "speed", "full"]
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for f in runs:
            v = pd.read_csv(f)
            name = Path(f).parent.name
            arm = name.split("_s")[0]
            if arm in arms:
                axs[arms.index(arm)].plot(v.lap, v.n_rms, marker="o", ms=3, lw=1.2, label=name)
            if "surrogate_pred_mean" in v and v.surrogate_pred_mean.notna().sum() >= 4:
                rho = spearmanr(v.surrogate_pred_mean, v.n_rms).correlation
                sur.append({"run": name, "checkpoints": int(v.n_rms.notna().sum()), "spearman": rho})
        for ax, arm in zip(axs, arms):
            ax.set_title(arm); ax.set_xlabel("training lap"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        axs[0].set_ylabel("validation n_rms [m]")
        fig.tight_layout(); fig.savefig(rep / "val_curves.png", dpi=130)
    except Exception as e:
        print("figure skipped:", e)
    pd.DataFrame(sur).to_csv(rep / "surrogate_vs_realized.csv", index=False)

    summ = [json.loads(Path(f).read_text()) for f in glob.glob(str(root / "train/*/summary.json"))]
    if summ:
        s = pd.DataFrame(summ).sort_values(["arm", "seed"])
        md += ["## Training runs\n", md_table(s[["arm", "seed", "laps_trained", "best_lap", "lap0_val_n_rms",
                                                  "best_val_n_rms", "wall_min"]], ".3f"), "\n"]
    if sur:
        md += ["## Surrogate loss vs realized validation n_rms (Spearman across checkpoints)\n",
               md_table(pd.DataFrame(sur), ".2f"), "\n"]

    if (root / "eval/eval.csv").exists():
        t = trainer_table(root)
        t.to_csv(rep / "table_trainer.csv", index=False)
        md += ["## Trainer sim (calibrated plant): n_rms [m], mean ± sd over seeds\n"]
        for (prof, sens), g in t.groupby(["profile", "sensors"]):
            tab = pd.DataFrame({"arm": g.arm.astype(str), "n": g.n,
                                "n_rms": [fmt(m, s) for m, s in zip(g.n_rms_mean, g.n_rms_sd)],
                                **{b.replace("n_rms_", ""): [fmt(m, s) for m, s in zip(g[b + "_mean"], g[b + "_sd"])]
                                   for b in BINS if b + "_mean" in g},
                                "near edge": [fmt(m, np.nan) for m in g.get("near_edge_frac_mean", pd.Series([np.nan] * len(g)))]})
            md += [f"### profile {prof}, sensors {sens}\n", md_table(tab), "\n"]

    rows, agg = dspace_table(a.tag)
    if len(rows):
        rows.to_csv(rep / "table_dspace_rows.csv", index=False)
        agg.to_csv(rep / "table_dspace.csv", index=False)
        md += ["## dSPACE (10 ms sensor chain): change of n_rms against the flanking anchor rows\n",
               md_table(agg, ".3f"), "\n", "Rows:\n",
               md_table(rows[["row", "status", "n_rms", "anchor_ref", "delta_pct", "v_mean"]], ".3f"), "\n"]

    cov = root / "coverage/coverage.json"
    if cov.exists():
        c = json.loads(cov.read_text())
        md += ["## Input coverage (training 0.05-99.95 % range)\n", f"- verdict: {'PASS' if c.get('pass') else 'FAIL'}"]
        for k, v in c["covered"].items():
            md.append(f"- {k}: all inputs inside {100 * v['all_inputs']:.1f} %; per input " +
                      ", ".join(f"{100 * x:.1f}" for kk, x in v.items() if kk != "all_inputs"))
        md.append("")
    (rep / "REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
