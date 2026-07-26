"""
Compare two run directories produced by diff_wmpc_simulator.py.

Usage:
    python3 compare_runs.py <run_a_dir> <run_b_dir> [--out <out_dir>]

Default: writes comparison plots into <run_b_dir>/plots/. Prints a stats
table to stdout. Either run can be any mode — the typical research
comparison is run_a=baseline, run_b=deploy.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TUNED_PARAM_LABELS = ("Q_n", "Q_ndot", "Q_psi", "Q_psidot", "Q_delta", "R", "Q_beta")


def _load_run(path: str) -> dict:
    if not os.path.isdir(path):
        sys.exit(f"ERROR: not a directory: {path}")
    out = {"path": path, "name": os.path.basename(os.path.normpath(path))}
    step_p = os.path.join(path, "step_metrics.csv")
    lap_p  = os.path.join(path, "lap_metrics.csv")
    if not os.path.exists(step_p):
        sys.exit(f"ERROR: missing {step_p}")
    out["step"] = pd.read_csv(step_p)
    out["lap"]  = pd.read_csv(lap_p) if os.path.exists(lap_p) else pd.DataFrame()
    return out


def _stats(run: dict) -> dict:
    s = run["step"]; l = run["lap"]
    if "cte_jumped" in s.columns:
        s_clean = s[~s["cte_jumped"].astype(bool)]
    else:
        s_clean = s
    delta = s_clean["delta"].to_numpy()
    t = s_clean["t"].to_numpy()
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    steer_rate = np.diff(delta) / max(dt, 1e-9)
    return {
        "name":           run["name"],
        "steps":          len(s),
        "laps":           len(l),
        "cte_rms":        float(np.sqrt((s_clean["cte"] ** 2).mean())),
        "cte_max":        float(s_clean["cte"].max()),
        "cte_min":        float(s_clean["cte"].min()),
        "psi_rms":        float(np.sqrt((s_clean["psi"] ** 2).mean())),
        "psi_max":        float(s_clean["psi"].max()),
        "psi_min":        float(s_clean["psi"].min()),
        "rms_steer_rate": float(np.sqrt(np.mean(steer_rate ** 2))) if steer_rate.size else float("nan"),
        "mean_v":         float(s_clean["v"].mean()),
        "lap_time_mean":  float(l["lap_time_s"].mean()) if not l.empty else float("nan"),
    }


def _print_table(a: dict, b: dict) -> None:
    keys = ("steps", "laps", "cte_rms", "cte_max", "cte_min",
            "psi_rms", "psi_max", "psi_min",
            "rms_steer_rate", "mean_v", "lap_time_mean")
    name_a = a["name"]; name_b = b["name"]
    head = f"{'metric':<18}{name_a:>22}{name_b:>22}{'Δ %':>10}"
    print("─" * len(head))
    print(head)
    print("─" * len(head))
    for k in keys:
        va, vb = a[k], b[k]
        if isinstance(va, float) and isinstance(vb, float) and va != 0 and not np.isnan(va):
            pct = 100.0 * (vb - va) / abs(va)
            pct_s = f"{pct:+.1f}"
        else:
            pct_s = "—"
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"{k:<18}{fmt(va):>22}{fmt(vb):>22}{pct_s:>10}")
    print("─" * len(head))


def _plot_overlay_cte(a: dict, b: dict, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(a["step"]["t"], a["step"]["cte"], lw=0.9, alpha=0.8,
            label=a["name"], color="tab:gray")
    ax.plot(b["step"]["t"], b["step"]["cte"], lw=0.9, alpha=0.9,
            label=b["name"], color="tab:purple")
    ax.axhline(0, color="black", lw=0.5, alpha=0.4)
    ax.set_xlabel("time [s]"); ax.set_ylabel("CTE [m]")
    ax.set_title("CTE comparison")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    out = os.path.join(out_dir, "comparison_cte.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def _plot_overlay_steering(a: dict, b: dict, out_dir: str) -> str:
    dt_a = float(np.median(np.diff(a["step"]["t"].to_numpy()))) if len(a["step"]) > 1 else 0.01
    dt_b = float(np.median(np.diff(b["step"]["t"].to_numpy()))) if len(b["step"]) > 1 else 0.01
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(a["step"]["t"], a["step"]["delta"], lw=0.7, label=a["name"], color="tab:gray")
    axes[0].plot(b["step"]["t"], b["step"]["delta"], lw=0.7, label=b["name"], color="tab:blue")
    axes[0].set_ylabel("δ [rad]"); axes[0].grid(alpha=0.3); axes[0].legend()
    sr_a = np.diff(a["step"]["delta"].to_numpy()) / max(dt_a, 1e-9)
    sr_b = np.diff(b["step"]["delta"].to_numpy()) / max(dt_b, 1e-9)
    axes[1].plot(a["step"]["t"].to_numpy()[1:], sr_a, lw=0.5, alpha=0.7, label=a["name"], color="tab:gray")
    axes[1].plot(b["step"]["t"].to_numpy()[1:], sr_b, lw=0.5, alpha=0.7, label=b["name"], color="tab:orange")
    axes[1].set_ylabel("δ̇ [rad/s]"); axes[1].set_xlabel("time [s]")
    axes[1].grid(alpha=0.3); axes[1].legend()
    fig.suptitle("Steering comparison")
    fig.tight_layout()
    out = os.path.join(out_dir, "comparison_steering.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def _plot_overlay_theta(a: dict, b: dict, out_dir: str) -> str:
    """Stack the 7 θ components, both runs overlaid."""
    fig, axes = plt.subplots(7, 1, figsize=(11, 12), sharex=True)
    for i in range(7):
        axes[i].plot(a["step"]["t"], a["step"][f"theta_{i}"], lw=0.7,
                     color="tab:gray", label=a["name"])
        axes[i].plot(b["step"]["t"], b["step"][f"theta_{i}"], lw=0.7,
                     color="tab:blue", label=b["name"])
        axes[i].set_ylabel(TUNED_PARAM_LABELS[i])
        axes[i].grid(alpha=0.3)
        if i == 0:
            axes[i].legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("θ(t) comparison")
    fig.tight_layout()
    out = os.path.join(out_dir, "comparison_theta.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--out", default=None,
                    help="Output dir for comparison plots (default: <run_b>/plots/)")
    args = ap.parse_args()

    a = _load_run(args.run_a)
    b = _load_run(args.run_b)
    out_dir = args.out or os.path.join(args.run_b, "plots")
    os.makedirs(out_dir, exist_ok=True)

    stats_a = _stats(a); stats_b = _stats(b)
    _print_table(stats_a, stats_b)

    p1 = _plot_overlay_cte(a, b, out_dir)
    p2 = _plot_overlay_steering(a, b, out_dir)
    p3 = _plot_overlay_theta(a, b, out_dir)
    print(f"\nwrote:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
