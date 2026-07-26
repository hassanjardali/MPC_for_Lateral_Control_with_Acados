"""
Mode 1 (pretrain) and Mode 4-style (deploy) simulator for the differentiable
MPC tuner. See README.md for the four-mode roadmap and workflow.

Edit the constants in the CONFIG block below, then:

    python3 diff_wmpc_simulator.py

Outputs land in runs/<MODE>_<YYYYMMDD-HHMMSS>[_<RUN_TAG>]/.
"""
import json
import os
import random
import subprocess
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
import torch

# Use a GUI backend for LIVE=True; the same backend works for headless via
# Agg fallback below if no display is available.
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

from car_models import CarKinematicModel
from controllers import PIDController
from differentiable_mpc import diff_wmpc as diff_mpc_mod
from differentiable_mpc.diff_wmpc import DifferentiableMPCTuner
from differentiable_mpc.diff_wmpc_controller import MPCController


# ─────────────────────────────────────────────
# CONFIG — edit these constants per run
# ─────────────────────────────────────────────
MODE      = "pretrain"          # "pretrain" | "adapt_lambda" | "adapt_ba" | "deploy" | "baseline"
LIVE      = False                # True: animated; False: headless one-or-N-lap run
MAX_LAPS  = 10                 # honored only when LIVE=False
LOAD_FROM = None              # required for deploy/adapt_lambda
RUN_TAG   = "LS_b6_3p5"         # optional suffix on run dir name

# Pretrain hyperparameters (g_φ trains; λ pinned at 1.0 internally).
LR_POLICY      = 2e-4
EPISODE_LENGTH = 15
# Anti-runaway: L2 penalty on policy log-offset added to surrogate loss; 0 disables.
LOG_OFFSET_REG = 1e-5
# Anti-runaway: tanh clamp on policy output. log_offset ∈ (-X, +X) ⇒ θ ∈ θ_base · [exp(-X), exp(+X)].
# 1.5 → θ ∈ [0.22 × θ_base, 4.5 × θ_base]. Set very high (1e3) to effectively disable.
# Must satisfy θ_base·exp(X) ≤ hard bounds (40): X ≤ ln(40/20.5) ≈ 0.668 for R.
LOG_OFFSET_MAX = 0.5

# Deploy blending — operator picks the value of λ for this run.
# 0 = baseline behavior, 1 = full source policy. Operator sweeps 0.0, 0.2,
# 0.4, … across runs to ramp policy influence safely.
DEPLOY_LAMBDA  = 1.0

# adapt_lambda hyperparameters (g_φ frozen; only λ trains).
LAMBDA_INITIAL = 0.2     # starting λ for the adapt_lambda Adam loop
LR_LAMBDA      = 8e-3     # Adam LR for the scalar λ (can be larger than LR_POLICY)
LAMBDA_MIN     = 0.0      # safe-set lower bound. 0 forbids anti-source behavior
LAMBDA_MAX     = 1.3      # safe-set upper bound (allows up to 50% over source)

# adapt_ba hyperparameters (g_φ frozen; only the n_a-vector a trains).
# Formula: θ = θ_base ⊙ exp(g_φ(o_k) + B·a). At a=0 the controller reproduces
# the source-trained policy (NOT θ_base). With B = I_7 each θ component has
# its own independent scalar — the directional restriction of §12 is removed
# and the reachable θ family is the full 7-D log-weight box.
N_A         = 7
A_INITIAL   = 0.0       # scalar broadcast to all n_a components
LR_A        = 8e-3      # Adam LR for a
A_MIN       = -1.0      # per-component safe-set lower bound
A_MAX       = +1.0      # per-component safe-set upper bound
B_INIT      = np.eye(7, dtype=np.float32)   # identity → axis i moves θ_i alone

# Runtime safety watchdog (active only in deploy and adapt_lambda).
# On any trigger, λ is snapped to 0; in adapt_lambda the run is also ended.
WATCHDOG_ENABLED     = True
WATCHDOG_CTE_MAX     = 0.75     # m, |CTE| beyond this counts as a "bad" step.
                                # NOTE: baseline itself peaks at 0.64 m in T1 at raceline
                                # speed, so 0.5 tripped on every full-speed run — set above
                                # the known-good excursion so the watchdog only catches
                                # genuinely divergent behavior.
WATCHDOG_CTE_HOLD_K  = 20       # consecutive bad CTE steps before trigger
WATCHDOG_DDOT_MAX    = 0.85     # rad/s, instantaneous |δ̇| trigger
WATCHDOG_OSC_WIN     = 50       # window (steps) for δ̇ std oscillation indicator
WATCHDOG_OSC_MAX     = 0.30     # rad/s, std of δ̇ over window beyond which we trigger

# Simulator
SIM_DT        = 0.01
SIM_MAX_TIME  = 200.0           # s; ignored when LIVE=False (uses MAX_LAPS)
SEARCH_WINDOW = 10
NUM_POINTS    = 100
RENDER_STEPS  = 5
TRACK_FILE    = "./racelines/LS/LS_b6_3p5.csv"
BOUNDS_FILE   = "./boundaries/LS/ls_boundaries_1.csv"  # x_l,y_l,x_r,y_r; None to skip
RUN_ROOT      = "runs/LS"         # "runs/PP" | "runs/LS" | "runs/KS"

# Verbosity
TUNER_VERBOSE_STEP   = False    # True = per-step diag print firehose (pretrain/adapt_lambda only)
LIVE_PRINT_EVERY_S   = 1.0      # sim seconds between live "[θ]" prints; 0 disables

# CTE jump filter (m). At lap-wrap the per-segment projection can spike
# spuriously; any step with |Δcte| > this is excluded from the training
# buffer and from lap accumulation, but is still recorded in
# step_metrics.csv with cte_jumped=True so the spike stays visible.
CTE_JUMP_THRESH = 0.5

# Per-episode randomization (active in pretrain AND adapt_lambda — both are
# training modes that benefit from varied inputs).
# At every end_episode boundary, sample a new lateral offset (instantaneous
# perpendicular teleport of the car) and a new velocity scale (multiplier on
# the raceline target speed). The teleport step triggers the CTE jump filter
# and is auto-excluded from the next training buffer.
RANDOMIZE_PER_EPISODE  = False
RANDOM_OFFSET_RANGE    = 0.3        # m, uniform in [-X, +X], lateral teleport
RANDOM_VEL_SCALE_RANGE = (0.5, 1.0) # multiplier on raceline target velocity
RANDOM_SEED            = 42         # reproducibility

# Per-lap velocity-cap curriculum (pretrain only). The PID throttle target is
# clamped at v_cap; v_cap advances one step in PRETRAIN_VEL_CAP_MPH at every
# lap-wrap and stays at the top value once the list is exhausted. This forces
# the policy to see the full deployment v-range (we typically deploy with
# v_max < raceline target) instead of only the near-raceline regime.
PRETRAIN_VEL_CAP_MPH   = [55, 70, 85]   # 3-lap fast curriculum, all at deploy-relevant speeds
# PRETRAIN_VEL_CAP_MPH   = [40, 45, 50, 55, 60, 65, 70, 75, 85]
# PRETRAIN_VEL_CAP_MPH   = [45, 55, 65, 75]
MPH_TO_MPS             = 0.44704


# ─────────────────────────────────────────────
TUNED_PARAM_LABELS = ("Q_n", "Q_ndot", "Q_psi", "Q_psidot", "Q_delta", "R", "Q_beta")
ACTIVE_THETA_IDX   = (0, 2, 5, 6)   # indices to surface in theta_active.png

last_closest_idx = 0


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception:
        return "unknown"


def _make_run_dir(mode: str, tag: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{mode}_{ts}" + (f"_{tag}" if tag else "")
    path = os.path.join(RUN_ROOT, name)
    os.makedirs(os.path.join(path, "plots"), exist_ok=True)
    return path


def _write_meta(run_dir: str, extra: dict) -> None:
    meta = {
        "mode":                   MODE,
        "timestamp_start":        datetime.now().isoformat(timespec="seconds"),
        "git_sha":                _git_sha(),
        "lr_policy":              LR_POLICY,
        "episode_length":         EPISODE_LENGTH,
        "log_offset_reg":         LOG_OFFSET_REG,
        "log_offset_max":         LOG_OFFSET_MAX,
        "deploy_lambda":          DEPLOY_LAMBDA,
        "lambda_initial":         LAMBDA_INITIAL,
        "lr_lambda":              LR_LAMBDA,
        "lambda_min":             LAMBDA_MIN,
        "lambda_max":             LAMBDA_MAX,
        "n_a":                    N_A,
        "a_initial":              A_INITIAL,
        "lr_a":                   LR_A,
        "a_min":                  A_MIN,
        "a_max":                  A_MAX,
        "B_matrix":               (diff_mpc_mod.tuner.B.detach().cpu().numpy().tolist()
                                   if diff_mpc_mod.tuner is not None else None),
        "watchdog_enabled":       WATCHDOG_ENABLED,
        "watchdog_cte_max":       WATCHDOG_CTE_MAX,
        "watchdog_cte_hold_k":    WATCHDOG_CTE_HOLD_K,
        "watchdog_ddot_max":      WATCHDOG_DDOT_MAX,
        "watchdog_osc_win":       WATCHDOG_OSC_WIN,
        "watchdog_osc_max":       WATCHDOG_OSC_MAX,
        "load_from":              LOAD_FROM,
        "live":                   LIVE,
        "max_laps":               MAX_LAPS,
        "sim_dt":                 SIM_DT,
        "track_file":             TRACK_FILE,
        "bounds_file":            BOUNDS_FILE,
        "theta_base":             diff_mpc_mod.tuner.theta_base.tolist(),
        "lambda_t_initial":       float(diff_mpc_mod.tuner.lambda_t.item()),
        "randomize_per_episode":  RANDOMIZE_PER_EPISODE,
        "random_offset_range":    RANDOM_OFFSET_RANGE,
        "random_vel_scale_range": list(RANDOM_VEL_SCALE_RANGE),
        "random_seed":            RANDOM_SEED,
        "pretrain_vel_cap_mph":   list(PRETRAIN_VEL_CAP_MPH),
    }
    meta.update(extra)
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def load_raceline(file_path):
    return pd.read_csv(file_path, header=None)


def load_bounds(file_path):
    """Return (left_xy, right_xy) Nx2 arrays, or (None, None) if unused."""
    if not file_path:
        return None, None
    data = pd.read_csv(file_path, header=None).to_numpy(dtype=float)
    return data[:, 0:2], data[:, 2:4]


# ─────────────────────────────────────────────
# Metrics recorder
# ─────────────────────────────────────────────
class MetricsRecorder:
    """
    Three buffers (step, episode, lap) that get flushed to CSV at end of run.
    Lap detection: a lap is closed when closest_idx wraps from the last 10%
    of the path back into the first 10%. Lap timing uses the simulator clock.
    """
    STEP_COLS = (
        "t", "frame", "s", "n", "psi", "ndot", "psidot", "delta",
        "delta_dot_cmd", "v", "kappa_now", "cte", "cte_jumped",
        "grad_theta_norm", "lambda_t", "lambda_grad",
        "a_norm", "a_grad_norm",
        "t_policy_ms", "t_get_lat_ms", "t_sens_ms", "t_step_ms",
        *(f"theta_{i}" for i in range(7)),
    )
    EPISODE_COLS = (
        "episode", "steps_valid", "steps_total",
        "surrogate_loss", "data_loss", "reg_loss",
        "mean_grad_norm", "lambda_value", "lambda_grad", "lambda_clamped",
        "a_value", "a_grad", "a_norm", "a_grad_norm", "a_clamped",
        *(f"theta_mean_{i}" for i in range(7)),
        *(f"theta_ptp_{i}"  for i in range(7)),
    )
    WATCHDOG_COLS = (
        "t", "frame", "reason", "cte", "delta_dot_cmd", "osc_metric", "lambda_before",
    )
    LAP_COLS = (
        "lap", "t_start", "t_end", "lap_time_s",
        "cte_rms", "cte_max", "cte_min",
        "psi_rms", "psi_max", "psi_min",
        "rms_steer_rate", "mean_v",
    )

    def __init__(self, run_dir: str, total_path_len: int):
        self.run_dir = run_dir
        self.total_path_len = total_path_len
        self._step_rows     = []
        self._episode_rows  = []
        self._lap_rows      = []
        self._watchdog_rows = []

        # Lap detector state
        self._lap_idx       = 0
        self._lap_t_start   = 0.0
        self._lap_step_buf  = []   # CTE & steering & v of current lap
        self._prev_idx      = None

    # ── Recording API ────────────────────────────────────────────────────────
    def record_step(self, *, t, frame, s, x0, delta_dot_cmd, v, kappa_now, cte,
                    cte_jumped, theta, grad_theta, closest_idx, prev_steering, dt,
                    t_policy_ms, t_get_lat_ms, t_sens_ms, t_step_ms,
                    lambda_t, lambda_grad,
                    a_norm=float("nan"), a_grad_norm=float("nan")):
        """
        x0 is the (n, ndot, psi, psidot, delta) state at this step.
        cte is signed (controller's n convention).
        cte_jumped is True iff the simulator's jump filter fired this step;
        such steps are recorded but excluded from lap accumulation.
        grad_theta is None if this step had no sensitivity solve.
        Timings are wall-clock milliseconds; NaN where not applicable.
        """
        n_, ndot_, psi_, psidot_, delta_ = (float(x0[i]) for i in range(5))
        gnorm = float(np.linalg.norm(grad_theta)) if grad_theta is not None else float("nan")
        row = {
            "t":               float(t),
            "frame":           int(frame),
            "s":               float(s),
            "n":               n_,
            "psi":             psi_,
            "ndot":            ndot_,
            "psidot":          psidot_,
            "delta":           delta_,
            "delta_dot_cmd":   float(delta_dot_cmd),
            "v":               float(v),
            "kappa_now":       float(kappa_now),
            "cte":             float(cte),
            "cte_jumped":      bool(cte_jumped),
            "grad_theta_norm": gnorm,
            "lambda_t":        float(lambda_t),
            "lambda_grad":     float(lambda_grad),
            "a_norm":          float(a_norm),
            "a_grad_norm":     float(a_grad_norm),
            "t_policy_ms":     float(t_policy_ms),
            "t_get_lat_ms":    float(t_get_lat_ms),
            "t_sens_ms":       float(t_sens_ms),
            "t_step_ms":       float(t_step_ms),
        }
        for i in range(7):
            row[f"theta_{i}"] = float(theta[i])
        self._step_rows.append(row)

        # Lap close check first (so a wrap-step doesn't get attributed to the
        # new lap), then accumulate this step into the (possibly fresh) buffer.
        self._maybe_close_lap(closest_idx, t, dt)
        if not cte_jumped:
            self._lap_step_buf.append({
                "t": float(t), "cte": float(cte), "psi": psi_,
                "delta": delta_, "v": float(v),
            })

    def _maybe_close_lap(self, closest_idx: int, t: float, dt: float) -> None:
        N = self.total_path_len
        prev = self._prev_idx
        self._prev_idx = closest_idx
        if prev is None:
            return
        # Wrap from last decile → first decile = a completed lap
        wrapped = (prev > 0.9 * N) and (closest_idx < 0.1 * N)
        if not wrapped:
            return

        buf = self._lap_step_buf
        if len(buf) < 5:
            self._lap_step_buf = []
            self._lap_t_start  = t
            return
        cte_arr     = np.asarray([b["cte"] for b in buf])
        psi_arr     = np.asarray([b["psi"] for b in buf])
        delta_arr   = np.asarray([b["delta"] for b in buf])
        v_arr       = np.asarray([b["v"] for b in buf])
        steer_rate  = np.diff(delta_arr) / max(dt, 1e-9)

        self._lap_idx += 1
        self._lap_rows.append({
            "lap":            int(self._lap_idx),
            "t_start":        float(self._lap_t_start),
            "t_end":          float(t),
            "lap_time_s":     float(t - self._lap_t_start),
            "cte_rms":        float(np.sqrt(np.mean(cte_arr ** 2))),
            "cte_max":        float(np.max(cte_arr)),
            "cte_min":        float(np.min(cte_arr)),
            "psi_rms":        float(np.sqrt(np.mean(psi_arr ** 2))),
            "psi_max":        float(np.max(psi_arr)),
            "psi_min":        float(np.min(psi_arr)),
            "rms_steer_rate": float(np.sqrt(np.mean(steer_rate ** 2))) if steer_rate.size else 0.0,
            "mean_v":         float(np.mean(v_arr)),
        })
        self._lap_step_buf = []
        self._lap_t_start  = t

    def record_episode(self, diag: dict) -> None:
        if diag is None:
            return
        row = {
            "episode":        int(diag["episode"]),
            "steps_valid":    int(diag["steps_valid"]),
            "steps_total":    int(diag["steps_total"]),
            "surrogate_loss": float(diag["surrogate_loss"]),
            "data_loss":      float(diag.get("data_loss", float("nan"))),
            "reg_loss":       float(diag.get("reg_loss",  float("nan"))),
            "mean_grad_norm": float(diag["mean_grad_norm"]),
            "lambda_value":   float(diag.get("lambda_value",   float("nan"))),
            "lambda_grad":    float(diag.get("lambda_grad",    float("nan"))),
            "lambda_clamped": bool(diag.get("lambda_clamped",  False)),
            # a_value / a_grad are lists; serialize as JSON strings so the CSV
            # row stays one column wide regardless of n_a, and classify_kkt_a
            # can ast.literal_eval them back.
            "a_value":        json.dumps(list(diag.get("a_value", []))),
            "a_grad":         json.dumps(list(diag.get("a_grad",  []))),
            "a_norm":         float(diag.get("a_norm",      float("nan"))),
            "a_grad_norm":    float(diag.get("a_grad_norm", float("nan"))),
            "a_clamped":      bool(diag.get("a_clamped",    False)),
        }
        for i in range(7):
            row[f"theta_mean_{i}"] = float(diag["theta_mean"][i])
            row[f"theta_ptp_{i}"]  = float(diag["theta_ptp"][i])
        self._episode_rows.append(row)

    def record_watchdog(self, *, t, frame, reason, cte, delta_dot_cmd,
                        osc_metric, lambda_before) -> None:
        self._watchdog_rows.append({
            "t":             float(t),
            "frame":         int(frame),
            "reason":        str(reason),
            "cte":           float(cte),
            "delta_dot_cmd": float(delta_dot_cmd),
            "osc_metric":    float(osc_metric) if osc_metric is not None else float("nan"),
            "lambda_before": float(lambda_before),
        })

    @property
    def laps_done(self) -> int:
        return self._lap_idx

    # ── Flush ────────────────────────────────────────────────────────────────
    def flush(self) -> None:
        pd.DataFrame(self._step_rows, columns=list(self.STEP_COLS)).to_csv(
            os.path.join(self.run_dir, "step_metrics.csv"), index=False)
        if self._episode_rows:
            pd.DataFrame(self._episode_rows, columns=list(self.EPISODE_COLS)).to_csv(
                os.path.join(self.run_dir, "episode_metrics.csv"), index=False)
        pd.DataFrame(self._lap_rows, columns=list(self.LAP_COLS)).to_csv(
            os.path.join(self.run_dir, "lap_metrics.csv"), index=False)
        # Always write watchdog_events.csv (header-only if no events) for
        # tooling consistency.
        pd.DataFrame(self._watchdog_rows, columns=list(self.WATCHDOG_COLS)).to_csv(
            os.path.join(self.run_dir, "watchdog_events.csv"), index=False)


# ─────────────────────────────────────────────
# Plot generation
# ─────────────────────────────────────────────
def _plot_cte(step_df: pd.DataFrame, run_dir: str,
              watchdog_trigger_t: float = None) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(step_df["t"], step_df["cte"], color="tab:purple", lw=0.9)
    ax.axhline(0, color="black", lw=0.5, alpha=0.4)
    if watchdog_trigger_t is not None:
        ax.axvline(watchdog_trigger_t, color="red", lw=1.0, ls="--", alpha=0.7,
                   label=f"watchdog @ {watchdog_trigger_t:.2f}s")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("CTE [m]")
    ax.set_title(f"Cross-Track Error — mode={MODE}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "cte_timeseries.png"), dpi=120)
    plt.close(fig)


def _plot_steering(step_df: pd.DataFrame, run_dir: str,
                   watchdog_trigger_t: float = None) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(step_df["t"], step_df["delta"], color="tab:blue", lw=0.8)
    axes[0].set_ylabel("δ [rad]")
    axes[0].grid(alpha=0.3)
    axes[1].plot(step_df["t"], step_df["delta_dot_cmd"], color="tab:orange", lw=0.6)
    axes[1].set_ylabel("δ̇ command [rad/s]")
    axes[1].set_xlabel("time [s]")
    axes[1].grid(alpha=0.3)
    if watchdog_trigger_t is not None:
        for ax in axes:
            ax.axvline(watchdog_trigger_t, color="red", lw=1.0, ls="--", alpha=0.7)
        axes[0].legend([f"watchdog @ {watchdog_trigger_t:.2f}s"],
                       fontsize=8, loc="upper right")
    fig.suptitle(f"Steering — mode={MODE}")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "steering_timeseries.png"), dpi=120)
    plt.close(fig)


def _plot_theta_vs_kappa(step_df: pd.DataFrame, run_dir: str, theta_base: np.ndarray) -> None:
    """Two figures: theta_active (paper-ready subset) and theta_all (full 7-row)."""

    def _one_figure(idxs, fname, title):
        n = len(idxs)
        fig, axes = plt.subplots(n, 1, figsize=(11, 1.6 * n + 1.5), sharex=True)
        if n == 1:
            axes = [axes]
        for ax, i in zip(axes, idxs):
            ax.plot(step_df["t"], step_df[f"theta_{i}"], color="tab:blue", lw=0.9,
                    label=f"θ[{i}] = {TUNED_PARAM_LABELS[i]}")
            ax.axhline(theta_base[i], color="tab:blue", lw=0.6, ls="--", alpha=0.5,
                       label=f"θ_base[{i}] = {theta_base[i]:.4g}")
            ax.set_ylabel(TUNED_PARAM_LABELS[i])
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper left")

            ax2 = ax.twinx()
            ax2.plot(step_df["t"], step_df["kappa_now"], color="tab:red", lw=0.5, alpha=0.4)
            ax2.set_ylabel("κ", color="tab:red", fontsize=8)
            ax2.tick_params(axis="y", labelcolor="tab:red", labelsize=7)

        axes[-1].set_xlabel("time [s]")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "plots", fname), dpi=120)
        plt.close(fig)

    _one_figure(ACTIVE_THETA_IDX, "theta_active.png",
                f"θ(t) responding to κ(t) — active subset — mode={MODE}")
    _one_figure(tuple(range(7)), "theta_all.png",
                f"θ(t) responding to κ(t) — all components — mode={MODE}")


def _plot_training_curves(episode_df: pd.DataFrame, run_dir: str) -> None:
    if episode_df.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(episode_df["episode"], episode_df["surrogate_loss"],
                 marker="o", ms=3, color="tab:purple")
    axes[0].set_ylabel("surrogate L̂")
    axes[0].grid(alpha=0.3)

    axes[1].plot(episode_df["episode"], episode_df["mean_grad_norm"],
                 marker="o", ms=3, color="tab:red")
    axes[1].set_ylabel("mean |∇θ|")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3, which="both")

    for i in range(7):
        axes[2].plot(episode_df["episode"], episode_df[f"theta_mean_{i}"],
                     label=TUNED_PARAM_LABELS[i], lw=1.0)
    axes[2].set_ylabel("mean θ per episode")
    axes[2].set_xlabel("episode")
    axes[2].grid(alpha=0.3)
    axes[2].legend(ncol=4, fontsize=7)

    fig.suptitle(f"Training curves — mode={MODE}")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "training_curves.png"), dpi=120)
    plt.close(fig)


def _write_summary(run_dir: str, recorder: MetricsRecorder, t_wall: float,
                   watchdog_triggered: bool = False, watchdog_reason: str = None,
                   watchdog_trigger_t: float = None) -> None:
    step_df    = pd.read_csv(os.path.join(run_dir, "step_metrics.csv"))
    lap_df     = pd.read_csv(os.path.join(run_dir, "lap_metrics.csv"))
    ep_path    = os.path.join(run_dir, "episode_metrics.csv")
    episode_df = pd.read_csv(ep_path) if os.path.exists(ep_path) else pd.DataFrame()

    lines = [
        f"mode:           {MODE}",
        f"run_dir:        {run_dir}",
        f"wall_time_s:    {t_wall:.2f}",
        f"sim_steps:      {len(step_df)}",
        f"laps_completed: {recorder.laps_done}",
    ]
    if not lap_df.empty:
        lines += [
            f"lap_time_s:     mean={lap_df['lap_time_s'].mean():.3f}  "
            f"min={lap_df['lap_time_s'].min():.3f}  "
            f"max={lap_df['lap_time_s'].max():.3f}",
            f"CTE:            rms={lap_df['cte_rms'].mean():.4f}  "
            f"max={lap_df['cte_max'].max():.4f}  "
            f"min={lap_df['cte_min'].min():.4f}",
            f"yaw err ψ:      rms={lap_df['psi_rms'].mean():.4f}  "
            f"max={lap_df['psi_max'].max():.4f}  "
            f"min={lap_df['psi_min'].min():.4f}",
            f"rms steer rate: {lap_df['rms_steer_rate'].mean():.4f}",
            f"mean v:         {lap_df['mean_v'].mean():.3f}",
        ]
    if not step_df.empty:
        clean = step_df[~step_df["cte_jumped"].astype(bool)] if "cte_jumped" in step_df.columns else step_df
        n_jumps = int(step_df["cte_jumped"].sum()) if "cte_jumped" in step_df.columns else 0
        lines += [
            f"overall RMS CTE: {np.sqrt((clean['cte'] ** 2).mean()):.4f} "
            f"(over {len(clean)} non-jump steps; {n_jumps} jumps filtered)",
            f"overall max |CTE|: {clean['cte'].abs().max():.4f}",
        ]
        # Timing rollup (means and 95th percentile, ms).
        def _stat(col):
            if col not in step_df.columns:
                return None
            s = step_df[col].dropna()
            if s.empty:
                return None
            return f"mean={s.mean():.3f} p95={np.percentile(s, 95):.3f} max={s.max():.3f}"
        lines += ["── timings (ms) ──"]
        for col, label in (
            ("t_policy_ms",  "policy fwd  "),
            ("t_get_lat_ms", "get_lat_ctrl"),
            ("t_sens_ms",    "sensitivity "),
            ("t_step_ms",    "full step   "),
        ):
            stat = _stat(col)
            if stat:
                lines.append(f"  {label}: {stat}")

    # ── λ summary (mode-aware role) ─────────────────────────────────────────
    final_lambda = float(diff_mpc_mod.tuner.lambda_t.item()) if diff_mpc_mod.tuner is not None else float("nan")
    if MODE == "pretrain":
        lines.append(f"λ:              1.0 (fixed during pretrain — no λ training)")
    elif MODE == "adapt_lambda":
        if not episode_df.empty:
            last = episode_df.iloc[-1]
            n_clamped = int(episode_df["lambda_clamped"].sum()) if "lambda_clamped" in episode_df.columns else 0
            lines.append(
                f"λ:              initial={LAMBDA_INITIAL:+.4f}  "
                f"final={final_lambda:+.4f}  "
                f"clamped_episodes={n_clamped}  "
                f"bounds=[{LAMBDA_MIN}, {LAMBDA_MAX}]"
            )
            lines.append(f"final ∇λ:        {float(last['lambda_grad']):+.4e}")
        else:
            lines.append(f"λ:              initial={LAMBDA_INITIAL:+.4f}  final={final_lambda:+.4f}  (no episodes)")
    elif MODE == "adapt_ba":
        a_final = diff_mpc_mod.tuner.a_t.detach().cpu().numpy().tolist()
        if not episode_df.empty and "a_clamped" in episode_df.columns:
            n_clamped = int(episode_df["a_clamped"].sum())
        else:
            n_clamped = 0
        lines.append(
            f"a:              n_a={N_A}  initial={A_INITIAL:+.4f}  "
            f"final={np.round(a_final, 4).tolist()}  "
            f"clamped_episodes={n_clamped}  "
            f"bounds=[{A_MIN}, {A_MAX}]"
        )
        if not episode_df.empty and "a_grad_norm" in episode_df.columns:
            last_grad_norm = float(episode_df.iloc[-1]["a_grad_norm"])
            lines.append(f"final ||∇a||:    {last_grad_norm:+.4e}")
    elif MODE == "deploy":
        if watchdog_triggered:
            lines.append(
                f"λ:              configured={DEPLOY_LAMBDA:+.4f} (DEPLOY_LAMBDA), "
                f"final={final_lambda:+.4f} (watchdog snapped at t={watchdog_trigger_t:.2f}s)"
            )
        else:
            lines.append(f"λ:              configured={DEPLOY_LAMBDA:+.4f} (DEPLOY_LAMBDA), "
                         f"final={final_lambda:+.4f}")
    elif MODE == "baseline":
        lines.append(f"λ:              0.0 (fixed, baseline ignores policy)")

    if watchdog_triggered:
        lines.append(
            f"watchdog:       TRIGGERED at t={watchdog_trigger_t:.2f}s, "
            f"reason={watchdog_reason}"
        )
    else:
        lines.append("watchdog:       not triggered")

    if MODE in ("pretrain", "adapt_lambda", "adapt_ba") and not episode_df.empty:
        last = episode_df.iloc[-1]
        lines += [
            f"episodes:        {len(episode_df)}",
            f"final L̂:         {last['surrogate_loss']:+.4e}",
            f"final mean|∇θ|:  {last['mean_grad_norm']:.4e}",
            f"final θ̄:         {[round(last[f'theta_mean_{i}'], 4) for i in range(7)]}",
        ]

    # ── KKT classification (adapt_lambda only — eq 22a/b/c of formal spec) ──
    if MODE == "adapt_lambda" and not episode_df.empty:
        kkt = DifferentiableMPCTuner.classify_kkt_lambda(
            episode_df,
            lambda_min=LAMBDA_MIN,
            lambda_max=LAMBDA_MAX,
        )
        lines.append(
            f"KKT classification: {kkt['label']} (case {kkt['case']})  "
            f"λ*={kkt['lambda_final']:+.4f}, |∇λL̂|≈{kkt['abs_grad_mean']:.2e} "
            f"(over last {kkt['n_episodes_used']} episodes)"
        )
    # ── KKT classification (adapt_ba — multi-dim variant) ───────────────────
    if MODE == "adapt_ba" and not episode_df.empty:
        kkt_a = DifferentiableMPCTuner.classify_kkt_a(
            episode_df,
            a_min=A_MIN,
            a_max=A_MAX,
        )
        lines.append(
            f"KKT classification: {kkt_a['label']} (case {kkt_a['case']})  "
            f"a*={np.round(kkt_a['a_final'], 4).tolist()}, "
            f"||∇aL̂||≈{kkt_a['grad_norm']:.2e} "
            f"(over last {kkt_a['n_episodes_used']} episodes)"
        )

    # ── Hard-clip activation rate (eq 25 of formal spec — should be ~0%) ────
    if diff_mpc_mod.tuner is not None:
        rate = diff_mpc_mod.tuner.clip_activation_rate
        n_act  = diff_mpc_mod.tuner._clip_activations
        n_call = diff_mpc_mod.tuner._clip_calls
        lines.append(
            f"hard clip θ:     activations={n_act} / {n_call} ({100.0 * rate:.3f}%) "
            f"← should be ~0% under bounded-policy assumption"
        )

    with open(os.path.join(run_dir, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(["── summary ──"] + lines + ["─────────────"]))


def _generate_plots(run_dir: str, watchdog_trigger_t: float = None) -> None:
    step_df = pd.read_csv(os.path.join(run_dir, "step_metrics.csv"))
    if step_df.empty:
        print("[plots] step_metrics.csv is empty — skipping plot generation.")
        return
    theta_base = diff_mpc_mod.tuner.theta_base
    _plot_cte(step_df, run_dir, watchdog_trigger_t=watchdog_trigger_t)
    _plot_steering(step_df, run_dir, watchdog_trigger_t=watchdog_trigger_t)
    _plot_theta_vs_kappa(step_df, run_dir, theta_base)
    if MODE in ("pretrain", "adapt_lambda", "adapt_ba"):
        ep_path = os.path.join(run_dir, "episode_metrics.csv")
        if os.path.exists(ep_path):
            _plot_training_curves(pd.read_csv(ep_path), run_dir)


# ─────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────
def run_simulation(car, path, pid, mpc_controller, run_dir, recorder):
    path_points = path.to_numpy()
    has_raceline_speed = path_points.shape[1] > 2

    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(2, 3, height_ratios=[2, 1])
    ax1 = fig.add_subplot(gs[0, :])
    left_xy, right_xy = load_bounds(BOUNDS_FILE)
    if left_xy is not None:
        ax1.plot(left_xy[:, 0], left_xy[:, 1], 'k-', lw=0.8, alpha=0.7, label='Bounds')
        ax1.plot(right_xy[:, 0], right_xy[:, 1], 'k-', lw=0.8, alpha=0.7)
    ax1.plot(path_points[:, 0], path_points[:, 1], 'r--', label='Raceline')
    car_path, = ax1.plot([], [], 'b-', label='Car Path')
    car_position, = ax1.plot([], [], 'bo', label='Car Position')
    orientation_quiver = ax1.quiver(car.x, car.y, np.cos(car.yaw), np.sin(car.yaw),
                                    scale=50, color='blue')
    N_pred = mpc_controller.N + 1
    predicted_orientation_quiver = ax1.quiver(
        np.zeros(N_pred), np.zeros(N_pred), np.zeros(N_pred), np.zeros(N_pred),
        scale=80, color='cyan', label='Predicted Orientation')
    predicted_line, = ax1.plot([], [], 'c-', label='Predicted Path')
    path_segment_line, = ax1.plot([], [], 'go-', label='Path Segment')
    ax1.set_xlim(min(path_points[:, 0]) - 10, max(path_points[:, 0]) + 10)
    ax1.set_ylim(min(path_points[:, 1]) - 10, max(path_points[:, 1]) + 10)
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.legend()
    ax1.set_title(f"Lateral MPC w/ policy network — mode={MODE}")
    ax1.axis('equal')

    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[1, 2])

    velocity_line, = ax2.plot([], [], 'b-', label='current v')
    target_velocity_line, = ax2.plot([], [], 'r-', label='target v')
    ax2.set_xlim(0, SIM_MAX_TIME)
    ax2.set_ylim(0, max(path_points[:, 2]) + 25)
    ax2.set_xlabel("t [s]"); ax2.set_ylabel("v [m/s]")
    ax2.legend(); ax2.set_title("Velocity")

    steering_angle_line, = ax3.plot([], [], 'g-', label='δ [rad]')
    ax3.set_xlim(0, SIM_MAX_TIME); ax3.set_ylim(-0.1, 0.1)
    ax3.set_xlabel("t [s]"); ax3.set_ylabel("δ [rad]")
    ax3.legend(); ax3.set_title("Steering")

    cte_line, = ax4.plot([], [], 'm-', label='CTE [m]')
    ax4.set_xlim(0, SIM_MAX_TIME); ax4.set_ylim(-2, 2)
    ax4.set_xlabel("t [s]"); ax4.set_ylabel("CTE [m]")
    ax4.legend(); ax4.set_title("CTE")

    history = []
    time_data, current_velocity_data, target_velocity_data = [], [], []
    steering_angle_data, cte_data = [], []
    prev_cte_box   = [None]   # closure-mutable previous CTE for the jump filter
    jump_count_box = [0]
    # Live theta print cadence (sim seconds since last print).
    last_print_t_box = [-1e9]
    # Per-episode randomization state. Velocity scale stays at 1.0 unless
    # randomization is on (and we're in pretrain or adapt_lambda). Lateral
    # teleport is applied directly to car.x/car.y at episode boundaries.
    rng_box       = [random.Random(RANDOM_SEED)]
    vel_scale_box = [1.0]
    # Per-lap velocity-cap curriculum state. Active only in pretrain. In other
    # modes v_cap_box stays at +inf so the throttle target is untouched.
    _pretrain_caps_mps = [float(v) * MPH_TO_MPS for v in PRETRAIN_VEL_CAP_MPH]
    v_cap_box     = [_pretrain_caps_mps[0] if MODE == "pretrain"
                     else float("inf")]
    cap_idx_box   = [0]
    last_lap_box  = [0]
    # Modes that train (and that the watchdog applies to during target rollout).
    training_modes  = ("pretrain", "adapt_lambda", "adapt_ba")
    watchdog_modes  = ("deploy", "adapt_lambda", "adapt_ba")
    # Watchdog state. Active only in deploy and adapt_lambda. Once triggered,
    # λ is snapped to 0 (one-way); in adapt_lambda the run is also flagged
    # for early termination via end_run_box[0] = True (checked by the main
    # loop in run_simulation).
    cte_window  = deque(maxlen=WATCHDOG_OSC_WIN)
    ddot_window = deque(maxlen=WATCHDOG_OSC_WIN)
    watchdog_triggered_box = [False]
    watchdog_reason_box    = [None]
    watchdog_trigger_t_box = [None]
    end_run_box            = [False]

    def compute_cte(closest_idx):
        """
        Signed lateral deviation, using the same sign convention as the
        controller's Frenet n (positive = right of path tangent, in the
        forward-driving sense). Computed as the projection of the
        car-to-path-vertex vector onto the path normal:

            cte = tangent.x * rel.y - tangent.y * rel.x

        which equals -(rel · normal_CCW) = the controller's n.
        """
        car_position = np.array([car.x, car.y])
        if closest_idx == 0:
            point1, point2 = path_points[0, :2], path_points[1, :2]
        elif closest_idx == len(path_points) - 1:
            point1, point2 = path_points[-2, :2], path_points[-1, :2]
        else:
            point1, point2 = path_points[closest_idx - 1, :2], path_points[closest_idx + 1, :2]
        seg = point2 - point1
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            return 0.0
        tangent = seg / seg_len
        rel = car_position - point1
        return float(tangent[0] * rel[1] - tangent[1] * rel[0])

    def compute_closest_idx():
        global last_closest_idx
        s_start = max(last_closest_idx - SEARCH_WINDOW, 0)
        s_end   = min(last_closest_idx + SEARCH_WINDOW, len(path_points))
        d = np.linalg.norm(path_points[s_start:s_end, :2] - np.array([car.x, car.y]), axis=1)
        idx = s_start + int(np.argmin(d))
        if d.min() > 10:
            idx = int(np.argmin(np.linalg.norm(path_points[:, :2] - np.array([car.x, car.y]), axis=1)))
        last_closest_idx = idx
        return idx

    def step_once(frame):
        t_step_start = time.perf_counter()
        t_step = frame * SIM_DT
        closest_idx = compute_closest_idx()
        total = len(path_points)
        s_idx = (closest_idx - 1) % total
        e_idx = (closest_idx + NUM_POINTS) % total
        if e_idx < s_idx:
            seg = np.vstack((path_points[s_idx:], path_points[:e_idx]))
        else:
            seg = path_points[s_idx:e_idx]
        path_segment_line.set_data(seg[:, 0], seg[:, 1])

        cte = compute_cte(closest_idx)
        cte_jumped = (prev_cte_box[0] is not None
                      and abs(cte - prev_cte_box[0]) > CTE_JUMP_THRESH)
        prev_cte_box[0] = cte
        if cte_jumped:
            jump_count_box[0] += 1
            # Drop this step from the training buffer — happens inside the
            # controller via tuner.maybe_store_step. The simulator's lap
            # accumulator excludes it via record_step's cte_jumped flag.
            diff_mpc_mod.tuner.skip_next_store_step()

        cte_data.append(cte)

        # Advance the pretrain velocity-cap curriculum on every completed lap.
        if MODE == "pretrain" and recorder.laps_done > last_lap_box[0]:
            last_lap_box[0] = recorder.laps_done
            new_idx = min(cap_idx_box[0] + 1, len(_pretrain_caps_mps) - 1)
            if new_idx != cap_idx_box[0]:
                cap_idx_box[0] = new_idx
                v_cap_box[0]   = _pretrain_caps_mps[new_idx]
                print(f"[Curriculum] lap {recorder.laps_done} → "
                      f"v_cap = {PRETRAIN_VEL_CAP_MPH[new_idx]} mph "
                      f"({v_cap_box[0]:.2f} m/s)")

        target_velocity = (path_points[closest_idx, 2] * vel_scale_box[0]
                           if has_raceline_speed else car.velocity)
        target_velocity = min(target_velocity, v_cap_box[0])
        throttle = pid.compute(target_velocity, car.velocity, SIM_DT)

        prev_delta = mpc_controller.current_delta
        t_get_lat_start = time.perf_counter()
        steering_angle, predicted_positions = mpc_controller.get_lateral_control(
            car, SIM_DT, closest_idx)
        t_get_lat_ms = 1e3 * (time.perf_counter() - t_get_lat_start)
        delta_dot_cmd = (steering_angle - prev_delta) / SIM_DT

        # Read x0 from the solver (the controller just set it via lbx/ubx).
        try:
            x0_real = mpc_controller.acados_solver.get(0, "x")
        except Exception:
            x0_real = np.zeros(5)

        # κ at the car's current arc-length, looked up on the controller's spline.
        s_now = float(mpc_controller.s0[closest_idx])
        kappa_now = float(mpc_controller.kapparef_s(s_now).full().flatten()[0])

        # ── Watchdog (deploy + adapt_lambda only) ────────────────────────────
        # Layer-2 safety mechanism — eq (26) of the formal spec.
        # Trigger predicates {T_i}: persistent |CTE| violation, instantaneous
        # |δ̇| spike, δ̇ oscillation. Any trigger → λ ← 0 for the rest of the
        # run (one-way). In adapt_lambda we also flag end_run_box[0] = True
        # so the optimizer can't re-discover the dangerous λ region.
        if MODE in watchdog_modes and WATCHDOG_ENABLED:
            cte_window.append(float(cte))
            ddot_window.append(float(delta_dot_cmd))

            if not watchdog_triggered_box[0]:
                cte_bad_count = sum(1 for c in cte_window if abs(c) > WATCHDOG_CTE_MAX)
                cte_bad  = cte_bad_count >= WATCHDOG_CTE_HOLD_K
                ddot_bad = abs(delta_dot_cmd) > WATCHDOG_DDOT_MAX
                osc_metric = (float(np.std(ddot_window))
                              if len(ddot_window) == WATCHDOG_OSC_WIN else 0.0)
                osc_bad = (len(ddot_window) == WATCHDOG_OSC_WIN
                           and osc_metric > WATCHDOG_OSC_MAX)

                if cte_bad or ddot_bad or osc_bad:
                    if cte_bad:
                        reason = "cte_persistent"
                    elif ddot_bad:
                        reason = "ddot_spike"
                    else:
                        reason = "ddot_oscillation"
                    lambda_before = float(diff_mpc_mod.tuner.lambda_t.item())
                    if MODE == "adapt_ba":
                        # Snap a → 0 AND enable the kill switch (a=0 only
                        # collapses to the source policy, not to θ_base).
                        a_before = diff_mpc_mod.tuner.a_t.detach().cpu().numpy().tolist()
                        diff_mpc_mod.tuner.a_t.data.zero_()
                        diff_mpc_mod.tuner._safety_kill_to_base = True
                        snap_note = (f"a snapped to 0 + kill→θ_base (was {a_before})")
                    elif MODE == "deploy" and diff_mpc_mod.tuner._deploy_use_ba:
                        # Deploy on the B·a path ignores λ entirely — λ=0
                        # would be a silent no-op. Use the kill switch.
                        diff_mpc_mod.tuner.lambda_t.data.fill_(0.0)
                        diff_mpc_mod.tuner._safety_kill_to_base = True
                        snap_note = "kill→θ_base (deploy uses B·a path; λ=0 alone is a no-op)"
                    else:
                        diff_mpc_mod.tuner.lambda_t.data.fill_(0.0)
                        snap_note = f"λ snapped to 0 (was {lambda_before:+.4f})"
                    watchdog_triggered_box[0] = True
                    watchdog_reason_box[0]    = reason
                    watchdog_trigger_t_box[0] = float(t_step)
                    recorder.record_watchdog(
                        t=t_step, frame=frame, reason=reason,
                        cte=cte, delta_dot_cmd=delta_dot_cmd,
                        osc_metric=osc_metric, lambda_before=lambda_before,
                    )
                    print(f"[WATCHDOG] t={t_step:7.2f}s reason={reason} "
                          f"→ {snap_note}")
                    if MODE in ("adapt_lambda", "adapt_ba"):
                        end_run_box[0] = True

        # ── Per-step metrics ─────────────────────────────────────────────────
        t_step_ms = 1e3 * (time.perf_counter() - t_step_start)
        # a diagnostics only meaningful in adapt_ba; NaN otherwise.
        if MODE == "adapt_ba":
            a_np_now    = diff_mpc_mod.tuner.a_t.detach().cpu().numpy()
            a_norm_now  = float(np.linalg.norm(a_np_now))
            a_grad_np   = diff_mpc_mod.tuner.last_a_grad
            a_grad_norm = (float(np.linalg.norm(a_grad_np))
                           if a_grad_np is not None and not np.any(np.isnan(a_grad_np))
                           else float("nan"))
        else:
            a_norm_now  = float("nan")
            a_grad_norm = float("nan")
        recorder.record_step(
            t=t_step, frame=frame, s=s_now, x0=x0_real, delta_dot_cmd=delta_dot_cmd,
            v=car.velocity, kappa_now=kappa_now, cte=cte, cte_jumped=cte_jumped,
            theta=diff_mpc_mod.tuner.theta,
            grad_theta=diff_mpc_mod.tuner.last_grad_theta,
            closest_idx=closest_idx, prev_steering=prev_delta, dt=SIM_DT,
            t_policy_ms=diff_mpc_mod.tuner.last_policy_ms,
            t_get_lat_ms=t_get_lat_ms,
            t_sens_ms=diff_mpc_mod.tuner.last_sens_ms,
            t_step_ms=t_step_ms,
            lambda_t=float(diff_mpc_mod.tuner.lambda_t.item()),
            lambda_grad=diff_mpc_mod.tuner.last_lambda_grad,
            a_norm=a_norm_now,
            a_grad_norm=a_grad_norm,
        )

        # Live live-theta print at LIVE_PRINT_EVERY_S cadence.
        if LIVE_PRINT_EVERY_S > 0 and (t_step - last_print_t_box[0]) >= LIVE_PRINT_EVERY_S:
            last_print_t_box[0] = t_step
            theta_now = diff_mpc_mod.tuner.theta
            base = diff_mpc_mod.tuner.theta_base
            with np.errstate(divide="ignore", invalid="ignore"):
                offset = np.log(np.maximum(theta_now / np.maximum(base, 1e-12), 1e-12))
            t_pol  = diff_mpc_mod.tuner.last_policy_ms
            t_sen  = diff_mpc_mod.tuner.last_sens_ms
            sens_s = "—" if np.isnan(t_sen) else f"{t_sen:.2f}ms"
            # λ shown when meaningful (skip in pretrain and adapt_ba where
            # λ is fixed). adapt_ba shows the live a vector instead.
            if MODE == "adapt_ba":
                a_disp = np.array2string(
                    diff_mpc_mod.tuner.a_t.detach().cpu().numpy(),
                    precision=3, floatmode="fixed",
                )
                lambda_s = f" | a={a_disp}"
            elif MODE == "pretrain":
                lambda_s = ""
            else:
                lambda_s = f" | λ={float(diff_mpc_mod.tuner.lambda_t.item()):+.4f}"
            print(f"[θ] mode={MODE} t={t_step:7.2f}s{lambda_s} | "
                  f"θ={np.array2string(theta_now, precision=4, floatmode='fixed')} | "
                  f"log(θ/θ_base)={np.array2string(offset, precision=3, floatmode='fixed')} | "
                  f"policy={t_pol:.2f}ms get_lat={t_get_lat_ms:.2f}ms sens={sens_s} step={t_step_ms:.2f}ms")

        # ── End-of-episode (pretrain + adapt_lambda only) ────────────────────
        if (diff_mpc_mod.tuner.mode in training_modes
                and diff_mpc_mod.tuner.step_in_episode >= diff_mpc_mod.tuner.episode_length):
            diag = diff_mpc_mod.tuner.end_episode()
            recorder.record_episode(diag)
            # Incremental checkpoint per episode
            diff_mpc_mod.tuner.save_artifacts(run_dir)

            # Per-episode randomization. Active in both training modes —
            # diversifies the input distribution to break degeneracies.
            if RANDOMIZE_PER_EPISODE:
                vel_scale_box[0] = rng_box[0].uniform(*RANDOM_VEL_SCALE_RANGE)
                offset_m = rng_box[0].uniform(-RANDOM_OFFSET_RANGE, RANDOM_OFFSET_RANGE)
                if 0 <= closest_idx < len(path_points) - 1:
                    tang = path_points[closest_idx + 1, :2] - path_points[closest_idx, :2]
                else:
                    tang = path_points[-1, :2] - path_points[-2, :2]
                tn = float(np.linalg.norm(tang))
                if tn > 1e-9:
                    tang = tang / tn
                    normal = np.array([-tang[1], tang[0]])
                    car.x = float(car.x + offset_m * normal[0])
                    car.y = float(car.y + offset_m * normal[1])
                print(f"[Randomize] ep={diag['episode'] if diag else '?'}  "
                      f"vel_scale={vel_scale_box[0]:.3f}  Δlat={offset_m:+.3f}m")

        steering_angle_data.append(steering_angle)
        car.update_state(throttle, steering_angle, SIM_DT)
        history.append((car.x, car.y))

        car_path.set_data([p[0] for p in history], [p[1] for p in history])
        car_position.set_data([car.x], [car.y])
        predicted_line.set_data(predicted_positions[:, 0], predicted_positions[:, 1])

        u_pred = np.cos(predicted_positions[:, 2])
        v_pred = np.sin(predicted_positions[:, 2])
        predicted_orientation_quiver.set_offsets(np.c_[predicted_positions[:, 0],
                                                       predicted_positions[:, 1]])
        predicted_orientation_quiver.set_UVC(u_pred, v_pred)
        orientation_quiver.set_offsets(np.array([[car.x, car.y]]))
        orientation_quiver.set_UVC(np.cos(car.yaw), np.sin(car.yaw))

        time_data.append(t_step)
        current_velocity_data.append(car.velocity)
        target_velocity_data.append(target_velocity)
        L = min(len(time_data), len(current_velocity_data), len(target_velocity_data),
                len(steering_angle_data), len(cte_data))
        velocity_line.set_data(time_data[:L], current_velocity_data[:L])
        target_velocity_line.set_data(time_data[:L], target_velocity_data[:L])
        steering_angle_line.set_data(time_data[:L], steering_angle_data[:L])
        cte_line.set_data(time_data[:L], cte_data[:L])

        return (
            car_path, car_position, predicted_line, orientation_quiver,
            predicted_orientation_quiver, velocity_line, target_velocity_line,
            steering_angle_line, cte_line, path_segment_line, closest_idx,
        )

    sim_frame_box = [0]
    t_wall_start = time.perf_counter()

    if LIVE:
        flushed = [False]

        def _flush_once():
            if flushed[0]:
                return
            flushed[0] = True
            t_wall = time.perf_counter() - t_wall_start
            _finish_run(run_dir, recorder, t_wall,
                        watchdog_triggered=watchdog_triggered_box[0],
                        watchdog_reason=watchdog_reason_box[0],
                        watchdog_trigger_t=watchdog_trigger_t_box[0])

        def update(_):
            artists = None
            for _ in range(max(1, int(RENDER_STEPS))):
                artists = step_once(sim_frame_box[0])
                sim_frame_box[0] += 1
                # Watchdog-triggered early termination (adapt_lambda only).
                if end_run_box[0]:
                    print("[run] watchdog requested early termination — flushing.")
                    _flush_once()
                    plt.close(fig)
                    return artists[:-1] if artists else ()
            return artists[:-1]

        fig.canvas.mpl_connect("close_event", lambda _evt: _flush_once())
        total_render_frames = int(SIM_MAX_TIME / SIM_DT / max(1, int(RENDER_STEPS)))
        ani = FuncAnimation(fig, update, frames=total_render_frames,
                            interval=1, blit=True)
        plt.tight_layout()
        plt.show()
        # If the animation completes naturally without window close, flush.
        _flush_once()
    else:
        plt.close(fig)
        # Headless: run until MAX_LAPS laps complete, or watchdog ends the
        # run (adapt_lambda only), or hard cap of SIM_MAX_TIME * 5 frames.
        max_frames = max(int(SIM_MAX_TIME / SIM_DT) * 5, 200_000)
        for frame in range(max_frames):
            step_once(sim_frame_box[0])
            sim_frame_box[0] += 1
            if end_run_box[0]:
                print("[run] watchdog requested early termination — flushing.")
                break
            if recorder.laps_done >= MAX_LAPS:
                break
        t_wall = time.perf_counter() - t_wall_start
        _finish_run(run_dir, recorder, t_wall,
                    watchdog_triggered=watchdog_triggered_box[0],
                    watchdog_reason=watchdog_reason_box[0],
                    watchdog_trigger_t=watchdog_trigger_t_box[0])


def _finish_run(run_dir: str, recorder: MetricsRecorder, t_wall: float,
                watchdog_triggered: bool = False, watchdog_reason: str = None,
                watchdog_trigger_t: float = None) -> None:
    print(f"[run] flushing metrics to {run_dir} ({t_wall:.1f}s wall)")
    recorder.flush()
    # Save artifacts in any mode that produces them. pretrain learns g_φ;
    # adapt_lambda learns λ; adapt_ba learns a. All write lambda.pt +
    # g_phi.pt + theta_base.npy + a_vec.pt + B_matrix.pt.
    if MODE in ("pretrain", "adapt_lambda", "adapt_ba"):
        diff_mpc_mod.tuner.save_artifacts(run_dir)
    _generate_plots(run_dir,
                    watchdog_trigger_t=watchdog_trigger_t)
    _write_summary(run_dir, recorder, t_wall,
                   watchdog_triggered=watchdog_triggered,
                   watchdog_reason=watchdog_reason,
                   watchdog_trigger_t=watchdog_trigger_t)
    print(f"[run] done. open {run_dir}/plots/ and {run_dir}/summary.txt")


# ─────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────
def main():
    if MODE in ("deploy", "adapt_lambda", "adapt_ba") and not LOAD_FROM:
        sys.exit(f"ERROR: {MODE} mode requires LOAD_FROM=<run_dir> at top of file.")

    # Seed everything before any stochastic op (PolicyNetwork init, etc.)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    raceline = load_raceline(TRACK_FILE)
    raceline_points = raceline.to_numpy()

    # Add some offset to the initial position
    POSITION_OFFSET_X = 00   # meters; change as needed
    POSITION_OFFSET_Y = 00   # meters; change as needed

    x0 = float(raceline_points[0, 0]) + POSITION_OFFSET_X
    y0 = float(raceline_points[0, 1]) + POSITION_OFFSET_Y
    if raceline_points.shape[0] > 1:
        dx = float(raceline_points[1, 0]) - float(raceline_points[0, 0])
        dy = float(raceline_points[1, 1]) - float(raceline_points[0, 1])
        yaw0 = float(np.arctan2(dy, dx))
    else:
        yaw0 = 0.0

    car = CarKinematicModel(x=x0, y=y0, yaw=yaw0, velocity=0.0)
    pid = PIDController(kp=18.0, ki=0.25, kd=1.0)

    # Build the tuner BEFORE the controller is constructed, since the
    # controller will start calling tuner.get_weights immediately.
    diff_mpc_mod.tuner = DifferentiableMPCTuner(
        acados_solver=diff_mpc_mod.acados_solver,
        sensitivity_solver=diff_mpc_mod.sensitivity_solver,
        mpc_params_dict=diff_mpc_mod.mpc_params_dict,
        mode=MODE,
        load_from=LOAD_FROM,
        lr_policy=LR_POLICY,
        episode_length=EPISODE_LENGTH,
        log_offset_reg=LOG_OFFSET_REG,
        log_offset_max=LOG_OFFSET_MAX,
        deploy_lambda=DEPLOY_LAMBDA,
        lambda_initial=LAMBDA_INITIAL,
        lr_lambda=LR_LAMBDA,
        lambda_min=LAMBDA_MIN,
        lambda_max=LAMBDA_MAX,
        n_a=N_A,
        a_initial=A_INITIAL,
        lr_a=LR_A,
        a_min=A_MIN,
        a_max=A_MAX,
        B_init=B_INIT,
        verbose=True,
        verbose_step=TUNER_VERBOSE_STEP,
    )
    mpc_controller = MPCController(track_file=TRACK_FILE)

    run_dir = _make_run_dir(MODE, RUN_TAG)
    _write_meta(run_dir, {})
    if MODE in ("pretrain", "adapt_lambda", "adapt_ba"):
        # Save initial artifacts immediately so a crash during the first
        # episode still leaves a valid (untrained) artifact set on disk.
        diff_mpc_mod.tuner.save_artifacts(run_dir)
    print(f"[run] mode={MODE}  live={LIVE}  run_dir={run_dir}")

    recorder = MetricsRecorder(run_dir, total_path_len=len(raceline_points))
    run_simulation(car, raceline, pid, mpc_controller, run_dir, recorder)


if __name__ == "__main__":
    main()
