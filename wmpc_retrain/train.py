"""wmpc_retrain/train.py -- train one weight policy (one arm, one seed) on the calibrated plant.

    python3 -m wmpc_retrain.train --arm full --seed 0 --out RUN_DIR [--controller wmpc|stable] [options]

`--controller wmpc` (default) trains around the weighted MPC's May-19 anchor (THETA_BASE), weights in p_global,
clipped to [0.1, 40]. `--controller stable` trains around the stable lateral MPC's YAML weights (stable.STABLE_YAML,
the W1 tuned set of the per-corner framework) on the production stable OCP (stable.py), with the clip at
theta_base * exp(+-1.0001 c), which the anchored map never reaches -- the trust-factor hook on the car clips there too.

Protocol (identical for every arm; only the input mask differs):
  * curriculum: one lap at each speed cap of --curriculum [m/s], then the full published profile;
  * per-lap seeded jitter on training laps: profile speed x U[--jitter-v], tyre force scale x (1 +- --jitter-tyre),
    initial lateral offset +- --jitter-n on (re)placements; validation laps have none;
  * one Adam step per --episode buffered ticks;
  * exactly --laps training laps; validation (policy frozen, lambda = training lambda, fixed profile, fixed start) at
    lap 0 and every --val-every laps; the selected checkpoint is the lowest validation n_rms;
  * a run stops early only on divergence: NaN weights, solver failures above 1 % of a lap's ticks, or a validation
    n_rms above 2x lap 0's three times.

Everything goes to RUN_DIR: manifest.json (every setting, seed, plant, sensors, both repos' commits and diffs),
val_curve.csv, updates.csv, train_laps.csv (per-lap metrics), laps/lap_NNN.csv.gz (per-tick logs, written each lap),
ckpt/lap_NNN.pt and best.pt, summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from dataclasses import replace, asdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

from . import bridge
from .plant import PlantParams
from . import stable
from .policy import PolicyNet, ARM_MASKS, THETA_LO, THETA_HI
from .sim import Loop, SensorModel, WmpcController, lap_metrics, anchor_theta_fn
from .track import Track, Profile
from .tuner import Tuner, TrainCfg, LossCfg

HERE = Path(__file__).resolve().parent
THETA_BASE = [2.5, 1.0, 1.5, 2.0, 2.0, 20.5, 1.0]     # May-19 PP anchor (policy_PP meta.json theta_base)
RACELINE = "src/planner/planner/assets/racelines/PP/pp_config_1_safe_a_lat_9_lon_10.csv"   # raceline index 1
START_S = 300.0          # [m] planner station of the dSPACE spawn (DS_INIT_S)
VAL_START_S_BACK = 150.0 # [m] validation starts this far before the line, on the main straight


def sensor_preset(name: str) -> SensorModel:
    """Returns: the named sensor model (dspace10 = the retrain compose, dspace_campaign = Sep 2026, car)."""
    if name == "dspace10":
        return SensorModel(hold_ticks=1, yaw_rate_scale=1.0, vy_measured=False)   # 10 ms INSPVA, no v_y in odometry
    if name == "dspace_campaign":
        return SensorModel.dspace_campaign()
    if name == "car":
        return SensorModel.car()
    raise ValueError(name)


DEFAULT_PROFILE = {"wmpc": HERE / "data/profiles/knob8_dspace10.csv",
                   "stable": HERE / "data/profiles/w1_r3base_cap45.csv"}


def controller_context(kind: str, c: float) -> dict:
    """Solvers and constants of one controller.

    Args:
        kind: "wmpc" or "stable".
        c: box half width of the policy (log units); sets the stable clip.
    Returns:
        dict: nom, sens, sinfo (solver cache), pre (wmpc_preproc), cprm (ControllerParams of the controller's YAML),
        ctrl (solver loading object), theta_base (7,), lo / hi (7,) clip bounds, yaml (path), provenance (dict),
        stack_dir (the stack checkout the controller and the raceline come from).
    """
    if kind == "wmpc":
        _, pre = bridge.import_stack()
        nom, sens, sinfo = bridge.solvers()
        return {"nom": nom, "sens": sens, "sinfo": sinfo, "pre": pre,
                "cprm": pre.ControllerParams.from_yaml(str(bridge.STACK_YAML)), "ctrl": WmpcController(nom),
                "theta_base": np.array(THETA_BASE), "lo": THETA_LO.copy(), "hi": THETA_HI.copy(),
                "yaml": str(bridge.STACK_YAML), "provenance": bridge.provenance(), "stack_dir": bridge.STACK_DIR}
    if kind == "stable":
        pre = stable.import_preproc()
        nom, sens, sinfo = stable.solvers()
        cprm = pre.ControllerParams.from_yaml(str(stable.STABLE_YAML))
        sp = stable.StableParams.from_yaml(str(stable.STABLE_YAML))
        tb = np.array(sp.theta_yaml)
        return {"nom": nom, "sens": sens, "sinfo": sinfo, "pre": pre, "cprm": cprm,
                "ctrl": stable.StableController(nom, pre, cprm, sp), "theta_base": tb,
                "lo": tb * np.exp(-1.0001 * c), "hi": tb * np.exp(1.0001 * c), "yaml": str(stable.STABLE_YAML),
                "provenance": stable.provenance(), "stable_params": sp.to_dict(), "stack_dir": stable.STACK_DIR}
    raise ValueError(kind)


def build_context(args):
    """Controller context, track, profile, plant (shared by train and eval).

    Returns:
        (controller context dict, track, profile, plant)
    """
    cc = controller_context(args.controller, args.c)
    track = Track(str(cc["stack_dir"] / RACELINE))
    args.profile = args.profile or str(DEFAULT_PROFILE[args.controller])
    profile = Profile.from_csv(args.profile)
    plant = PlantParams.from_json(args.plant)
    return cc, track, profile, plant


def validate(loop: Loop, profile: Profile, theta_fn, lam_label: str, record_loss: bool, nom, lcfg: LossCfg):
    """One validation lap: from VAL_START_S_BACK before the line to the line, then one measured lap.

    Returns:
        (status, metrics dict, per-tick log DataFrame)
    """
    loop.set_profile(profile)
    loop.place(loop.track.length - VAL_START_S_BACK)
    st, _ = loop.run_lap(theta_fn, -1, record=False)
    if st != "lap":
        return st, {}, None
    losses = []
    alpha = np.array([lcfg.alpha_n, 0.0, lcfg.alpha_psi, lcfg.alpha_psidot, 0.0])

    def hook(hz, theta, odo):
        if record_loss:
            losses.append(sum(w * float(np.sum(alpha * np.asarray(nom.get(s, "x")) ** 2))
                              for s, w in zip(lcfg.stages, lcfg.stage_weights)))
    st, d = loop.run_lap(theta_fn, 0, on_solve=hook)
    m = lap_metrics(d) if d is not None and len(d) else {}
    if losses:
        m["surrogate_pred_mean"] = float(np.mean(losses))
    m["status"] = st
    return st, m, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=sorted(ARM_MASKS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--laps", type=int, default=40)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--plant", default=str(HERE / "data/plant_params.json"))
    ap.add_argument("--controller", default="wmpc", choices=["wmpc", "stable"])
    ap.add_argument("--profile", default=None, help="speed profile CSV (default per controller: DEFAULT_PROFILE)")
    ap.add_argument("--obs-norm", default=str(HERE / "data/obs_norm.json"))
    ap.add_argument("--sensors", default="dspace10", choices=["dspace10", "dspace_campaign", "car"])
    ap.add_argument("--curriculum", default="12.0,15.6,24.6,31.3,38.0,44.7,49.2",
                    help="speed caps [m/s] of the first laps (27/35/55/70/85/100/110 mph), then the full profile; the "
                         "first covers the car's MPC range down to its 11 m/s switching speed")
    ap.add_argument("--jitter-v", default="0.95,1.0")
    ap.add_argument("--jitter-tyre", type=float, default=0.05)
    ap.add_argument("--jitter-n", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--episode", type=int, default=15)
    ap.add_argument("--reg", type=float, default=1e-5)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--form", default="tanh", choices=["tanh", "clip"])
    ap.add_argument("--beta-real", type=float, default=0.0,
                    help="weight of the realized-error term (0 = predicted-trajectory surrogate only)")
    ap.add_argument("--alpha", default=None,
                    help="loss weights n,psi,psidot,u (default the trainer's 12,400,5,0.4)")
    ap.add_argument("--max-hours", type=float, default=4.0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "laps").mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)

    cc, track, profile, plant_base = build_context(args)
    nom, sens, sinfo, pre, cprm, ctrl = cc["nom"], cc["sens"], cc["sinfo"], cc["pre"], cc["cprm"], cc["ctrl"]
    theta_base = [float(x) for x in cc["theta_base"]]
    sensors = sensor_preset(args.sensors)
    norm = json.load(open(args.obs_norm))
    tcfg = TrainCfg(lr=args.lr, episode_len=args.episode, reg=args.reg, c=args.c, lam=args.lam, form=args.form,
                    theta_lo=[float(x) for x in cc["lo"]], theta_hi=[float(x) for x in cc["hi"]])
    lcfg = LossCfg(beta_real=args.beta_real)
    if args.alpha:
        an, ap_, apd, au = (float(x) for x in args.alpha.split(","))
        lcfg = LossCfg(alpha_n=an, alpha_psi=ap_, alpha_psidot=apd, alpha_u=au, beta_real=args.beta_real)
    mask = ARM_MASKS[args.arm]
    policy = PolicyNet(mask)
    tuner = Tuner(policy, np.array(theta_base), np.array(norm["mean"]), np.array(norm["std"]), tcfg, lcfg)
    caps = [float(x) for x in args.curriculum.split(",") if x.strip()]
    jv = [float(x) for x in args.jitter_v.split(",")]

    manifest = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": platform.node(), "argv": sys.argv,
        "args": vars(args), "arm": args.arm, "mask": mask.tolist(), "theta_base": theta_base,
        "controller_kind": args.controller, "controller_yaml": cc["yaml"], "stable_params": cc.get("stable_params"),
        "train_cfg": tcfg.to_dict(), "loss_cfg": lcfg.to_dict(), "obs_norm": norm,
        "plant": plant_base.to_dict(), "sensors": sensors.to_dict(), "controller": cprm.to_dict(),
        "raceline": str(cc["stack_dir"] / RACELINE), "profile": args.profile, "solver": sinfo,
        "stack": cc["provenance"], "trainer_git": bridge.git_state(HERE.parent),
        "torch": torch.__version__, "numpy": np.__version__,
        "protocol": {"start_s": START_S, "val_start_s_back": VAL_START_S_BACK, "curriculum_caps_mps": caps,
                     "jitter_v": jv, "jitter_tyre": args.jitter_tyre, "jitter_n_m": args.jitter_n},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))

    val_loop = Loop(track, plant_base, nom, pre, cprm, np.array(theta_base), sensors=sensors, ctrl=ctrl)
    train_loop = Loop(track, plant_base, nom, pre, cprm, np.array(theta_base), sensors=sensors, ctrl=ctrl)
    theta_train = lambda obs: tuner.theta(obs)[:3]

    val_rows, upd_rows, lap_rows = [], [], []
    best = (np.inf, -1)
    t_start = time.time()

    def do_val(lap):
        nonlocal best
        st, m, d = validate(val_loop, profile, theta_train, "lam", True, nom, lcfg)
        m.update({"lap": lap, "wall_s": time.time() - t_start})
        val_rows.append(m)
        pd.DataFrame(val_rows).to_csv(out / "val_curve.csv", index=False)
        torch.save({"state_dict": policy.state_dict(), "lap": lap, "arm": args.arm, "mask": mask.tolist(),
                    "theta_base": theta_base, "obs_norm": norm, "train_cfg": tcfg.to_dict(),
                    "controller": args.controller, "val_n_rms": m.get("n_rms")}, out / "ckpt" / f"lap_{lap:03d}.pt")
        if d is not None:
            d.to_csv(out / "laps" / f"val_{lap:03d}.csv.gz", index=False)
        nr = m.get("n_rms", np.inf) if st == "lap" else np.inf
        if nr < best[0]:
            best = (nr, lap)
            torch.save(torch.load(out / "ckpt" / f"lap_{lap:03d}.pt"), out / "best.pt")
        print(f"[val] lap {lap:3d}: {st} n_rms {m.get('n_rms', float('nan')):.4f} (best {best[0]:.4f} @ {best[1]})",
              flush=True)
        return st, nr

    st0, nr0 = do_val(0)
    if st0 != "lap":
        raise SystemExit(f"lap-0 validation (= anchor) did not complete: {st0}")
    over = 0

    lap = 0
    train_loop.set_profile(profile)
    train_loop.place(START_S, lateral=float(rng.uniform(-args.jitter_n, args.jitter_n)))

    def hook(hz, theta, odo):
        tuner.sensitivity(nom, sens, hz.x0, theta, hz.obs, hz.s_pred, odo,
                          seed=lambda: ctrl.seed_sensitivity(sens, hz, theta))
        tuner.observe(hz.x0, odo)
        u = tuner.maybe_update()
        if u is not None:
            u["lap"] = lap
            upd_rows.append(u)

    # the drive from the spawn to the line is lap 0's approach; laps count line to line
    st, _ = train_loop.run_lap(theta_train, 0, on_solve=hook, record=False)
    while lap < args.laps:
        if time.time() - t_start > args.max_hours * 3600:
            print("time budget reached", flush=True)
            break
        lap += 1
        cap = caps[lap - 1] if lap - 1 < len(caps) else None
        kv = float(rng.uniform(*jv))
        prof_l = profile.scaled(kv, cap)
        ktyre = 1.0 + float(rng.uniform(-args.jitter_tyre, args.jitter_tyre))
        train_loop.plant.prm = replace(plant_base, scale_f=plant_base.scale_f * ktyre, scale_r=plant_base.scale_r * ktyre)
        train_loop.set_profile(prof_l)
        logs, fails, solver_fail_lap = [], 0, 0
        while True:
            st, d = train_loop.run_lap(theta_train, lap, on_solve=hook)
            if d is not None:
                logs.append(d)
            if st == "lap":
                break
            fails += 1
            tuner.drop_pending()
            s_now = float(track.planner_s(train_loop.s_chord))
            train_loop.place(s_now, lateral=float(rng.uniform(-args.jitter_n, args.jitter_n)))
            if fails > 20:
                print(f"lap {lap}: >20 failures, stopping", flush=True)
                break
        dl = pd.concat(logs) if logs else pd.DataFrame()
        if len(dl):
            dl.to_csv(out / "laps" / f"lap_{lap:03d}.csv.gz", index=False)
        m = lap_metrics(dl) if len(dl) else {}
        m.update({"lap": lap, "cap": cap, "k_v": kv, "k_tyre": ktyre, "fails": fails, "updates": tuner.n_updates,
                  "wall_s": time.time() - t_start})
        lap_rows.append(m)
        pd.DataFrame(lap_rows).to_csv(out / "train_laps.csv", index=False)
        pd.DataFrame(upd_rows).to_csv(out / "updates.csv", index=False)
        print(f"[train] lap {lap:3d} cap {cap} kv {kv:.3f} n_rms {m.get('n_rms', float('nan')):.4f} fails {fails} "
              f"updates {tuner.n_updates} wall {m['wall_s']/60:.1f} min", flush=True)
        if any(not torch.isfinite(p).all() for p in policy.parameters()):
            print("NaN in policy -> stop", flush=True)
            break
        if m.get("n_ticks", 0) and m.get("solver_fail", 0) > 0.01 * m["n_ticks"]:
            print("solver failures > 1 % -> stop", flush=True)
            break
        if fails > 20:
            break
        if lap % args.val_every == 0:
            stv, nr = do_val(lap)
            over = over + 1 if nr > 2.0 * nr0 else over
            if over >= 3:
                print("validation above 2x lap 0 three times -> stop", flush=True)
                break
    if lap % args.val_every != 0:
        do_val(lap)
    summary = {"arm": args.arm, "seed": args.seed, "controller": args.controller, "laps_trained": lap, "best_val_n_rms": best[0],
               "best_lap": best[1], "lap0_val_n_rms": nr0, "updates": tuner.n_updates,
               "wall_min": (time.time() - t_start) / 60}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("summary", summary, flush=True)


if __name__ == "__main__":
    main()
