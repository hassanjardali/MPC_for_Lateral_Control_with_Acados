"""wmpc_retrain/static_search.py -- the best single retune: black-box search of a constant log-offset g.

    python3 -m wmpc_retrain.static_search --out DIR [--workers 8] [--n0 64] [--rounds 4] [--per-round 16] [--seed 0]

A reference, not a training method: theta = clip(theta_base * exp(g)), g in the same box [-c, c]^7 (c = 1) as the
policies, scored by the validation lap's n_rms on the calibrated plant (same profile, sensor chain and start as
train.py's validation). Stage 1: n0 Latin-hypercube points plus the four box corners of the calibration screen and
g = 0. Then `rounds` rounds of Gaussian perturbations (sd halving each round, starting at 0.4) around the best four.
Each evaluation is an independent process-pool task with its own solver. Writes DIR/evals.csv (every g and its
n_rms), DIR/g_static.json ({"g_static": [...], "n_rms": ..., "anchor_n_rms": ...}).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_CTX = {}


def _init(profile: str, plant: str, sensors: str):
    from . import bridge
    from .plant import PlantParams
    from .sim import Loop
    from .track import Track, Profile
    from .train import THETA_BASE, RACELINE, sensor_preset
    nom, _, _ = bridge.solvers()
    _, pre = bridge.import_stack()
    cprm = pre.ControllerParams.from_yaml(str(bridge.STACK_YAML))
    tr = Track(str(bridge.STACK_DIR / RACELINE))
    loop = Loop(tr, PlantParams.from_json(plant), nom, pre, cprm, np.array(THETA_BASE), sensors=sensor_preset(sensors))
    loop.set_profile(Profile.from_csv(profile))
    _CTX.update(loop=loop, tb=np.array(THETA_BASE))


def _eval(g):
    from .sim import fixed_theta_fn, lap_metrics
    from .train import VAL_START_S_BACK
    loop, tb = _CTX["loop"], _CTX["tb"]
    th = np.clip(tb * np.exp(np.asarray(g, float)), 0.1, 40.0)
    fn = fixed_theta_fn(th, tb)
    loop.place(loop.track.length - VAL_START_S_BACK)
    st, _ = loop.run_lap(fn, -1, record=False)
    if st != "lap":
        return list(g), st, np.inf
    st, d = loop.run_lap(fn, 0)
    m = lap_metrics(d) if d is not None and len(d) else {}
    return list(g), st, (m.get("n_rms", np.inf) if st == "lap" else np.inf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n0", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per-round", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--profile", default=str(HERE / "data/profiles/knob8_dspace10.csv"))
    ap.add_argument("--plant", default=str(HERE / "data/plant_params.json"))
    ap.add_argument("--sensors", default="dspace10")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    c = a.c
    # Latin hypercube in [-c, c]^7
    lhs = (np.stack([rng.permutation(a.n0) for _ in range(7)], 1) + rng.random((a.n0, 7))) / a.n0
    pts = list(c * (2 * lhs - 1))
    corners = {"high_gain": [1, 1, 1, 1, 1, -1, 1], "low_gain": [-1, -1, -1, -1, -1, 1, -1],
               "low_damping": [1, -1, 1, -1, 0, -1, 0], "high_damping": [-1, 1, -1, 1, 0, 1, 0]}
    pts += [c * np.asarray(v, float) for v in corners.values()] + [np.zeros(7)]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.profile, a.plant, a.sensors)) as ex:
        def run(batch, tag):
            for g, st, nr in ex.map(_eval, batch):
                rows.append({"stage": tag, **{f"g_{i}": x for i, x in enumerate(g)}, "status": st, "n_rms": nr})
            pd.DataFrame(rows).to_csv(out / "evals.csv", index=False)
        run(pts, "init")
        sd = 0.4 * c
        for r in range(a.rounds):
            d = pd.DataFrame(rows).sort_values("n_rms")
            best = d.head(4)[[f"g_{i}" for i in range(7)]].values
            cand = [np.clip(best[k % 4] + rng.normal(0, sd, 7), -c, c) for k in range(a.per_round)]
            run(cand, f"round{r + 1}")
            sd *= 0.5
            print(f"round {r + 1}: best n_rms {pd.DataFrame(rows).n_rms.min():.4f}", flush=True)
    d = pd.DataFrame(rows).sort_values("n_rms")
    b = d.iloc[0]
    anchor = float(d[(d[[f'g_{i}' for i in range(7)]].abs().sum(axis=1) == 0)].n_rms.min())
    res = {"g_static": [float(b[f"g_{i}"]) for i in range(7)], "n_rms": float(b.n_rms), "anchor_n_rms": anchor,
           "evaluations": int(len(d)), "profile": a.profile, "sensors": a.sensors, "c": c}
    (out / "g_static.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
