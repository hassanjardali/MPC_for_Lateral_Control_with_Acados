"""wmpc_retrain/w1_stable.py -- train, test and export weight policies around W1 on the stable lateral MPC.

    python3 -m wmpc_retrain.w1_stable [--root /media/hjardali/IU12/wmpc_retrain/w1_stable] [--arms static speed full]
                                      [--seeds 0 1] [--parallel 3] [--laps 40] [--skip-train] [--skip-eval]

The per-corner adaptation framework hosts its trust factor on the stable MPC with the W1 tuned weights; this produces
the policies psi it scales. No dSPACE stage: the dSPACE test is run from the stack.

  train   every arm x seed: train.py --controller stable, lateral-only loss (alpha 12, 0, 0, 0.4), sensor chain
          dspace10, curriculum up to 44.7 m/s, then the W1 base profile capped at 45 m/s (train.DEFAULT_PROFILE).
          A job starts only when fewer than --parallel run and MemAvailable >= --min-free-gb + 0.8 GB, so the dSPACE
          simulator on the same host keeps its memory. Every process runs at nice 19 on one thread.
  eval    evaluate.py --controller stable on every run's best.pt and the anchor: the training profile, three held-out
          profiles (rules and GP settled maps, base x 0.9; all capped at 45 m/s) and the uncapped base profile (where
          the trainer plant is known to diverge from dSPACE above ~50 m/s; reported, never used for selection).
  export  export.py on every best.pt into ROOT/<arm>_s<seed>/ (policy.bin, golden.csv, export.json with the C++ parity
          result).

Outputs: ROOT/train/<arm>_s<seed>/ (run dirs), ROOT/eval/<profile>/eval.csv, ROOT/<arm>_s<seed>/, ROOT/summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROFILES = HERE / "data/profiles"
EVAL_PROFILES = ["w1_r3base_cap45", "heldout_w1_rules_cap45", "heldout_w1_gp_cap45", "heldout_w1_r3base_x090_cap45",
                 "w1_r3base"]
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore")


def mem_available_gb() -> float:
    """Returns: MemAvailable from /proc/meminfo [GB]."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def run_pool(jobs, parallel: int, min_free_gb: float, log_dir: Path):
    """Runs shell-free commands with a process and memory limit.

    Args:
        jobs: list of (name, argv).
        parallel: at most this many at once.
        min_free_gb: a job starts only while MemAvailable >= this + 0.8 GB.
        log_dir: each job's stdout/stderr goes to log_dir/<name>.log.
    Returns:
        {name: exit code}.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running, codes = list(jobs), {}, {}
    while pending or running:
        for name, p in list(running.items()):
            if p.poll() is not None:
                codes[name] = p.returncode
                del running[name]
                print(f"[{time.strftime('%H:%M:%S')}] done {name} rc {p.returncode}", flush=True)
        if pending and len(running) < parallel and mem_available_gb() >= min_free_gb + 0.8:
            name, argv = pending.pop(0)
            f = open(log_dir / f"{name}.log", "w")
            running[name] = subprocess.Popen(["nice", "-n", "19", sys.executable, "-u", *argv], cwd=str(REPO),
                                             env=ENV, stdout=f, stderr=subprocess.STDOUT)
            print(f"[{time.strftime('%H:%M:%S')}] start {name} (mem {mem_available_gb():.1f} GB)", flush=True)
            time.sleep(20)            # let it allocate before judging memory for the next one
            continue
        time.sleep(15)
    return codes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/media/hjardali/IU12/wmpc_retrain/w1_stable")
    ap.add_argument("--arms", nargs="+", default=["static", "speed", "full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--laps", type=int, default=40)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    runs = [(arm, s) for arm in a.arms for s in a.seeds]
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "argv": sys.argv, "runs": {}}

    if not a.skip_train:
        jobs = [(f"{arm}_s{s}", ["-m", "wmpc_retrain.train", "--controller", "stable", "--arm", arm, "--seed", str(s),
                                 "--out", str(root / "train" / f"{arm}_s{s}"), "--laps", str(a.laps),
                                 "--alpha", "12,0,0,0.4", "--curriculum", "12.0,15.6,24.6,31.3,38.0,44.7"])
                for arm, s in runs]
        summary["train_rc"] = run_pool(jobs, a.parallel, a.min_free_gb, root / "logs")
    run_dirs = [str(root / "train" / f"{arm}_s{s}") for arm, s in runs
                if (root / "train" / f"{arm}_s{s}" / "best.pt").exists()]

    if not a.skip_eval:
        jobs = [(f"eval_{p}", ["-m", "wmpc_retrain.evaluate", "--controller", "stable", "--runs", *run_dirs,
                               "--out", str(root / "eval" / p), "--profiles", str(PROFILES / f"{p}.csv"),
                               "--sensors", "dspace10", "--laps", "2"]) for p in EVAL_PROFILES]
        summary["eval_rc"] = run_pool(jobs, a.parallel, a.min_free_gb, root / "logs")

    from . import export as ex
    for rd in run_dirs:
        name = Path(rd).name
        try:
            rec = ex.export(str(Path(rd) / "best.pt"), str(root / name))
            summ = json.loads((Path(rd) / "summary.json").read_text())
            summary["runs"][name] = {"export": rec, "train": summ}
        except Exception as e:                      # one failed export must not lose the others
            summary["runs"][name] = {"export_error": repr(e)}
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (root / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: (v.get("export", {}).get("parity_pass"), v.get("train", {}).get("best_val_n_rms"))
                      for k, v in summary["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
