"""wmpc_retrain/night1.py -- the unattended retrain night: train, test, export, dSPACE, report.

    python3 -m wmpc_retrain.night1 --tag night1 [--arms static speed full] [--seeds 0 1 2] [--parallel 8]
                                   [--laps 40] [--skip-dspace] [--dry-run]

Stages (each writes ROOT/state/<stage>.done or .failed with a json body; a rerun resumes after the last done stage;
ROOT/STOP halts between stages; only processes this script started are ever stopped):

  S0 preflight  gate.json PASS; trainer and stack checkouts committed (manifests must pin a commit); solver cache
                built; >= 4 GB RAM available; >= 50 GB free on IU12; no compose project other than wmpcretrain running.
  S1 train      every arm x seed as its own process (train.py), at most --parallel at once. Continues when every arm
                has >= 2 finished seeds.
  S2 tests      evaluate.py on every run's best.pt, the anchor and the May-19 policy: knob-8 profile and any held-out
                profiles in data/profiles/heldout_*.csv, dSPACE and car sensor chains. coverage.py on the training laps.
  S3 export     export.py on every best.pt (policy.bin + golden set + C++ parity check); failed parity = left out.
  S4 dSPACE     make_retrain_plan.py on the exports, the retrain compose up, then overnight.py on the generated
                plan (blocking).
  S5 report     report.py: tables and figures into ROOT/report/.

ROOT is /media/hjardali/IU12/wmpc_retrain/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from . import bridge

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EXP_DIR = bridge.STACK_DIR / "utils/scripts/wmpc_experiments"
IU12 = Path("/media/hjardali/IU12/wmpc_retrain")


class Night:
    def __init__(self, a):
        self.a = a
        self.root = IU12 / a.tag
        self.state = self.root / "state"
        self.state.mkdir(parents=True, exist_ok=True)
        self.log = open(self.root / "night.log", "a")

    def say(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log.write(line + "\n"); self.log.flush()

    def done(self, st):
        return (self.state / f"{st}.done").exists()

    def mark(self, st, ok, body):
        (self.state / f"{st}.{'done' if ok else 'failed'}").write_text(json.dumps(body, indent=1, default=str))
        self.say(f"{st}: {'DONE' if ok else 'FAILED'} {json.dumps(body, default=str)[:400]}")

    def stop_requested(self):
        return (self.root / "STOP").exists()

    def run(self, cmd, log_path, cwd=None, env=None):
        """Blocking run with output to log_path; returns the exit code."""
        self.say("$ " + " ".join(map(str, cmd)))
        if self.a.dry_run:
            return 0
        with open(log_path, "w") as fh:
            return subprocess.run(list(map(str, cmd)), cwd=cwd or REPO, stdout=fh, stderr=subprocess.STDOUT,
                                  env=env).returncode

    # ── S0 ──────────────────────────────────────────────────────────────────────────────
    def s0(self):
        gate = json.loads((HERE / "data/gate.json").read_text()) if (HERE / "data/gate.json").exists() else {}
        tg, sg = bridge.git_state(REPO), bridge.git_state(bridge.STACK_DIR)
        mem = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
        free = shutil.disk_usage(IU12).free / 1e9
        r = subprocess.run(["docker", "compose", "ls", "--format", "json"], capture_output=True, text=True)
        projects = [p["Name"] for p in json.loads(r.stdout or "[]")]
        checks = {"gate_pass": bool(gate.get("pass")), "trainer_committed": not tg["dirty"],
                  "stack_committed": not sg["dirty"], "ram_gb": round(mem, 1), "ram_ok": mem >= 4.0,
                  "iu12_free_gb": round(free, 1), "disk_ok": free >= 50.0,
                  "compose_projects": projects, "compose_ok": all(p == "wmpcretrain" for p in projects)}
        bridge.solvers()
        ok = all(v for k, v in checks.items() if k.endswith(("_ok", "_pass", "_committed")))
        if self.a.force_preflight and not ok:
            self.say("S0 checks failed but --force-preflight given: continuing")
            ok = True
        self.mark("S0", ok, checks)
        return ok

    # ── S1 ──────────────────────────────────────────────────────────────────────────────
    def s1(self):
        jobs = [(arm, s) for s in self.a.seeds for arm in self.a.arms]
        tdir = self.root / "train"
        tdir.mkdir(exist_ok=True)
        running, finished = [], {}
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        while jobs or running:
            while jobs and len(running) < self.a.parallel:
                arm, s = jobs.pop(0)
                out = tdir / f"{arm}_s{s}"
                if (out / "summary.json").exists():
                    finished[(arm, s)] = 0
                    continue
                cmd = [sys.executable, "-m", "wmpc_retrain.train", "--arm", arm, "--seed", s, "--out", out,
                       "--laps", self.a.laps] + self.a.train_args
                self.say("start " + " ".join(map(str, cmd)))
                if self.a.dry_run:
                    finished[(arm, s)] = 0
                    continue
                out.mkdir(parents=True, exist_ok=True)
                fh = open(out / "train.log", "w")
                running.append(((arm, s), subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=fh,
                                                           stderr=subprocess.STDOUT, env=env), fh))
                time.sleep(20)      # staggered start: solver load and the first validation lap
            for item in list(running):
                key, p, fh = item
                if p.poll() is not None:
                    fh.close()
                    finished[key] = p.returncode
                    running.remove(item)
                    self.say(f"finished {key}: exit {p.returncode}")
            if self.stop_requested():
                for key, p, fh in running:
                    p.terminate()
                self.say("STOP file: terminated running training processes")
                break
            time.sleep(10)
        per_arm = {arm: sum(1 for (a, s), rc in finished.items() if a == arm and rc == 0
                            and (tdir / f"{a}_s{s}" / "summary.json").exists()) for arm in self.a.arms}
        need = min(2, len(self.a.seeds))
        ok = all(n >= need for n in per_arm.values())
        self.mark("S1", ok, {"finished": {f"{a}_s{s}": rc for (a, s), rc in finished.items()}, "ok_per_arm": per_arm})
        return ok

    def runs(self):
        return sorted(str(p.parent) for p in (self.root / "train").glob("*/best.pt"))

    # ── S2 ──────────────────────────────────────────────────────────────────────────────
    def s2(self):
        profiles = [str(HERE / "data/profiles/knob8_dspace10.csv")] + \
            sorted(str(p) for p in (HERE / "data/profiles").glob("heldout_*.csv"))
        edir = self.root / "eval"
        edir.mkdir(exist_ok=True)
        # one evaluate process per run (and one for the anchor and the May-19 policy), --parallel at once
        groups = [("baselines", ["--no-runs"])] + [(Path(r).name, ["--runs", r, "--no-baselines"]) for r in self.runs()]
        procs, rcs = [], {}
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        while groups or procs:
            while groups and len(procs) < self.a.parallel:
                name, extra = groups.pop(0)
                cmd = [sys.executable, "-m", "wmpc_retrain.evaluate", *extra, "--out", edir / name, "--profiles",
                       *profiles, "--sensors", "dspace10", "car"]
                self.say("$ " + " ".join(map(str, cmd)))
                if self.a.dry_run:
                    rcs[name] = 0
                    continue
                fh = open(edir / f"{name}.log", "w")
                procs.append((name, subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=fh, stderr=subprocess.STDOUT,
                                                     env=env), fh))
            for item in list(procs):
                name, p, fh = item
                if p.poll() is not None:
                    fh.close(); rcs[name] = p.returncode; procs.remove(item)
            time.sleep(5)
        parts = [pd.read_csv(f) for f in sorted(edir.glob("*/eval.csv"))]
        if parts:
            pd.concat(parts).to_csv(edir / "eval.csv", index=False)
        rc2 = self.run([sys.executable, "-m", "wmpc_retrain.coverage", "--runs", *self.runs(), "--out",
                        self.root / "coverage"], self.root / "coverage.log")
        ok = bool(parts) and all(v == 0 for v in rcs.values())
        self.mark("S2", ok, {"evaluate_rc": rcs, "coverage_rc": rc2, "profiles": profiles})
        return ok

    # ── S3 ──────────────────────────────────────────────────────────────────────────────
    def s3(self):
        res = {}
        for r in self.runs():
            name = Path(r).name
            man = json.loads((Path(r) / "manifest.json").read_text())
            if man["train_cfg"]["form"] != "tanh":
                res[name] = "skipped (no policy.bin encoding for the hard-clip form)"
                continue
            rc = self.run([sys.executable, "-m", "wmpc_retrain.export", Path(r) / "best.pt",
                           self.root / "export" / name], self.root / f"export_{name}.log")
            res[name] = rc
        ok = sum(1 for v in res.values() if v == 0) >= 1
        self.mark("S3", ok, res)
        return ok

    # ── S4 ──────────────────────────────────────────────────────────────────────────────
    def s4(self):
        if self.a.skip_dspace:
            self.mark("S4", True, {"skipped": True})
            return True
        rc = self.run([sys.executable, EXP_DIR / "make_retrain_plan.py", "--exports", self.root / "export",
                       "--tag", self.a.tag], self.root / "plan.log", cwd=EXP_DIR)
        if rc != 0:
            self.mark("S4", False, {"make_plan_rc": rc})
            return False
        # overnight.py starts the stack processes before its first block, so the compose must already be up
        compose = bridge.STACK_DIR / "utils/dspace_sim/single_car/docker-compose-1car-PP-retrain.yml"
        self.run(["docker", "compose", "-f", compose, "up", "-d"], self.root / "compose_up.log")
        for _ in range(100):
            r = subprocess.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", "iu_autonomous_stack"],
                               capture_output=True, text=True)
            if r.stdout.strip() == "healthy" or self.a.dry_run:
                break
            time.sleep(3)
        rc = self.run([sys.executable, EXP_DIR / "overnight.py", "--plan", EXP_DIR / f"overnight_plan_{self.a.tag}.yaml"],
                      self.root / "dspace_supervisor.log", cwd=EXP_DIR)
        self.mark("S4", rc == 0, {"overnight_rc": rc})
        return rc == 0

    # ── S5 ──────────────────────────────────────────────────────────────────────────────
    def s5(self):
        rc = self.run([sys.executable, "-m", "wmpc_retrain.report", "--root", self.root, "--tag", self.a.tag],
                      self.root / "report.log")
        self.mark("S5", rc == 0, {"report_rc": rc})
        return rc == 0

    def go(self):
        for st in ("S0", "S1", "S2", "S3", "S4", "S5"):
            if self.done(st):
                self.say(f"{st}: already done, skipping")
                continue
            if self.stop_requested():
                self.say("STOP file present: halting")
                return 2
            if not getattr(self, st.lower())():
                if st in ("S0", "S1", "S3"):
                    self.say(f"{st} failed: stopping the night (later stages depend on it)")
                    return 1
        self.say("night complete")
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", nargs="+", default=["static", "speed", "full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--laps", type=int, default=40)
    ap.add_argument("--train-args", nargs=argparse.REMAINDER, default=[],
                    help="extra arguments passed to every train.py (must come last)")
    ap.add_argument("--skip-dspace", action="store_true")
    ap.add_argument("--force-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(Night(a).go())


if __name__ == "__main__":
    main()
