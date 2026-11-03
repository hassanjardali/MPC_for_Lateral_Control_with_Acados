"""wmpc_retrain/calibrate/profile_from_dspace.py -- the published speed profile v_ref(s), from dSPACE anchor laps.

The trainer must drive the speeds the stack's planner publishes in dSPACE (velocity profile at the a_lat knob of the
runs). This reads every given run's control_debug.csv (MPC ticks of its eval laps), bins the published `v_ref` by the
planner station `s` (1 m bins over the lap), takes the median per bin, fills empty bins periodically, and writes a
Profile CSV with its provenance.

    python3 -m wmpc_retrain.calibrate.profile_from_dspace OUT.csv RUN_DIR [RUN_DIR ...] [--length 2822.7]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..track import Profile


def eval_rows(run_dir: Path) -> pd.DataFrame:
    """Returns: the MPC-active rows of the run's eval laps (run_manifest eval_lap_numbers)."""
    d = pd.read_csv(run_dir / "control_debug.csv")
    man = json.loads((run_dir / "run_manifest.json").read_text())
    laps = man.get("eval_lap_numbers") or json.loads((run_dir / "metrics.json").read_text()).get("eval_lap_numbers")
    d = d[(d.mpc_active == 1) & d.lap.isin(laps)]
    return d


def build(run_dirs, length: float) -> Profile:
    """Median published speed per 1 m planner-station bin over the given runs.

    Args:
        run_dirs: dSPACE run folders.
        length: lap length in the planner frame [m].
    Returns:
        Profile on stations 0.5, 1.5, ... [m].
    """
    d = pd.concat([eval_rows(Path(r))[["s", "v_ref"]] for r in run_dirs])
    edges = np.arange(0.0, length + 1.0, 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    b = np.clip(np.digitize(d.s.values, edges) - 1, 0, len(centers) - 1)
    med = pd.Series(d.v_ref.values).groupby(b).median()
    v = np.full(len(centers), np.nan)
    v[med.index.values] = med.values
    ok = np.isfinite(v)
    v = np.interp(centers, centers[ok], v[ok], period=length)
    return Profile(centers, v, length)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--length", type=float, required=True, help="planner-frame lap length [m] (Track.length)")
    a = ap.parse_args()
    prof = build(a.runs, a.length)
    prof.to_csv(a.out, source="median v_ref per 1 m station over eval laps of: " + " ".join(Path(r).name for r in a.runs))
    print(f"wrote {a.out}: {len(prof.s)} bins, v {prof.v.min():.1f}..{prof.v.max():.1f} m/s, mean {prof.v.mean():.1f}")


if __name__ == "__main__":
    main()
