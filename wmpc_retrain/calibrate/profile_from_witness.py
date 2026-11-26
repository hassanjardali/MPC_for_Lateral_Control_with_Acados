"""wmpc_retrain/calibrate/profile_from_witness.py -- the published speed profile v_ref(s), from framework sim runs.

The stable-controller policy must be trained at the speeds the per-corner framework drives in dSPACE. Those runs
(envelope_overnight.py, `node/master_100hz.csv` of the witness node) log the planner station `s` and the published
target speed `v_t` (ControlStatus.target_velocity_mps) at 100 Hz. This bins `v_t` by station (1 m bins over the lap)
over the chosen laps, takes the median per bin, fills empty bins periodically, optionally scales the speeds, and
writes a Profile CSV with its provenance.

    python3 -m wmpc_retrain.calibrate.profile_from_witness OUT.csv RUN_DIR[:LAP_FIRST-LAP_LAST] [...] [--scale 1.0]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..track import Profile

LENGTH = 2822.674819        # [m] planner-frame lap length of the PP raceline (Track.length, raceline_meta.json L)


def rows(spec: str) -> pd.DataFrame:
    """Station and target speed of one run's chosen laps.

    Args:
        spec: RUN_DIR, or RUN_DIR:A-B for laps A..B inclusive (default: every lap >= 1, i.e. after the first line).
    Returns:
        DataFrame with columns s, v_t.
    """
    run, _, laps = spec.partition(":")
    d = pd.read_csv(Path(run) / "node" / "master_100hz.csv", usecols=["lap", "s", "v_t"])
    if laps:
        a, b = (int(x) for x in laps.split("-"))
        d = d[(d.lap >= a) & (d.lap <= b)]
    else:
        d = d[d.lap >= 1]
    return d.dropna()


def build(specs, scale: float = 1.0, length: float = LENGTH) -> Profile:
    """Median published speed per 1 m planner-station bin.

    Args:
        specs: run specs (see rows).
        scale: factor on every speed (held-out profiles).
        length: lap length in the planner frame [m].
    Returns:
        Profile on stations 0.5, 1.5, ... [m].
    """
    d = pd.concat([rows(s) for s in specs])
    edges = np.arange(0.0, length + 1.0, 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    centers = centers[centers < length]
    b = np.clip(np.digitize(np.mod(d.s.values, length), edges) - 1, 0, len(centers) - 1)
    med = pd.Series(d.v_t.values).groupby(b).median()
    v = np.full(len(centers), np.nan)
    v[med.index.values] = med.values
    ok = np.isfinite(v)
    v = np.interp(centers, centers[ok], v[ok], period=length) * scale
    return Profile(centers, v, length)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    prof = build(a.runs, a.scale)
    src = "median v_t per 1 m station of: " + " ".join(f"{Path(r.partition(':')[0]).name}{':' + r.partition(':')[2] if r.partition(':')[2] else ''}" for r in a.runs)
    if a.scale != 1.0:
        src += f", speeds x {a.scale}"
    prof.to_csv(a.out, source=src)
    print(f"wrote {a.out}: {len(prof.s)} bins, v {prof.v.min():.1f}..{prof.v.max():.1f} m/s, mean {prof.v.mean():.1f}")


if __name__ == "__main__":
    main()
