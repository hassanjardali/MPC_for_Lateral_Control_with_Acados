#!/usr/bin/env python3
"""Deploy each completed LS pretrain for MAX_LAPS and rank vs baseline."""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import diff_wmpc_simulator as sim

MODELS = [
    ("runs/LS/pretrain_20260722-223818_LS_b6_3p5", "from_223818"),
    ("runs/LS/pretrain_20260722-231857_LS_b6_3p5", "from_231857"),
    ("runs/LS/pretrain_20260722-232942_LS_b6_3p5", "from_232942"),
    ("runs/LS/pretrain_20260722-235138_LS_b6_3p5", "from_235138"),
]

sim.MODE = "deploy"
sim.LIVE = False
sim.MAX_LAPS = 3
sim.DEPLOY_LAMBDA = 1.0
sim.WATCHDOG_ENABLED = False   # fair eval — don't snap to baseline mid-run
sim.LIVE_PRINT_EVERY_S = 5.0
sim.RUN_ROOT = "runs/LS"

for load_from, tag in MODELS:
    if not os.path.isfile(os.path.join(load_from, "g_phi.pt")):
        print(f"[skip] missing g_phi.pt: {load_from}")
        continue
    sim.LOAD_FROM = load_from
    sim.RUN_TAG = f"LS_b6_3p5_{tag}"
    sim.last_closest_idx = 0
    print(f"\n{'='*60}\nDEPLOY λ=1  load_from={load_from}\n{'='*60}", flush=True)
    sim.main()

print("\n[batch] all deploys finished.", flush=True)
