"""wmpc_retrain/export.py -- a trained checkpoint to policy.bin, with the parity check against the car's forward pass.

    python3 -m wmpc_retrain.export CKPT OUT_DIR

Writes OUT_DIR/policy.bin through the stack's export_policy.export_retrain (version 4, anchored, per-input
normalization, input mask baked into the first layer), OUT_DIR/golden.csv (data/golden_obs.npy: 2,000 raw
observations from field sessions A and B and a dSPACE anchor lap, each with the clipped weights the TRAINER's own
forward pass gives -- the same function training used), then runs the stack's wmpc_policy_parity tool, built from
policy_network.cpp (the code the car runs), on the pair. OUT_DIR/export.json records both and the parity result.
Exit status 1 if the parity check fails.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import bridge
from .policy import PolicyNet
from .tuner import Tuner, TrainCfg, LossCfg

HERE = Path(__file__).resolve().parent
CTRL = bridge.STACK_DIR / "src/control/controller"


def parity_tool() -> Path:
    """Builds (once per policy_network.cpp version) and returns the host wmpc_policy_parity binary."""
    key = bridge.sha256(CTRL / "src/policy_network.cpp")[:12] + bridge.sha256(CTRL / "src/policy_parity_main.cpp")[:6]
    exe = bridge.CACHE_ROOT / f"wmpc_policy_parity_{key}"
    if not exe.exists():
        bridge.CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["g++", "-std=c++17", "-O2", f"-I{CTRL / 'include'}", "-I/usr/include/eigen3",
                        str(CTRL / "src/policy_parity_main.cpp"), str(CTRL / "src/policy_network.cpp"), "-o", str(exe)],
                       check=True)
    return exe


def golden(ckpt: dict, obs: np.ndarray) -> np.ndarray:
    """Returns: (n, 7) clipped weights of the checkpoint's policy at the given raw observations (trainer path)."""
    pol = PolicyNet(np.asarray(ckpt["mask"], float))
    pol.load_state_dict(ckpt["state_dict"])
    tc = ckpt["train_cfg"]
    t = Tuner(pol, np.asarray(ckpt["theta_base"]), np.asarray(ckpt["obs_norm"]["mean"]),
              np.asarray(ckpt["obs_norm"]["std"]), TrainCfg(**tc), LossCfg())
    return np.stack([t.theta(o)[0] for o in obs])


def export(ckpt_path: str, out_dir: str) -> dict:
    """Exports and checks one checkpoint.

    Returns:
        the export record (also written to OUT_DIR/export.json); "parity_pass" says whether the car's forward pass
        reproduces the trainer's within 1e-5 relative on every golden row.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if str(bridge.MPC_DIR) not in sys.path:
        sys.path.insert(0, str(bridge.MPC_DIR))
    import export_policy as ep
    rec = ep.export_retrain(ckpt_path, str(out / "policy.bin"))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    obs = np.load(HERE / "data/golden_obs.npy")
    th = golden(ck, obs)
    cols = [f"obs_{i}" for i in range(6)] + [f"theta_{i}" for i in range(7)]
    np.savetxt(out / "golden.csv", np.column_stack([obs, th]), delimiter=",", header=",".join(cols), comments="",
               fmt="%.17g")
    r = subprocess.run([str(parity_tool()), str(out / "policy.bin"), str(out / "golden.csv"), "1e-5"],
                       capture_output=True, text=True)
    rec.update({"parity_output": r.stdout.strip(), "parity_pass": r.returncode == 0,
                "policy_bin_sha256": bridge.sha256(out / "policy.bin"),
                "policy_network_cpp_sha256": bridge.sha256(CTRL / "src/policy_network.cpp")})
    (out / "export.json").write_text(json.dumps(rec, indent=1))
    print(rec["parity_output"])
    return rec


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rec = export(sys.argv[1], sys.argv[2])
    sys.exit(0 if rec["parity_pass"] else 1)


if __name__ == "__main__":
    main()
