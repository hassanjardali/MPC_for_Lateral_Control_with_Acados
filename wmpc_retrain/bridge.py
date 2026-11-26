"""wmpc_retrain/bridge.py -- the deployed wMPC, imported from the stack worktree, as the trainer's controller.

The trainer must solve exactly the OCP the car solves. This module imports `generate_wmpc.py` (the OCP) and
`wmpc_preproc.py` (the per-tick input assembly) from a pinned stack worktree (`WMPC_STACK`, default
~/repos/iulart-wmpc), builds the nominal and the sensitivity solver once into a cache keyed by the generator's sha256,
and loads them without rebuilding in every worker process. Nothing is written into a stack checkout: imports run with
bytecode writing off, and solvers are generated only into the cache. It also reports the provenance (paths, sha256,
git commit, dirty flag) every run manifest records. The stable controller (stable.py) reads its own checkout.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

STACK_DIR = Path(os.environ.get("WMPC_STACK", str(Path.home() / "repos" / "iulart-wmpc")))
MPC_DIR = STACK_DIR / "src/control/controller/include/controller/mpc"
STACK_YAML = STACK_DIR / "configs/av24_real_params_PP_sim.yaml"
CACHE_ROOT = Path(os.environ.get("WMPC_SOLVER_CACHE", str(Path(__file__).resolve().parent / "solver_cache")))


def sha256(path: Path) -> str:
    """Returns: the hex sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state(repo: Path) -> Dict:
    """Commit and dirty state of a git checkout.

    Args:
        repo: any path inside the checkout.
    Returns:
        {"commit": full sha, "branch": name, "dirty": bool, "diff": `git diff HEAD` text (empty when clean)}.
    """
    def run(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    diff = run("diff", "HEAD")
    untracked = run("ls-files", "--others", "--exclude-standard")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(diff or untracked), "diff": diff, "untracked": untracked.splitlines()}


def import_from(mpc_dir: Path, *names: str):
    """Imports modules from a stack's controller/mpc directory without writing bytecode there.

    Args:
        mpc_dir: the stack's src/control/controller/include/controller/mpc.
        names: module names.
    Returns:
        the modules, in order.
    Raises:
        RuntimeError: a module of that name was already imported from somewhere else.
    """
    if str(mpc_dir) not in sys.path:
        sys.path.insert(0, str(mpc_dir))
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # no __pycache__ inside the stack checkout
    try:
        mods = [importlib.import_module(n) for n in names]
    finally:
        sys.dont_write_bytecode = keep
    for mod in mods:
        if Path(mod.__file__).resolve().parent != Path(mpc_dir).resolve():
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not from {mpc_dir}")
    return mods


def import_stack():
    """Imports the stack's generate_wmpc and wmpc_preproc modules from MPC_DIR.

    Returns:
        (generate_wmpc module, wmpc_preproc module).
    """
    gw, pre = import_from(MPC_DIR, "generate_wmpc", "wmpc_preproc")
    return gw, pre


def provenance() -> Dict:
    """Returns: where the controller definition came from (for manifests)."""
    return {"stack_dir": str(STACK_DIR), "stack_git": git_state(STACK_DIR),
            "generate_wmpc_sha256": sha256(MPC_DIR / "generate_wmpc.py"),
            "wmpc_preproc_sha256": sha256(MPC_DIR / "wmpc_preproc.py"),
            "controller_yaml": str(STACK_YAML), "controller_yaml_sha256": sha256(STACK_YAML)}


def _make(gw, sens: bool, cache: Path, generate: bool):
    from acados_template import AcadosOcpSolver
    if sens:
        ocp, _, _ = gw.build_ocp(hessian_approx="EXACT", sensitivity_solver=True)
        ocp.model.name = "LateralDynamicLinearTire_sens"
        ocp.solver_options.qp_solver_ric_alg = 0
        ocp.solver_options.qp_solver_cond_ric_alg = 0
        sub, js = "c_generated_code_sensitivity", "acados_ocp_sensitivity.json"
    else:
        ocp, _, _ = gw.build_ocp(hessian_approx="GAUSS_NEWTON", sensitivity_solver=False)
        ocp.model.name = "LateralDynamicLinearTire_wmpc"
        sub, js = "c_generated_code_wmpc", "acados_ocp_wmpc.json"
    ocp.code_export_directory = str(cache / sub)
    cwd = os.getcwd()
    os.chdir(cache)          # acados writes a few build products relative to the working directory
    try:
        return AcadosOcpSolver(ocp, json_file=str(cache / js), generate=generate, build=generate, verbose=False)
    finally:
        os.chdir(cwd)


def solvers() -> Tuple[object, object, Dict]:
    """The nominal and the sensitivity solver of the deployed wMPC, built once per generator version.

    Returns:
        (nominal AcadosOcpSolver, sensitivity AcadosOcpSolver, info dict with the cache path and the generator sha).
    """
    gw, _ = import_stack()
    key = sha256(MPC_DIR / "generate_wmpc.py")[:16]
    cache = CACHE_ROOT / key
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)              # one process generates; the others wait, then load
        built = (cache / "BUILT").exists()
        nom = _make(gw, False, cache, generate=not built)
        sens = _make(gw, True, cache, generate=not built)
        if not built:
            (cache / "BUILT").write_text(key + "\n")
    return nom, sens, {"solver_cache": str(cache), "generator_key": key}
