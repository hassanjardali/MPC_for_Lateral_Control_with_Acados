"""wmpc_retrain/stable.py -- the stable lateral MPC (LateralMPCController) as the trainer's controller.

The per-corner adaptation framework hosts its trust factor on the STABLE lateral MPC with the W1 tuned weights, not on
the weighted MPC: theta = theta_yaml * exp(lambda * c tanh(raw / c)), with theta in the stable controller's YAML
semantics (Q_n, Q_ndot, Q_psi, Q_psidot, Q_delta, R, Q_beta). This module gives the trainer that controller:

  * the NOMINAL solver is the production OCP itself: `generate_mpc.py` is executed from the stack with its
    AcadosOcpSolver call intercepted, so the OCP object is the one the generator builds (NONLINEAR_LS with the baked
    W = diag(55, 30, 1, 20, 580, 250, 1), residuals scaled by sqrt(theta), the quartic sideslip term, terminal
    W_e = diag(5, 8, 0, 1, 100) on sqrt(3 Q), ERK 3 stages x 4 steps, steering-rate box +-0.25 rad/s, soft steering
    bound +-0.255 rad, SQP-RTI, Gauss-Newton). It is generated into this package's solver cache, never into the stack.
    The weights stay in the stage parameters, exactly as the car writes them every tick;
  * the SENSITIVITY solver is a replica for the gradient only. acados computes solution sensitivities with respect to
    global parameters only for EXTERNAL / LINEAR_LS cost and DISCRETE dynamics, so the replica writes the same cost as
    an EXTERNAL expression, 1/2 sum_i W_ii (y_i - yref_i)^2 with the stage yref as parameters and theta as p_global,
    and the same integrator as a DISCRETE expression (acados' 3-stage explicit tableau, Kutta's RK3, 4 steps), with
    the exact Hessian;
  * `stage_inputs` mirrors the stable getControl (lateral_mpc_controller.cpp) on top of wmpc_preproc.build_horizon:
    the 18 stage parameters [v, kappa, phi, C_af, C_ar, Q(5), R, Q_beta, x_ref(5), u_ref] with x_ref[4] = delta_ref,
    the per-stage tyre-stiffness schedule, and the NLS references the controller sets (yref[4] = delta_ref as well as
    x_ref[4]: the controller subtracts delta_ref twice; yref[6], which the controller never writes, is taken as 0).

The stack checkout is STABLE_STACK (default the main checkout ~/repos/iulart-autonomy-stack, the research branch the
framework runs from), read only: the generator is read and executed in this process, wmpc_preproc is imported from it
without bytecode, and every solver is generated into this package's cache.
"""
from __future__ import annotations

import fcntl
import hashlib
import inspect
import math
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml

from . import bridge

STACK_DIR = Path(os.environ.get("STABLE_STACK", str(Path.home() / "repos" / "iulart-autonomy-stack")))
MPC_DIR = STACK_DIR / "src/control/controller/include/controller/mpc"
CTRL_DIR = STACK_DIR / "src/control/controller"
GENERATOR = MPC_DIR / "generate_mpc.py"
STABLE_YAML = Path(os.environ.get("STABLE_YAML", str(STACK_DIR / "configs/av24_real_params_PP_sim_envelope.yaml")))
NY, NY_E, NP = 7, 5, 18
SENS_NP = 18                # replica stage parameters: v, kappa, phi, C_af, C_ar, x_ref(5), u_ref, yref(7)
YREF6 = 0.0                 # the controller leaves yref[6] (sideslip residual reference) unwritten; taken as 0
_FINAL_CALL = re.compile(r"^constraint, model, acados_solver = acados_settings\(.*\)\s*$", re.M)


# ── the stack generator, executed without its side effect ──────────────────────────────────────────────────────────
def load_generator() -> Dict:
    """Executes generate_mpc.py without its module-level solver build.

    The generator ends with `constraint, model, acados_solver = acados_settings(...)`, which would generate and build
    the solver in the current directory. That one line is removed and AcadosOcpSolver is replaced by a function that
    returns the OCP object, so `acados_settings` hands back the OCP exactly as the generator builds it.

    Returns:
        the generator's namespace, plus "ocp": the production AcadosOcp.
    Raises:
        RuntimeError: the generator no longer ends with that call (it changed; this module must be revisited).
    """
    src = GENERATOR.read_text()
    if len(_FINAL_CALL.findall(src)) != 1:
        raise RuntimeError(f"{GENERATOR}: the module-level acados_settings call was not found exactly once")
    ns: Dict = {"__name__": "generate_mpc_stable", "__file__": str(GENERATOR)}
    exec(compile(_FINAL_CALL.sub("", src), str(GENERATOR), "exec"), ns)
    ns["AcadosOcpSolver"] = lambda ocp, json_file=None, **kw: ocp
    _, _, ocp = ns["acados_settings"](ns["mpc_params_dict"], ns["car_params_dict"], ns["constraints_dict"], ns["x_0"])
    ns["ocp"] = ocp
    return ns


# ── controller constants ───────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StableParams:
    """Stable-controller constants beyond wmpc_preproc.ControllerParams (YAML keys in brackets)."""
    theta_yaml: Tuple[float, ...]        # (Q(5), R, Q_beta) [mpc_params.Q, R, Q_beta]: the base weights
    tyre_schedule_enable: bool           # [mpc_params.tyre_schedule_enable]
    tyre_mf_front: Tuple[float, ...]     # (B, C, D [N]) front axle curve [mpc_params.tyre_mf_front]
    tyre_mf_rear: Tuple[float, ...]      # (B, C, D [N]) rear axle curve [mpc_params.tyre_mf_rear]
    tyre_schedule_max_frac: float        # expected force capped at this fraction of the peak [.., default 0.97]
    mass: float                          # [kg] [vehicle_model.mass]
    Lf: float                            # [m] [vehicle_model.Lf]
    Lr: float                            # [m] [vehicle_model.Lr]

    @classmethod
    def from_yaml(cls, path: str) -> "StableParams":
        """Reads the stable controller's weights and tyre schedule from a controller YAML.

        Args:
            path: configs/av24_real_params_*.yaml.
        Returns:
            StableParams; tyre_schedule_max_frac takes the C++ default 0.97 when the key is absent.
        """
        cfg = yaml.safe_load(open(path))
        vm = cfg["vehicle_model"]["ros__parameters"]
        mp = cfg["control_node_params"]["ros__parameters"]["mpc_params"]
        return cls(theta_yaml=tuple(float(q) for q in mp["Q"]) + (float(mp["R"]), float(mp["Q_beta"])),
                   tyre_schedule_enable=bool(mp.get("tyre_schedule_enable", False)),
                   tyre_mf_front=tuple(float(x) for x in mp.get("tyre_mf_front", [0, 0, 0])),
                   tyre_mf_rear=tuple(float(x) for x in mp.get("tyre_mf_rear", [0, 0, 0])),
                   tyre_schedule_max_frac=float(mp.get("tyre_schedule_max_frac", 0.97)),
                   mass=float(vm["mass"]), Lf=float(vm["Lf"]), Lr=float(vm["Lr"]))

    def to_dict(self) -> Dict:
        """Returns: the constants as a plain dict (for run manifests)."""
        return asdict(self)


def secant_stiffness_per_side(mf, axle_force: float, max_frac: float) -> float:
    """Secant cornering stiffness per tyre of the axle curve F = D sin(C atan(B a)) at the slip that carries the axle
    force on the rising branch (LateralMPCController::secantStiffnessPerSide, line for line).

    Args:
        mf: (B [1/rad], C [-], D [N]) of the axle.
        axle_force: expected lateral force on the axle [N] (sign ignored).
        max_frac: the force is capped at this fraction of the curve's peak before inverting.
    Returns:
        stiffness per tyre [N/rad] (the model doubles it per axle); the initial slope B C D / 2 below 1e-3 D.
    """
    B, C, D = mf
    a_pk = math.tan(math.pi / (2.0 * C)) / B if C > 1.0 else 0.35
    F = lambda a: D * math.sin(C * math.atan(B * a))
    f = min(abs(axle_force), max_frac * F(a_pk))
    if f < 1e-3 * D:
        return 0.5 * B * C * D
    lo, hi = 0.0, a_pk
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if F(mid) < f:
            lo = mid
        else:
            hi = mid
    return 0.5 * f / (0.5 * (lo + hi))


def stage_stiffness(v: float, kappa: float, sp: StableParams) -> Tuple[float, float]:
    """Front and rear stiffness per tyre of one stage from the tyre schedule (setStageStiffness).

    Args:
        v: stage speed [m/s].
        kappa: stage curvature [1/m].
        sp: stable constants (tyre_schedule_enable must be true).
    Returns:
        (C_af, C_ar) [N/rad] per tyre.
    """
    ay = v * v * kappa
    L = sp.Lf + sp.Lr
    cf = secant_stiffness_per_side(sp.tyre_mf_front, sp.mass * sp.Lr / L * ay, sp.tyre_schedule_max_frac)
    cr = secant_stiffness_per_side(sp.tyre_mf_rear, sp.mass * sp.Lf / L * ay, sp.tyre_schedule_max_frac)
    return cf, cr


@dataclass
class StableInputs:
    """What one stable getControl call writes into the solver besides x0."""
    p: np.ndarray        # (N+1, 18) stage parameters, production layout
    yref: np.ndarray     # (N, 7) NLS stage references
    yref_e: np.ndarray   # (5,) NLS terminal reference


def stage_inputs(hz, theta: np.ndarray, sp: StableParams) -> StableInputs:
    """Stage parameters and NLS references of one stable-controller tick.

    Args:
        hz: wmpc_preproc.Horizon of the tick (x0, v_pred, kappa_pred and delta_ref follow the same C++ rules in both
            controllers; hz.p[:, 9] is delta_ref, hz.p[:, 2] the bank angle, hz.p[:, 3:5] the YAML stiffness).
        theta: (7,) weights (Q(5), R, Q_beta) in stable YAML semantics.
        sp: stable constants.
    Returns:
        StableInputs: p[:, 5:12] = theta on every stage, p[:, 16] = delta_ref, p[:, 3:5] the scheduled stiffness when
        the schedule is on; yref[:, 4] = delta_ref, yref[:, 6] = YREF6; yref_e[4] = delta_ref at stage N.
    """
    n1 = hz.p.shape[0]
    p = np.zeros((n1, NP))
    p[:, 0:5] = hz.p[:, 0:5]
    p[:, 5:12] = np.asarray(theta, float)
    delta_ref = hz.p[:, 9]
    p[:, 16] = delta_ref
    if sp.tyre_schedule_enable:
        for j in range(n1):
            p[j, 3], p[j, 4] = stage_stiffness(p[j, 0], p[j, 1], sp)
    yref = np.zeros((n1 - 1, NY))
    yref[:, 4] = delta_ref[:-1]
    yref[:, 6] = YREF6
    yref_e = np.zeros(NY_E)
    yref_e[4] = delta_ref[-1]
    return StableInputs(p=p, yref=yref, yref_e=yref_e)


# ── the sensitivity replica ────────────────────────────────────────────────────────────────────────────────────────
def build_sensitivity_ocp(ns: Dict):
    """The EXTERNAL / DISCRETE replica of the production OCP, with theta in p_global, for solution sensitivities.

    Args:
        ns: load_generator() namespace (its model function, dictionaries and production OCP are reused).
    Returns:
        AcadosOcp named LateralDynamicLinearTire_stsens.
    """
    from acados_template import AcadosOcp, AcadosModel
    from casadi import MX, Function, vertcat, atan2, sqrt

    prod = ns["ocp"]
    mpc, car, con = ns["mpc_params_dict"], ns["car_params_dict"], ns["constraints_dict"]
    model, constraint = ns["LateralDynamicLinearTire"](car, con, ns["x_0"])
    nx, nu = model.x.size1(), model.u.size1()
    x, u, p5 = model.x, model.u, model.p                  # p5 = (v, kappa, phi, C_af, C_ar)
    x_ref = MX.sym("x_ref", nx, 1)
    u_ref = MX.sym("u_ref", nu, 1)
    yref = MX.sym("yref", NY, 1)
    theta = MX.sym("theta", 7, 1)
    Q, R, Qb = theta[0:5], theta[5], theta[6]

    f = Function("f_expl", [x, u, p5], [model.f_expl_expr])
    N, Tf = int(mpc["N"]), float(mpc["Tf"])
    steps = int(mpc["sim_method_num_steps"])
    h = Tf / N / steps
    xn = x
    for _ in range(steps):                                # acados ERK, ns = 3: Kutta's third-order tableau
        k1 = f(xn, u, p5)
        k2 = f(xn + 0.5 * h * k1, u, p5)
        k3 = f(xn + h * (-k1 + 2.0 * k2), u, p5)
        xn = xn + h * (k1 / 6.0 + 2.0 * k2 / 3.0 + k3 / 6.0)

    W = np.diag(np.asarray(prod.cost.W, float))
    We = np.diag(np.asarray(prod.cost.W_e, float))
    beta = atan2(x[1], p5[0])
    y = [(x[i] - x_ref[i]) * sqrt(Q[i]) for i in range(nx)] + [(u[0] - u_ref[0]) * sqrt(R), beta ** 2 * Qb]
    stage = 0.5 * sum(float(W[i]) * (y[i] - yref[i]) ** 2 for i in range(NY))
    ye = [(x[i] - x_ref[i]) * sqrt(3 * Q[i]) for i in range(nx)]
    term = 0.5 * sum(float(We[i]) * (ye[i] - yref[i]) ** 2 for i in range(NY_E))

    m = AcadosModel()
    m.name = "LateralDynamicLinearTire_stsens"
    m.x, m.u, m.xdot, m.z = x, u, model.xdot, vertcat()
    m.p = vertcat(p5, x_ref, u_ref, yref)
    m.p_global = theta
    m.disc_dyn_expr = xn
    m.con_h_expr = constraint.expr
    m.cost_expr_ext_cost = stage
    m.cost_expr_ext_cost_e = term

    ocp = AcadosOcp()
    ocp.model = m
    ocp.cost.cost_type = "EXTERNAL"
    ocp.cost.cost_type_e = "EXTERNAL"
    ocp.solver_options.N_horizon = N
    ns_ = 1
    ocp.cost.zl = np.asarray(prod.cost.zl, float)
    ocp.cost.zu = np.asarray(prod.cost.zu, float)
    ocp.cost.Zl = np.asarray(prod.cost.Zl, float)
    ocp.cost.Zu = np.asarray(prod.cost.Zu, float)
    ocp.constraints.lbu = np.asarray(prod.constraints.lbu, float)
    ocp.constraints.ubu = np.asarray(prod.constraints.ubu, float)
    ocp.constraints.idxbu = np.asarray(prod.constraints.idxbu)
    ocp.constraints.lh = np.asarray(prod.constraints.lh, float)
    ocp.constraints.uh = np.asarray(prod.constraints.uh, float)
    ocp.constraints.lsh = np.zeros(ns_)
    ocp.constraints.ush = np.zeros(ns_)
    ocp.constraints.idxsh = np.arange(ns_)
    ocp.constraints.x0 = np.asarray(ns["x_0"], float)
    so = ocp.solver_options
    so.tf = Tf
    so.integrator_type = "DISCRETE"
    so.nlp_solver_type = "SQP_RTI"
    so.hessian_approx = "EXACT"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    so.qp_solver_cond_N = N
    so.with_solution_sens_wrt_params = True
    so.qp_solver_ric_alg = 0
    so.qp_solver_cond_ric_alg = 0
    so.nlp_solver_max_iter = int(mpc["nlp_solver_max_iter"])
    so.tol = float(mpc["tol"])
    ocp.parameter_values = np.zeros(SENS_NP)
    ocp.parameter_values[0] = mpc["vref"]
    ocp.parameter_values[3] = car["C_af"]
    ocp.parameter_values[4] = car["C_ar"]
    ocp.p_global_values = np.hstack([mpc["Q"], mpc["R"], mpc["Q_beta"]]).astype(float)
    return ocp


def sens_params(si: StableInputs) -> np.ndarray:
    """Replica stage parameters from the production inputs.

    Args:
        si: production stage parameters and references of one tick.
    Returns:
        (N+1, 18) [v, kappa, phi, C_af, C_ar, x_ref(5), u_ref, yref(7)]; stage N carries yref_e in yref[0:5].
    """
    n1 = si.p.shape[0]
    q = np.zeros((n1, SENS_NP))
    q[:, 0:5] = si.p[:, 0:5]
    q[:, 5:11] = si.p[:, 12:18]
    q[:-1, 11:18] = si.yref
    q[-1, 11:16] = si.yref_e
    return q


# ── solvers ────────────────────────────────────────────────────────────────────────────────────────────────────────
def import_preproc():
    """Returns: the stable checkout's wmpc_preproc module (x0, horizon sweep, observation)."""
    (pre,) = bridge.import_from(MPC_DIR, "wmpc_preproc")
    return pre


def provenance() -> Dict:
    """Returns: where the stable controller definition came from (for manifests)."""
    return {"stack_dir": str(STACK_DIR), "stack_git": bridge.git_state(STACK_DIR),
            "wmpc_preproc_sha256": bridge.sha256(MPC_DIR / "wmpc_preproc.py"),
            "generate_mpc_sha256": bridge.sha256(GENERATOR), "stable_py_sha256": bridge.sha256(Path(__file__)),
            "controller_yaml": str(STABLE_YAML), "controller_yaml_sha256": bridge.sha256(STABLE_YAML),
            "yref6_assumed": YREF6}


def cache_key() -> str:
    """Returns: the solver-cache key (the generator file and the source of build_sensitivity_ocp)."""
    h = hashlib.sha256(GENERATOR.read_bytes() + inspect.getsource(build_sensitivity_ocp).encode()).hexdigest()
    return "stable_" + h[:16]


def solvers():
    """The production nominal solver and the sensitivity replica, built once per generator/replica version.

    Returns:
        (nominal AcadosOcpSolver, sensitivity AcadosOcpSolver, info dict with the cache path and key).
    """
    from acados_template import AcadosOcpSolver
    key = cache_key()
    cache = bridge.CACHE_ROOT / key
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        built = (cache / "BUILT").exists()
        ns = load_generator()
        ocp = ns["ocp"]
        ocp.code_export_directory = str(cache / "c_generated_code")
        sens_ocp = build_sensitivity_ocp(ns)
        sens_ocp.code_export_directory = str(cache / "c_generated_code_stsens")
        cwd = os.getcwd()
        os.chdir(cache)
        try:
            nom = AcadosOcpSolver(ocp, json_file=str(cache / "acados_ocp.json"), generate=not built, build=not built,
                                  verbose=False)
            sens = AcadosOcpSolver(sens_ocp, json_file=str(cache / "acados_ocp_stsens.json"), generate=not built,
                                   build=not built, verbose=False)
        finally:
            os.chdir(cwd)
        if not built:
            (cache / "BUILT").write_text(key + "\n")
    return nom, sens, {"solver_cache": str(cache), "generator_key": key}


class StableController:
    """The stable controller's per-tick solver loading, for the closed loop and the tuner."""

    kind = "stable"

    def __init__(self, nominal, pre, cprm, sp: StableParams):
        """Args:
            nominal: the production nominal solver (solvers()[0]).
            pre: the stack's wmpc_preproc module (horizon sweep and observation).
            cprm: wmpc_preproc.ControllerParams read from the stable YAML.
            sp: stable constants from the same YAML.
        """
        self.nominal, self.pre, self.cprm, self.sp = nominal, pre, cprm, sp
        self.last: StableInputs = None

    def load_nominal(self, hz, theta: np.ndarray):
        """Writes x0, the stage parameters (theta included) and the NLS references into the nominal solver.

        Args:
            hz: the tick's Horizon.
            theta: (7,) weights in stable YAML semantics.
        """
        si = stage_inputs(hz, theta, self.sp)
        nom = self.nominal
        nom.set(0, "lbx", hz.x0)
        nom.set(0, "ubx", hz.x0)
        nom.set_flat("p", si.p.ravel())
        for j in range(si.yref.shape[0]):
            nom.cost_set(j, "yref", si.yref[j])
        nom.cost_set(si.p.shape[0] - 1, "yref", si.yref_e)
        self.last = si

    def seed_sensitivity(self, sens, hz, theta: np.ndarray):
        """Seeds the replica with the nominal iterate of this tick and writes its parameters.

        Args:
            sens: the sensitivity replica.
            hz: the tick's Horizon (the one load_nominal was given).
            theta: the weights of the nominal solve.
        """
        for f in ("x", "u", "pi", "lam", "sl", "su"):
            sens.set_flat(f, self.nominal.get_flat(f))
        sens.set(0, "lbx", hz.x0)
        sens.set(0, "ubx", hz.x0)
        sens.set_flat("p", sens_params(self.last).ravel())
        sens.set_p_global_and_precompute_dependencies(np.asarray(theta, float))
