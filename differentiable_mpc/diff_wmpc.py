import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
from casadi import MX, Function, vertcat, sin, atan2
from types import SimpleNamespace


# ─────────────────────────────────────────────
# Parameter dicts
# ─────────────────────────────────────────────
mpc_params_dict = {
    "Tf": 1.6,
    "N": 45,
    "s0": 0.0,
    "kapparef": 0.0,
    "vref": 10.0,
    "Q":      [22.5, 1.0, 2.5, 2.0, 2.0],
    # "Q":      [2.5, 1.0, 2.1, 2.0, 2.0],
    "Q_beta": [1.0],
    "R":      [8.5],
    "unscale": 20.0,
    "cost_type":   "NONLINEAR_LS",
    "cost_type_e": "NONLINEAR_LS",
    "z_low": 1e-3, "z_up": 1e-3,
    "Z_low": 0.1,  "Z_up": 0.1,
    "qp_solver":             "FULL_CONDENSING_HPIPM",
    "nlp_solver_type":       "SQP_RTI",
    "hessian_approx":        "GAUSS_NEWTON",
    "integrator_type":       "DISCRETE",
    "sim_method_num_stages": 3,
    "sim_method_num_steps":  4,
    "nlp_solver_max_iter":   100,
    "tol": 1e-5,
}

car_params_dict = {
    "L":    2.9718,
    "m":    772.11,
    "C_ar": 145000, #278000,
    "C_af": 90000, #178570,
    "l_f":  1.6785,
    "l_r":  1.2933,
    "I_z":  1200,
}

constraints_dict = {
    "n_min": -0.02,  "n_max": 0.02,
    "delta_min": -0.275, "delta_max": 0.275,
    "psi_min": -0.03,    "psi_max": 0.03,
    "ndot_min": -10.0,   "ndot_max": 10.0,
    "psidot_min": -0.15, "psidot_max": 0.15,
    "delta_dot_min": -0.95, "delta_dot_max": 0.95,
}

Q_BOUNDS = (1e-1, 40.0)
R_BOUNDS = (1e-1, 40.0)

x_0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
u_0 = np.array([0.0])


# ─────────────────────────────────────────────
# Vehicle model
# ─────────────────────────────────────────────
def LateralDynamicLinearTire(car_params_dict, constraints_dict, x_0):
    L   = car_params_dict["L"]
    l_f = car_params_dict["l_f"]
    l_r = car_params_dict["l_r"]
    m   = car_params_dict["m"]
    I_z = car_params_dict["I_z"]

    # Stage parameters (vary per stage)
    v          = MX.sym("v")
    kappa      = MX.sym("kappa")
    phi        = MX.sym("phi")
    C_af_param = MX.sym("C_af_param")
    C_ar_param = MX.sym("C_ar_param")
    x_ref      = MX.sym("x_ref", 5, 1)
    u_ref      = MX.sym("u_ref", 1, 1)
    p_stage    = vertcat(v, kappa, phi, C_af_param, C_ar_param, x_ref, u_ref)  # dim 11

    # Global parameters (Q/R — tunable, same every stage)
    Q_param      = MX.sym("Q_param",      5, 1)
    R_param      = MX.sym("R_param",      1, 1)
    Q_beta_param = MX.sym("Q_beta_param", 1, 1)
    p_global     = vertcat(Q_param, R_param, Q_beta_param)  # dim 7

    # States
    n      = MX.sym("n")
    ndot   = MX.sym("ndot")
    psi    = MX.sym("psi")
    psidot = MX.sym("psidot")
    delta  = MX.sym("delta")
    x      = vertcat(n, ndot, psi, psidot, delta)

    # Control
    delta_dot = MX.sym("delta_dot")
    u = vertcat(delta_dot)

    # Dynamics
    A = MX.zeros(4, 4)
    A[0, 1] = 1
    A[1, 1] = -((2*C_af_param + 2*C_ar_param) / (m*v))
    A[1, 2] =  (2*C_af_param + 2*C_ar_param) / m
    A[1, 3] = (-2*C_af_param*l_f + 2*C_ar_param*l_r) / (m*v)
    A[2, 3] = 1
    A[3, 1] = -(2*C_af_param*l_f - 2*C_ar_param*l_r) / (I_z*v)
    A[3, 2] =  (2*C_af_param*l_f - 2*C_ar_param*l_r) / I_z
    A[3, 3] = -((2*C_af_param*l_f**2 + 2*C_ar_param*l_r**2) / (I_z*v))

    B_delta = MX.zeros(4, 1)
    B_delta[1] = 2*C_af_param / m
    B_delta[3] = 2*C_af_param*l_f / I_z

    C_psi_des = MX.zeros(4, 1)
    C_psi_des[1] = (-(2*C_af_param*l_f - 2*C_ar_param*l_r) / (m*v) - v)
    C_psi_des[3] = -((2*C_af_param*l_f**2 + 2*C_ar_param*l_r**2) / (I_z*v))

    A_aug      = MX.zeros(5, 5)
    A_aug[0:4, 0:4] = A
    A_aug[0:4, 4]   = B_delta
    B_aug      = MX.zeros(5, 1);  B_aug[4] = 1
    C_aug      = MX.zeros(5, 1);  C_aug[0:4] = C_psi_des

    xdot_expr     = A_aug @ x + B_aug * delta_dot + C_aug * (v * kappa)
    ndot_dot_expr = xdot_expr[1] + 9.81 * sin(phi)

    f_expl = vertcat(ndot, ndot_dot_expr, psidot, xdot_expr[3], delta_dot)
    xdot   = MX.sym("xdot", 5, 1)

    model = SimpleNamespace()
    model.f_impl_expr = xdot - f_expl
    model.f_expl_expr = f_expl
    model.x    = x;  model.xdot = xdot
    model.u    = u;  model.z    = vertcat([])
    model.p        = p_stage
    model.p_global = p_global
    model.name     = "LateralDynamicLinearTire"

    constraint = SimpleNamespace()
    constraint.expr      = vertcat(delta)
    constraint.delta_min = constraints_dict["delta_min"]
    constraint.delta_max = constraints_dict["delta_max"]

    model.delta_min     = constraints_dict["delta_min"]
    model.delta_max     = constraints_dict["delta_max"]
    model.delta_dot_min = constraints_dict["delta_dot_min"]
    model.delta_dot_max = constraints_dict["delta_dot_max"]
    model.x0            = x_0

    return model, constraint, x_ref, u_ref


# ─────────────────────────────────────────────
# Cost expression builder  (shared)
# ─────────────────────────────────────────────
def _build_cost_exprs(model_ac, x_ref, u_ref):
    """Returns (stage_cost_scalar, terminal_cost_scalar) as CasADi MX."""
    nx = model_ac.x.size1()
    nu = model_ac.u.size1()

    Q_sym      = model_ac.p_global[0:5]
    R_sym      = model_ac.p_global[5:6]
    Q_beta_sym = model_ac.p_global[6:7]
    v_sym      = model_ac.p[0]

    beta = atan2(model_ac.x[1], v_sym)

    stage_cost = sum(Q_sym[i] * (model_ac.x[i] - x_ref[i])**2 for i in range(nx)) \
               + R_sym[0]      * (model_ac.u[0] - u_ref[0])**2 \
               + Q_beta_sym[0] * beta**2

    term_cost = sum(3.0 * Q_sym[i] * (model_ac.x[i] - x_ref[i])**2 for i in range(nx))

    return stage_cost, term_cost


def _build_rk4_disc_dyn_expr(model, dt, num_steps):
    f_expl = Function(
        f"{model.name}_f_expl",
        [model.x, model.u, model.p],
        [model.f_expl_expr],
    )

    x = model.x
    u = model.u
    p = model.p
    h = dt / float(num_steps)
    x_next = x

    for _ in range(num_steps):
        k1 = f_expl(x_next, u, p)
        k2 = f_expl(x_next + 0.5 * h * k1, u, p)
        k3 = f_expl(x_next + 0.5 * h * k2, u, p)
        k4 = f_expl(x_next + h * k3, u, p)
        x_next = x_next + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return x_next


# ─────────────────────────────────────────────
# OCP builder
# ─────────────────────────────────────────────
def build_ocp(hessian_approx="GAUSS_NEWTON", sensitivity_solver=False):
    ocp = AcadosOcp()

    model, constraint, x_ref, u_ref = \
        LateralDynamicLinearTire(car_params_dict, constraints_dict, x_0)

    model_ac          = AcadosModel()
    model_ac.x        = model.x
    model_ac.xdot     = model.xdot
    model_ac.u        = model.u
    model_ac.z        = model.z
    model_ac.p        = model.p
    model_ac.p_global = model.p_global
    model_ac.con_h_expr = constraint.expr
    Ts = mpc_params_dict["Tf"] / float(mpc_params_dict["N"])
    model_ac.disc_dyn_expr = _build_rk4_disc_dyn_expr(
        model,
        Ts,
        mpc_params_dict["sim_method_num_steps"],
    )

    model_ac.name = model.name
    ocp.model     = model_ac

    # ── Cost: EXTERNAL for both solvers ────────────────────────────────────
    # EXTERNAL cost is required for with_solution_sens_wrt_params.
    # We use it for the nominal solver too so that p_global weight changes
    # propagate automatically without needing to rebuild W each solve.
    stage_cost, term_cost = _build_cost_exprs(model_ac, x_ref, u_ref)
    ocp.model.cost_expr_ext_cost   = stage_cost
    ocp.model.cost_expr_ext_cost_e = term_cost
    ocp.cost.cost_type   = "EXTERNAL"
    ocp.cost.cost_type_e = "EXTERNAL"

    nx = model.x.size1()
    nu = model.u.size1()
    nh = constraint.expr.size1()
    ns = nh

    ocp.solver_options.N_horizon = mpc_params_dict["N"]

    ocp.cost.zl = mpc_params_dict["z_low"] * np.ones(ns)
    ocp.cost.zu = mpc_params_dict["z_up"]  * np.ones(ns)
    ocp.cost.Zl = mpc_params_dict["Z_low"] * np.ones(ns)
    ocp.cost.Zu = mpc_params_dict["Z_up"]  * np.ones(ns)

    # ── Constraints ────────────────────────────────────────────────────────
    ocp.constraints.lbu   = np.array([model.delta_dot_min])
    ocp.constraints.ubu   = np.array([model.delta_dot_max])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.lh    = np.array([constraint.delta_min])
    ocp.constraints.uh    = np.array([constraint.delta_max])
    ocp.constraints.lsh   = np.zeros(ns)
    ocp.constraints.ush   = np.zeros(ns)
    ocp.constraints.idxsh = np.arange(ns)
    ocp.constraints.x0    = model.x0

    # ── Solver options ─────────────────────────────────────────────────────
    ocp.solver_options.tf                     = mpc_params_dict["Tf"]
    ocp.solver_options.nlp_solver_type        = mpc_params_dict["nlp_solver_type"]
    ocp.solver_options.hessian_approx         = hessian_approx
    ocp.solver_options.sim_method_num_stages  = mpc_params_dict["sim_method_num_stages"]
    ocp.solver_options.sim_method_num_steps   = mpc_params_dict["sim_method_num_steps"]
    ocp.solver_options.nlp_solver_max_iter    = mpc_params_dict["nlp_solver_max_iter"]
    ocp.solver_options.tol                    = mpc_params_dict["tol"]

    ocp.solver_options.integrator_type = mpc_params_dict["integrator_type"]

    if sensitivity_solver:
        # No condensing + sens flag
        ocp.solver_options.qp_solver                  = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.qp_solver_cond_N           = mpc_params_dict["N"]  # no condensing
        ocp.solver_options.with_solution_sens_wrt_params = True
    else:
        ocp.solver_options.qp_solver       = mpc_params_dict["qp_solver"]

    # ── Initial parameter values ───────────────────────────────────────────
    # Stage p: [v, kappa, phi, C_af, C_ar, x_ref(5), u_ref(1)]  dim=11
    ocp.parameter_values = np.hstack([
        mpc_params_dict["vref"],
        mpc_params_dict["kapparef"],
        0.0,
        car_params_dict["C_af"],
        car_params_dict["C_ar"],
        x_0, u_0,
    ])

    # Global p: [Q(5), R(1), Q_beta(1)]  dim=7
    ocp.p_global_values = np.hstack([
        mpc_params_dict["Q"],
        mpc_params_dict["R"],
        mpc_params_dict["Q_beta"],
    ])

    return ocp, constraint, model


# ─────────────────────────────────────────────
# Solver factory
# ─────────────────────────────────────────────
def acados_settings():
    # Nominal solver — GAUSS_NEWTON, DISCRETE RK4, FULL_CONDENSING
    ocp_nom, constraint, model = build_ocp(hessian_approx="GAUSS_NEWTON", sensitivity_solver=False)
    ocp_nom.model.name            = "LateralDynamicLinearTire"
    ocp_nom.code_export_directory = "c_generated_code"
    acados_solver = AcadosOcpSolver(ocp_nom, json_file="acados_ocp.json",
                                    generate=True, build=True)

    # Sensitivity solver — EXACT Hessian, DISCRETE RK4, PARTIAL_CONDENSING (no cond)
    ocp_sens, _, _ = build_ocp(hessian_approx="EXACT", sensitivity_solver=True)
    ocp_sens.model.name            = "LateralDynamicLinearTire_sens"
    ocp_sens.code_export_directory = "c_generated_code_sensitivity"
    ocp_sens.solver_options.qp_solver_ric_alg      = 0
    ocp_sens.solver_options.qp_solver_cond_ric_alg = 0
    sensitivity_solver = AcadosOcpSolver(ocp_sens, json_file="acados_ocp_sensitivity.json",
                                         generate=True, build=True)

    return constraint, model, acados_solver, sensitivity_solver


# ─────────────────────────────────────────────
# Policy network g_phi
# ─────────────────────────────────────────────
class PolicyNetwork(nn.Module):
    def __init__(self, input_dim: int = 6, hidden: int = 128, output_dim: int = 7,
                 log_offset_max: float = 1.5):
        """
        log_offset_max: tanh clamp on the output. The policy can produce
        log_offset ∈ (-log_offset_max, +log_offset_max), so theta lives in
        roughly [θ_base · exp(-log_offset_max),  θ_base · exp(+log_offset_max)].
        Default 1.5 → θ ∈ [0.22 × θ_base, 4.5 × θ_base]. Set to a very large
        number (e.g. 1e3) to effectively disable.
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, output_dim)
        self.act = nn.Softplus()
        self.log_offset_max = float(log_offset_max)

        # Zero-init output layer so g_phi(o_k) ≈ 0 at start → theta ≈ theta_base.
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward_raw(self, x):
        """Pre-clamp output. The L2 reg must act on this, not on forward()'s
        clamped output: past saturation tanh' → 0, so a reg on the clamped
        value has no restoring force exactly where it is needed."""
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x)

    def forward(self, x):
        raw = self.forward_raw(x)
        # Tanh clamp: structural safe-set on the policy output so even with
        # bad gradients the weights cannot run away to ±∞.
        return self.log_offset_max * torch.tanh(raw / self.log_offset_max)


# ─────────────────────────────────────────────
# Default B matrix (hand-designed projection for adapt_ba mode)
# ─────────────────────────────────────────────
def _build_default_B(n_a: int) -> np.ndarray:
    """Hand-designed projection B ∈ R^{7 × n_a} for the B·a parametrization.

    Columns are physically meaningful perturbation axes in log-θ space.
    Each column is unit-L2 normalized so |a|_∞ ≤ 0.5 keeps the per-component
    perturbation in a comparable range to the source policy's log-offset.

      0 — aggressiveness:       scale all Q (and Q_β) together, leave R alone
      1 — lateral vs heading:   shift balance between Q_n and Q_psi
      2 — steering smoothness:  R alone
      3 — δ tracking:           Q_delta alone

    Operators wanting a different projection (e.g. PCA-derived) should pass
    B_init explicitly to DifferentiableMPCTuner.
    """
    cols = [
        np.array([1, 1, 1, 1, 1, 0, 1], dtype=np.float32),   # aggressiveness
        np.array([1, 0, -1, 0, 0, 0, 0], dtype=np.float32),  # lateral vs heading
        np.array([0, 0, 0, 0, 0, 1, 0], dtype=np.float32),   # R alone
        np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.float32),   # Q_delta alone
    ]
    if n_a < 1 or n_a > len(cols):
        raise ValueError(
            f"default B supports 1 ≤ n_a ≤ {len(cols)}; got n_a={n_a}. "
            f"Pass B_init=<np.ndarray of shape (7, n_a)> for larger n_a."
        )
    B = np.stack(cols[:n_a], axis=1)                           # (7, n_a)
    norms = np.linalg.norm(B, axis=0, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return (B / norms).astype(np.float32)


# ─────────────────────────────────────────────
# Differentiable MPC Tuner
# ─────────────────────────────────────────────
class DifferentiableMPCTuner:
    """
    Few-shot adaptation tuner for MPC cost weights Q, R, Q_beta.

    Implements the parametrization from the project's research formulation:

        theta_k(a) = theta_base ⊙ exp(g_phi(o_k) + B · a)

    where:
      - theta_base ∈ R^7 is frozen at construction
      - g_phi : R^10 → R^7 is a small MLP (PolicyNetwork)
      - a ∈ R^{n_a} is the target-domain adaptation vector
      - B ∈ R^{7 × n_a} is a fixed projection (default: identity, n_a=7)

    The four roadmap modes map to three runnable code modes here, plus
    'adapt' (Mode 3) which is reserved for the dSPACE port:

      mode='pretrain' (Mode 1) — train g_phi in the source simulator.
                                  a is held at zero and is NOT trained.
      mode='deploy'   (Modes 2 & 4) — frozen g_phi and frozen a (loaded
                                       from a run dir). No sensitivity
                                       solver, no gradient updates. Used
                                       for both zero-shot evaluation in
                                       the source sim and the eventual
                                       frozen target deployment.
      mode='baseline' — ablation: ignore g_phi entirely, theta = theta_base
                                   every step. Used for the baseline-vs-
                                   pretrained comparison plot.

    Usage (controller side, mode-agnostic):
        theta_k = tuner.get_weights(o_k)
        # solver.set_p_global_and_precompute_dependencies(theta_k); solve()
        tuner.maybe_store_step(x0, o_k, theta_k)
        if tuner.step_in_episode >= tuner.episode_length:
            tuner.end_episode()
    """

    # Loss weights for the surrogate L̂.
    # State-tracking terms (n, psi, psidot) stay quadratic — we always want
    # better tracking. The control-effort term on δ̇ is a TUM-style
    # conditional penalty (P_ω in eq. 5):
    #
    #   P_u(u) = u²                                       if |u| ≤ U_THRESHOLD
    #          = exp(KAPPA_U · (|u| - U_THRESHOLD)) - 1   otherwise
    #
    # On straights (small |u|), the gradient is small → no signal to change R.
    # On curves (|u| above threshold), the gradient grows exponentially →
    # strong signal to raise R (smooth steering). This is what creates
    # context-dependent learning for our lateral-only MPC, where high Q_n
    # tends to drive oscillations that the policy must learn to damp.
    ALPHA_N    = 12.0 #0.08 # 100
    ALPHA_PSI  = 400.0 #150
    ALPHA_R    = 5.0 #0.1 # 50
    ALPHA_U    = 0.4 #8 #0.3
    U_THRESHOLD = 0.15   # rad/s; conditional penalty switches at this |δ̇|
    KAPPA_U     = 1.0    # exp growth rate beyond the threshold

    VALID_MODES = ("pretrain", "adapt_lambda", "adapt_ba", "deploy", "baseline")

    POLICY_FILE     = "g_phi.pt"
    LAMBDA_FILE     = "lambda.pt"
    A_FILE          = "a_vec.pt"
    B_FILE          = "B_matrix.pt"
    THETA_BASE_FILE = "theta_base.npy"
    OBS_NORM_FILE   = "obs_norm.json"

    # Maximum n_a supported by the default hand-designed B. Operators wanting
    # a larger projection should pass B_init explicitly.
    DEFAULT_B_MAX_N_A = 4

    def __init__(
        self,
        acados_solver: AcadosOcpSolver,
        sensitivity_solver: AcadosOcpSolver,
        mpc_params_dict = mpc_params_dict,
        mode: str = "pretrain",
        load_from: str = None,
        lr_policy: float = 1e-3,
        episode_length: int = 200,
        log_offset_reg: float = 1e-2,
        log_offset_max: float = 1.5,
        # λ controls the unified parametrization θ = θ_base ⊙ exp(λ · g_φ(o_k))
        # and plays a different role per mode:
        #   pretrain     — fixed at 1.0; g_φ trains
        #   adapt_lambda — trainable scalar starting at lambda_initial; g_φ frozen
        #   deploy       — fixed at deploy_lambda (operator-set); g_φ frozen
        #   baseline     — fixed at 0.0; g_φ frozen and ignored
        deploy_lambda:  float = 1.0,
        lambda_initial: float = 1.0,
        lr_lambda:      float = 1e-2,
        lambda_min:     float = 0.0,
        lambda_max:     float = 1.5,
        # B·a parametrization — used only by mode='adapt_ba'.
        # θ = θ_base ⊙ exp(g_φ(o_k) + B·a). a ∈ R^{n_a}, B ∈ R^{7 × n_a} fixed.
        # At a=0 this reproduces the source-trained policy (NOT θ_base — that
        # is the cost of the additive form vs the multiplicative λ form).
        n_a:        int = 2,
        a_initial:  float = 0.0,    # scalar broadcast to all n_a components
        lr_a:       float = 8e-3,
        a_min:      float = -0.5,
        a_max:      float = 0.5,
        B_init:     np.ndarray = None,   # (7, n_a); if None uses _build_default_B
        q_bounds: tuple = Q_BOUNDS,
        r_bounds: tuple = R_BOUNDS,
        verbose: bool = True,
        verbose_step: bool = False,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got {mode!r}")

        self.nominal         = acados_solver
        self.sens            = sensitivity_solver
        self.params          = mpc_params_dict
        self.mode            = mode
        self.lr_policy       = lr_policy
        self.lr_lambda       = lr_lambda
        self.episode_length  = episode_length
        self.log_offset_reg  = float(log_offset_reg)
        self.log_offset_max  = float(log_offset_max)
        self.lambda_min      = float(lambda_min)
        self.lambda_max      = float(lambda_max)
        self.n_a             = int(n_a)
        self.a_min           = float(a_min)
        self.a_max           = float(a_max)
        self.q_bounds        = q_bounds
        self.r_bounds        = r_bounds
        self.verbose         = verbose
        self.verbose_step    = verbose_step
        self._solve_count    = 0
        self._episode_count  = 0

        # Frozen anchor (theta_base) + live weights (theta)
        Q_init      = np.array(mpc_params_dict["Q"],      dtype=np.float64)
        R_init      = np.array(mpc_params_dict["R"],      dtype=np.float64)
        Q_beta_init = np.array(mpc_params_dict["Q_beta"], dtype=np.float64)
        theta_init  = np.hstack([Q_init, R_init, Q_beta_init])    # (7,)
        self.theta_base = theta_init.copy()
        self.theta      = theta_init.copy()

        # Input normalization (rough, for training stability). Must cover the
        # deployment velocity range: pretrain curriculum caps span 40–85 mph
        # (≈8–38 m/s with the 0.5–1.0 scale), so mean=23/std=8 keeps the
        # network input within ~±1.9σ instead of +7σ at raceline speeds.
        self.v_mean = 23.0
        self.v_std  = 8.0
        self.k_mean = 0.0
        self.k_std  = 0.05

        # Policy + scalar λ. Both are torch Parameters so requires_grad can be
        # flipped per mode without rebuilding anything.
        self.policy    = PolicyNetwork(log_offset_max=self.log_offset_max)
        self.lambda_t  = torch.nn.Parameter(
            torch.tensor(0.0, dtype=torch.float32), requires_grad=False
        )
        self.optimizer = None   # set per-mode below

        # B·a state. B is a fixed projection (no grad); a_t is a Parameter
        # trained only in adapt_ba (frozen otherwise). For non-ba modes both
        # are kept on the object but inert (a = 0 ⇒ B·a contribution = 0).
        if B_init is not None:
            B_np = np.asarray(B_init, dtype=np.float32)
            if B_np.shape != (7, self.n_a):
                raise ValueError(
                    f"B_init shape {B_np.shape} != expected (7, {self.n_a})"
                )
        else:
            B_np = _build_default_B(self.n_a)
        self.B = torch.from_numpy(B_np)            # (7, n_a), no grad
        self.a_t = torch.nn.Parameter(
            torch.full((self.n_a,), float(a_initial), dtype=torch.float32),
            requires_grad=False,
        )
        # Safety override: when True, get_weights returns θ_base regardless
        # of mode/policy/a. Triggered by the runtime watchdog in adapt_ba.
        # In adapt_lambda the watchdog instead uses λ→0, which already
        # collapses θ to θ_base under the lambda formula.
        self._safety_kill_to_base = False
        # Deploy may auto-switch to the ba parametrization if it finds
        # a_vec.pt + B_matrix.pt in LOAD_FROM (see _load_artifacts).
        self._deploy_use_ba = False

        # Per-step / per-episode state
        self.episode_buffer   = []
        self.step_in_episode  = 0
        self.last_grad_theta  = None    # numpy (7,) when sensitivity ran, else None
        self.current_o_k      = None
        self.current_theta_t  = None
        self._skip_next       = False   # one-shot guard set by skip_next_store_step()
        # Per-step timings (ms). NaN when the corresponding step didn't run.
        self.last_policy_ms   = float("nan")
        self.last_sens_ms     = float("nan")
        # Latest analytic λ-gradient diagnostic (set by maybe_store_step in
        # pretrain/adapt_lambda; NaN otherwise).
        self.last_lambda_grad = float("nan")
        # Latest analytic a-gradient diagnostic (n_a vector; NaN outside
        # adapt_ba).
        self.last_a_grad = np.full(self.n_a, float("nan"), dtype=np.float64)
        # Hard-clip activation rate diagnostic (eq 25 of formal spec).
        # Counts the number of get_weights() calls in which the per-component
        # clip on θ actually changed any value, vs total calls. Should be ~0
        # under bounded-policy assumptions; non-zero rate signals tanh
        # saturation or bounds violation.
        self._clip_activations = 0
        self._clip_calls       = 0

        # Mode-specific freezing, λ initialization, optimizer, checkpoint loading.
        if self.mode == "pretrain":
            for p in self.policy.parameters():
                p.requires_grad_(True)
            self.lambda_t.data.fill_(1.0)
            self.lambda_t.requires_grad_(False)
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr_policy)
            if load_from is not None:
                self._load_artifacts(load_from, require=True)
                if self.verbose:
                    print(f"[Tuner] pretrain mode resuming from {load_from}")

        elif self.mode == "adapt_lambda":
            for p in self.policy.parameters():
                p.requires_grad_(False)
            self.policy.eval()
            if load_from is None:
                raise ValueError("adapt_lambda mode requires load_from=<pretrain run dir>")
            self._load_artifacts(load_from, require=True)
            # λ becomes the only trainable parameter.
            self.lambda_t.data.fill_(float(lambda_initial))
            self.lambda_t.requires_grad_(True)
            self.optimizer = torch.optim.Adam([self.lambda_t], lr=lr_lambda)
            if self.verbose:
                print(f"[Tuner] adapt_lambda mode | source={load_from} "
                      f"λ_initial={lambda_initial} lr_lambda={lr_lambda} "
                      f"bounds=[{lambda_min}, {lambda_max}]")

        elif self.mode == "adapt_ba":
            for p in self.policy.parameters():
                p.requires_grad_(False)
            self.policy.eval()
            if load_from is None:
                raise ValueError("adapt_ba mode requires load_from=<pretrain run dir>")
            self._load_artifacts(load_from, require=True)
            # λ pinned at 1 (informational only — adapt_ba's formula does
            # not use λ: θ = θ_base ⊙ exp(g_φ + B·a)).
            self.lambda_t.data.fill_(1.0)
            self.lambda_t.requires_grad_(False)
            # a becomes the only trainable parameter.
            self.a_t.data.fill_(float(a_initial))
            self.a_t.requires_grad_(True)
            self.optimizer = torch.optim.Adam([self.a_t], lr=lr_a)
            if self.verbose:
                print(f"[Tuner] adapt_ba mode | source={load_from} "
                      f"n_a={self.n_a} a_initial={a_initial} lr_a={lr_a} "
                      f"bounds=[{a_min}, {a_max}]")
                print(f"[Tuner] B matrix (7×{self.n_a}):\n"
                      f"{np.array2string(self.B.numpy(), precision=3, floatmode='fixed')}")

        elif self.mode == "deploy":
            for p in self.policy.parameters():
                p.requires_grad_(False)
            self.policy.eval()
            if load_from is None:
                raise ValueError("deploy mode requires load_from=<run_dir>")
            self._load_artifacts(load_from, require=True)
            self.lambda_t.data.fill_(float(deploy_lambda))
            self.lambda_t.requires_grad_(False)
            # a stays frozen at whatever _load_artifacts loaded (zeros if
            # no a_vec.pt was present in LOAD_FROM).
            self.a_t.requires_grad_(False)
            if self.verbose:
                if self._deploy_use_ba:
                    print(f"[Tuner] deploy mode | source={load_from} "
                          f"parametrization=B·a (loaded a_vec.pt + B_matrix.pt) "
                          f"| a={self.a_t.detach().numpy().tolist()}")
                else:
                    print(f"[Tuner] deploy mode | source={load_from} "
                          f"DEPLOY_LAMBDA={deploy_lambda}")

        elif self.mode == "baseline":
            for p in self.policy.parameters():
                p.requires_grad_(False)
            self.policy.eval()
            self.lambda_t.data.fill_(0.0)
            self.lambda_t.requires_grad_(False)
            if self.verbose:
                print("[Tuner] baseline mode — λ pinned at 0, "
                      "θ = θ_base every step")

        if self.verbose:
            print(f"[Tuner] active θ_base = "
                  f"{np.array2string(self.theta_base, precision=4, floatmode='fixed')} "
                  f"| λ = {float(self.lambda_t.item()):+.4f} (mode={self.mode})")

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _transfer_iterate(src: AcadosOcpSolver, dst: AcadosOcpSolver) -> None:
        dst.set_flat("x",  src.get_flat("x"))
        dst.set_flat("u",  src.get_flat("u"))
        dst.set_flat("pi", src.get_flat("pi"))
        dst.set_flat("p",  src.get_flat("p"))

    # ──────────────────────────────────────────────────────────────────────────
    def _normalize_obs(self, o_k: np.ndarray) -> np.ndarray:
        v_part = (o_k[:5] - self.v_mean) / self.v_std
        k_part = (o_k[5:] - self.k_mean) / self.k_std
        return np.concatenate([v_part, k_part]).astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────────
    def _theta_from_log(self, log_offset_t: torch.Tensor) -> torch.Tensor:
        """Implements eq (4) of the formal spec:
            θ = θ_base ⊙ exp(λ · g_φ(o_k))

        log_offset_t is the policy output g_φ(o_k). λ is self.lambda_t and
        plays a different role per mode (see __init__). Autograd flows through
        whichever of {policy, lambda_t} has requires_grad=True.
        """
        theta_base_t = torch.tensor(self.theta_base, dtype=torch.float32)
        return theta_base_t * torch.exp(self.lambda_t * log_offset_t)

    def _theta_from_log_ba(self, log_offset_t: torch.Tensor) -> torch.Tensor:
        """B·a parametrization (mode='adapt_ba' and deploy_use_ba):
            θ = θ_base ⊙ exp(g_φ(o_k) + B·a)

        log_offset_t is the policy output g_φ(o_k) — typically passed in
        detached at the call site since the policy is frozen in adapt_ba.
        Autograd flows through self.a_t.

        Contrast with the λ form (_theta_from_log): a=0 reproduces the
        source-trained policy θ_base ⊙ exp(g_φ), NOT θ_base. To collapse
        to θ_base safely, use the _safety_kill_to_base override.
        """
        theta_base_t = torch.tensor(self.theta_base, dtype=torch.float32)
        ba_term = self.B @ self.a_t                # (7,)
        return theta_base_t * torch.exp(log_offset_t + ba_term)

    def _clip_inplace(self, theta_np: np.ndarray) -> np.ndarray:
        """Layer-1 hard clip — eq (25) of the formal spec.

        Should never fire under the bounded-policy assumption (tanh-bounded
        g_φ + bounded λ). Activation count exposed via clip_activation_rate
        property; logged as a diagnostic in summary.txt.
        """
        pre = theta_np.copy()
        theta_np[:5] = np.clip(theta_np[:5], *self.q_bounds)
        theta_np[5]  = np.clip(theta_np[5],  *self.r_bounds)
        theta_np[6]  = np.clip(theta_np[6],  *self.q_bounds)
        self._clip_calls += 1
        if not np.allclose(theta_np, pre):
            self._clip_activations += 1
        return theta_np

    @property
    def clip_activation_rate(self) -> float:
        """Fraction of get_weights() calls where _clip_inplace altered θ."""
        return self._clip_activations / max(self._clip_calls, 1)

    def _push_to_params(self, theta_np: np.ndarray) -> None:
        self.theta            = theta_np
        self.params["Q"]      = theta_np[0:5].tolist()
        self.params["R"]      = theta_np[5:6].tolist()
        self.params["Q_beta"] = theta_np[6:7].tolist()

    # ──────────────────────────────────────────────────────────────────────────
    def get_weights(self, o_k: np.ndarray) -> np.ndarray:
        """
        Return numpy theta of shape (7,), float64, ready for ACADOS p_global.

        Two parametrizations:
          λ form    (default):  θ = θ_base ⊙ exp(λ · g_φ(o_k))
          B·a form  (adapt_ba, or deploy with loaded a_vec.pt + B_matrix.pt):
                                θ = θ_base ⊙ exp(g_φ(o_k) + B · a)

        Per-mode role:
          baseline      — λ=0 ⇒ θ=θ_base. Short-circuits the network call.
          pretrain      — λ=1, g_φ trains. Stashes graph for episode replay.
          adapt_lambda  — g_φ frozen, λ trains. Stashes graph for episode replay.
          adapt_ba      — g_φ frozen, a trains. Stashes graph for episode replay.
          deploy        — both frozen; parametrization picked from artifacts.

        Safety: if _safety_kill_to_base is set (by the runtime watchdog in
        adapt_ba), we return θ_base regardless of mode/policy.
        """
        if self.mode == "baseline" or self._safety_kill_to_base:
            self.last_policy_ms = 0.0
            theta_np = self.theta_base.copy()
            self._push_to_params(theta_np)
            self.current_o_k     = None
            self.current_theta_t = None
            return theta_np

        t0 = time.perf_counter()
        o_k_norm = self._normalize_obs(o_k)
        o_tensor = torch.from_numpy(o_k_norm)
        log_offset = self.policy(o_tensor)

        # adapt_ba (training) and deploy-with-loaded-a use the B·a path.
        # In adapt_ba the policy is frozen; detach log_offset so autograd
        # graph attaches to self.a_t only. In deploy nothing requires grad
        # but detaching is still correct (saves graph allocation).
        if self.mode == "adapt_ba" or (self.mode == "deploy" and self._deploy_use_ba):
            theta_t = self._theta_from_log_ba(log_offset.detach())
        else:
            theta_t = self._theta_from_log(log_offset)

        self.current_o_k     = o_tensor
        self.current_theta_t = theta_t

        theta_np = theta_t.detach().numpy().astype(np.float64).copy()
        self._clip_inplace(theta_np)
        self._push_to_params(theta_np)
        self.last_policy_ms = 1e3 * (time.perf_counter() - t0)
        return theta_np

    # ──────────────────────────────────────────────────────────────────────────
    def skip_next_store_step(self) -> None:
        """One-shot: makes the next maybe_store_step a no-op. Used by the
        simulator to drop spurious steps (e.g. CTE-jump at lap wrap)."""
        self._skip_next = True

    def maybe_store_step(self, x0: np.ndarray, o_k: np.ndarray, theta_np: np.ndarray) -> None:
        """
        Computes ρ_k = ∂L̂/∂z* · ∂z*/∂θ — the chain of factors (i)+(ii) in
        eq (9) of the formal spec. The third factor ∂θ/∂{φ,λ} (eq 10 / 18)
        is then composed by autograd in end_episode via the surrogate-
        gradient identity (eq 11–12 for pretrain, eq 19–20 for adapt_lambda).

        Active in pretrain AND adapt_lambda — both modes share this
        sensitivity pipeline. In deploy/baseline: no-op (no sensitivity
        solve, no buffering).
        """
        self.last_grad_theta  = None
        self.last_sens_ms     = float("nan")
        self.last_lambda_grad = float("nan")
        self.last_a_grad      = np.full(self.n_a, float("nan"), dtype=np.float64)
        if self._skip_next:
            self._skip_next = False
            return
        if self.mode not in ("pretrain", "adapt_lambda", "adapt_ba"):
            return

        t0 = time.perf_counter()
        self._solve_count    += 1
        self.step_in_episode += 1

        # 1. Seed sensitivity solver with current nominal iterate
        self._transfer_iterate(self.nominal, self.sens)
        # 2. Match initial-state constraint
        self.sens.set(0, "lbx", x0)
        self.sens.set(0, "ubx", x0)
        # 3. Sync p_global
        self.sens.set_p_global_and_precompute_dependencies(theta_np)
        # 4. Factorise KKT
        self.sens.setup_qp_matrices_and_factorize()

        if self.sens.status not in [0, 2]:
            self.last_sens_ms = 1e3 * (time.perf_counter() - t0)
            if self.verbose_step:
                print(f"[Tuner] sens status={self.sens.status} — buffering None.")
            self.episode_buffer.append(None)
            return

        # 5. State sensitivities at selected prediction stages
        stages = [1, 5, 10]
        stage_weights = {1: 0.2, 5: 1.0, 10: 0.8}
        out = self.sens.eval_solution_sensitivity(
            stages, "p_global",
            return_sens_x=True,
            return_sens_u=False,
        )

        # 6. Multi-stage state-loss gradient
        grad_theta   = np.zeros(7)
        sens_x_norms = []
        for local_idx, stage in enumerate(stages):
            x_i      = self.nominal.get(stage, "x")
            sens_x_i = out["sens_x"][local_idx]
            weight   = stage_weights[stage]

            dL_dx = np.zeros(5)
            dL_dx[0] = 2.0 * weight * self.ALPHA_N   * x_i[0]
            dL_dx[2] = 2.0 * weight * self.ALPHA_PSI * x_i[2]
            dL_dx[3] = 2.0 * weight * self.ALPHA_R   * x_i[3]

            grad_theta += dL_dx @ sens_x_i
            sens_x_norms.append(np.linalg.norm(sens_x_i))

        # 7. Steering-rate gradient from u0 sensitivity (TUM-style conditional).
        # P_u(u) = u² (quadratic regime) below threshold, exp beyond.
        # ∂P_u/∂u = 2u below, κ·sign(u)·exp(κ(|u|-u_th)) above.
        out_u = self.sens.eval_solution_sensitivity(
            [0], "p_global",
            return_sens_x=False,
            return_sens_u=True,
        )
        u0      = self.nominal.get(0, "u")
        sens_u0 = out_u["sens_u"][0]
        u_val   = float(u0[0])
        if abs(u_val) <= self.U_THRESHOLD:
            dP_du = 2.0 * u_val
        else:
            dP_du = (self.KAPPA_U * np.sign(u_val)
                     * np.exp(self.KAPPA_U * (abs(u_val) - self.U_THRESHOLD)))
        dL_du0 = np.array([self.ALPHA_U * dP_du])
        grad_theta += dL_du0 @ sens_u0

        if self.verbose_step:
            dt_ms = 1e3 * (time.perf_counter() - t0)
            print(f"[Tuner diag] solve={self._solve_count} ep_step={self.step_in_episode} | "
                  f"|grad_theta|={np.linalg.norm(grad_theta):.4e} | "
                  f"sens_x_norms={np.round(sens_x_norms,4).tolist()} | "
                  f"|sens_u0|={np.linalg.norm(sens_u0):.4e} | dt={dt_ms:.2f}ms")

        self.last_grad_theta = grad_theta.copy()
        self.last_sens_ms    = 1e3 * (time.perf_counter() - t0)

        # Analytic per-step gradient diagnostics (autograd in end_episode
        # produces the same value through the parametrization — these are
        # just for logging/inspection).
        #   λ form: ∂L̂_k/∂λ = (ρ_k ⊙ θ_k) · g_φ(o_k)
        #   B·a form: ∇_a L̂_k = B^T (ρ_k ⊙ θ_k) ∈ R^{n_a}
        if self.current_o_k is not None:
            with torch.no_grad():
                log_offset_diag = self.policy(self.current_o_k).cpu().numpy()
            self.last_lambda_grad = float(
                np.sum(grad_theta * theta_np * log_offset_diag.astype(np.float64))
            )
            if self.mode == "adapt_ba":
                B_np = self.B.detach().cpu().numpy().astype(np.float64)
                self.last_a_grad = B_np.T @ (grad_theta * theta_np)

        self.episode_buffer.append({
            "o_k":        o_k.copy(),
            "grad_theta": grad_theta.copy(),
            "theta":      theta_np.copy(),
        })

    # ──────────────────────────────────────────────────────────────────────────
    def end_episode(self) -> dict:
        """
        Run one Adam step over the buffered episode (eq 13 for pretrain,
        eq 21 for adapt_lambda). Returns a diagnostics dict (also logged
        into episode_metrics.csv).

        The surrogate-gradient identity (eq 11–12 for φ, eq 20 for λ) lets
        us pass acados' numpy gradient ρ_k back through PyTorch autograd by
        forming  s_k = (θ_pred · ρ_k.detach()).sum()  and differentiating
        with respect to whichever parameter has requires_grad.

        Mode behavior:
          pretrain     — Adam over policy weights (eq 13). Surrogate = data
                         + L2-reg on log_offset (μ R(φ) in eq 8).
          adapt_lambda — Adam over the scalar λ (eq 21). Surrogate is data
                         only (no reg); the λ ∈ [λ_min, λ_max] clamp Π_𝒜
                         acts as the safe-set projection.
          adapt_ba     — Adam over the vector a ∈ R^{n_a}. Surrogate is data
                         only; the per-component a ∈ [a_min, a_max] clamp
                         acts as the safe-set projection (box).
          deploy/baseline — no-op (returns None).
        """
        if self.mode not in ("pretrain", "adapt_lambda", "adapt_ba"):
            return None

        if not self.episode_buffer:
            self.step_in_episode = 0
            return None

        valid = [e for e in self.episode_buffer if e is not None]
        if not valid:
            if self.verbose:
                print("[Tuner] episode had no valid sensitivity entries — skipping update.")
            buffered = len(self.episode_buffer)
            self.episode_buffer.clear()
            self.step_in_episode = 0
            return {
                "episode":        self._episode_count + 1,
                "steps_valid":    0,
                "steps_total":    buffered,
                "surrogate_loss": float("nan"),
                "data_loss":      float("nan"),
                "reg_loss":       float("nan"),
                "mean_grad_norm": float("nan"),
                "theta_mean":     [float("nan")] * 7,
                "theta_ptp":      [float("nan")] * 7,
                "lambda_value":   float(self.lambda_t.item()),
                "lambda_grad":    float("nan"),
                "lambda_clamped": False,
                "a_value":        self.a_t.detach().cpu().numpy().tolist(),
                "a_grad":         [float("nan")] * self.n_a,
                "a_norm":         float(np.linalg.norm(self.a_t.detach().cpu().numpy())),
                "a_grad_norm":    float("nan"),
                "a_clamped":      False,
            }

        is_pretrain = (self.mode == "pretrain")
        is_ba       = (self.mode == "adapt_ba")
        theta_base_t = torch.tensor(self.theta_base, dtype=torch.float32)

        self.optimizer.zero_grad()
        data_loss   = torch.tensor(0.0)
        reg_loss    = torch.tensor(0.0)
        grad_norms  = []
        thetas_seen = []
        for entry in valid:
            o_k_norm   = self._normalize_obs(entry["o_k"])
            o_tensor   = torch.from_numpy(o_k_norm)

            if is_pretrain:
                # Autograd flows through the policy network. Keep the raw
                # pre-tanh output for the reg term — see forward_raw().
                raw_offset = self.policy.forward_raw(o_tensor)
                log_offset = (self.policy.log_offset_max
                              * torch.tanh(raw_offset / self.policy.log_offset_max))
                theta_pred = self._theta_from_log(log_offset)
            elif is_ba:
                # adapt_ba: policy frozen, autograd flows only through a_t.
                # Formula: θ = θ_base ⊙ exp(g_φ + B·a)
                with torch.no_grad():
                    log_offset_const = self.policy(o_tensor)
                theta_pred = theta_base_t * torch.exp(
                    log_offset_const + self.B @ self.a_t
                )
                log_offset = log_offset_const   # unused for reg
            else:
                # adapt_lambda: policy frozen and detached. Autograd flows
                # only through self.lambda_t.
                with torch.no_grad():
                    log_offset_const = self.policy(o_tensor)
                theta_pred = theta_base_t * torch.exp(
                    self.lambda_t * log_offset_const
                )
                log_offset = log_offset_const   # for reg term shape compat (unused)

            grad_theta_t = torch.from_numpy(entry["grad_theta"].astype(np.float32))
            data_loss = data_loss + (theta_pred * grad_theta_t.detach()).sum()

            # L2 reg on the RAW (pre-tanh) log_offset — only meaningful in
            # pretrain (where g_φ is being learned). In adapt_lambda the
            # safe-set clamp on λ replaces this regularization role.
            if is_pretrain and self.log_offset_reg > 0:
                reg_loss = reg_loss + raw_offset.pow(2).sum()

            grad_norms.append(float(np.linalg.norm(entry["grad_theta"])))
            thetas_seen.append(entry["theta"])

        K = float(len(valid))
        data_loss = data_loss / K
        if is_pretrain and self.log_offset_reg > 0:
            reg_loss = self.log_offset_reg * reg_loss / K
        else:
            reg_loss = torch.tensor(0.0)
        total_loss = data_loss + reg_loss
        total_loss.backward()

        # Capture pre-step gradients (for diagnostics) and pre-clamp values.
        lambda_grad = (float(self.lambda_t.grad.item())
                       if (self.lambda_t.grad is not None) else float("nan"))
        a_grad_np = (self.a_t.grad.detach().cpu().numpy().astype(np.float64).copy()
                     if (self.a_t.grad is not None)
                     else np.full(self.n_a, float("nan"), dtype=np.float64))

        a_clamped     = False
        lambda_clamped = False

        if is_pretrain:
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        elif is_ba:
            # adapt_ba: component-wise clip on the a gradient for stability.
            if self.a_t.grad is not None:
                self.a_t.grad.data.clamp_(-1.0, 1.0)
        else:
            # adapt_lambda: also clip the λ gradient for stability before
            # stepping (a single scalar — clip in place).
            if self.lambda_t.grad is not None:
                self.lambda_t.grad.data.clamp_(-1.0, 1.0)

        self.optimizer.step()

        if is_ba:
            # Safe-set projection on a (box [a_min, a_max] per component).
            pre_clamp_a = self.a_t.detach().cpu().numpy().copy()
            self.a_t.data.clamp_(self.a_min, self.a_max)
            a_clamped = bool(
                np.any(pre_clamp_a < self.a_min) or np.any(pre_clamp_a > self.a_max)
            )
        elif not is_pretrain:
            # Safe-set projection on λ.
            pre_clamp = float(self.lambda_t.item())
            self.lambda_t.data.clamp_(self.lambda_min, self.lambda_max)
            lambda_clamped = bool(
                pre_clamp < self.lambda_min or pre_clamp > self.lambda_max
            )

        self._episode_count += 1
        thetas_arr = np.stack(thetas_seen, axis=0)
        a_value_now = self.a_t.detach().cpu().numpy().copy()
        diag = {
            "episode":        self._episode_count,
            "steps_valid":    len(valid),
            "steps_total":    len(self.episode_buffer),
            "surrogate_loss": float(total_loss.item()),
            "data_loss":      float(data_loss.item()),
            "reg_loss":       float(reg_loss.item()) if isinstance(reg_loss, torch.Tensor) else float(reg_loss),
            "mean_grad_norm": float(np.mean(grad_norms)),
            "theta_mean":     thetas_arr.mean(axis=0).tolist(),
            "theta_ptp":      np.ptp(thetas_arr, axis=0).tolist(),
            "lambda_value":   float(self.lambda_t.item()),
            "lambda_grad":    lambda_grad,
            "lambda_clamped": lambda_clamped,
            "a_value":        a_value_now.tolist(),
            "a_grad":         a_grad_np.tolist(),
            "a_norm":         float(np.linalg.norm(a_value_now)),
            "a_grad_norm":    float(np.linalg.norm(a_grad_np))
                                if not np.any(np.isnan(a_grad_np)) else float("nan"),
            "a_clamped":      a_clamped,
        }
        if self.verbose:
            if is_pretrain:
                print(f"[Tuner] pretrain ep={diag['episode']} | "
                      f"steps={diag['steps_valid']}/{diag['steps_total']} | "
                      f"L̂={diag['surrogate_loss']:+.4e} "
                      f"(data={diag['data_loss']:+.3e} reg={diag['reg_loss']:+.3e}) | "
                      f"mean|∇θ|={diag['mean_grad_norm']:.4e} | "
                      f"θ̄={np.round(diag['theta_mean'],4).tolist()} | "
                      f"θ ptp={np.round(diag['theta_ptp'],4).tolist()}")
            elif is_ba:
                a_print     = np.round(diag['a_value'], 4).tolist()
                a_grad_print = np.round(diag['a_grad'],  4).tolist()
                print(f"[Tuner] adapt_ba ep={diag['episode']} | "
                      f"steps={diag['steps_valid']}/{diag['steps_total']} | "
                      f"L̂={diag['surrogate_loss']:+.4e} | "
                      f"∇a={a_grad_print} (|·|={diag['a_grad_norm']:.4e}) | "
                      f"a={a_print}"
                      f"{' (clamped)' if diag['a_clamped'] else ''} | "
                      f"mean|∇θ|={diag['mean_grad_norm']:.4e}")
            else:
                print(f"[Tuner] adapt_lambda ep={diag['episode']} | "
                      f"steps={diag['steps_valid']}/{diag['steps_total']} | "
                      f"L̂={diag['surrogate_loss']:+.4e} | "
                      f"∇λ={diag['lambda_grad']:+.4e} | "
                      f"λ={diag['lambda_value']:+.4f}"
                      f"{' (clamped)' if diag['lambda_clamped'] else ''} | "
                      f"mean|∇θ|={diag['mean_grad_norm']:.4e}")

        self.episode_buffer.clear()
        self.step_in_episode = 0
        return diag

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def classify_kkt_lambda(episode_df, lambda_min: float, lambda_max: float,
                            tol_grad: float = 1e-4, tol_bound: float = 1e-3,
                            tail: int = 5) -> dict:
        """KKT-case classification for adapt_lambda convergence (eq 22a/b/c).

        Inspects the last `tail` episodes' lambda_value and lambda_grad to
        decide which of three cases the optimizer settled into:

          22a: ∇_λ L̂ ≈ 0, λ* ∈ (λ_min, λ_max)         — interior optimum
          22b: ∇_λ L̂ ≥ 0, λ* = λ_min                   — source direction harmful
          22c: ∇_λ L̂ ≤ 0, λ* = λ_max                   — source policy too conservative
          else: not converged

        Returns a dict {case, label, lambda_final, abs_grad_mean, mean_grad,
        n_episodes_used}. Operates on a pandas DataFrame so the caller can
        load episode_metrics.csv after the run.
        """
        if episode_df is None or len(episode_df) == 0:
            return {"case": "no_data", "label": "no episodes recorded",
                    "lambda_final": float("nan"), "abs_grad_mean": float("nan"),
                    "mean_grad": float("nan"), "n_episodes_used": 0}
        n = min(int(tail), len(episode_df))
        recent = episode_df.iloc[-n:]
        lambda_final = float(recent["lambda_value"].iloc[-1])
        abs_grad_mean = float(recent["lambda_grad"].abs().mean())
        mean_grad     = float(recent["lambda_grad"].mean())

        at_lower = lambda_final <= lambda_min + tol_bound
        at_upper = lambda_final >= lambda_max - tol_bound
        interior = (not at_lower) and (not at_upper) and (abs_grad_mean < tol_grad)

        if interior:
            case, label = "22a", "interior optimum"
        elif at_lower and mean_grad > 0:
            case, label = "22b", "lower-bound active (source direction harmful)"
        elif at_upper and mean_grad < 0:
            case, label = "22c", "upper-bound active (source policy too conservative)"
        else:
            case, label = "not_converged", (
                f"not converged after {len(episode_df)} episodes "
                f"(|∇λL̂|≈{abs_grad_mean:.2e})"
            )
        return {
            "case":            case,
            "label":           label,
            "lambda_final":    lambda_final,
            "abs_grad_mean":   abs_grad_mean,
            "mean_grad":       mean_grad,
            "n_episodes_used": n,
        }

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def classify_kkt_a(episode_df, a_min: float, a_max: float,
                       tol_grad: float = 1e-4, tol_bound: float = 1e-3,
                       tail: int = 5) -> dict:
        """Multi-dim KKT-case classification for adapt_ba convergence.

        Reads `a_value` (list per row) and `a_grad` (list per row) over the
        last `tail` episodes. Cases:

          interior       : ||∇_a L̂|| ≈ 0 and every component strictly inside
                           [a_min + tol_bound, a_max - tol_bound]
          boundary_active: ≥1 component sits on a wall and its gradient
                           pushes into the wall
                           (at a_min and grad_i > 0, or at a_max and grad_i < 0)
          not_converged  : otherwise

        Returns a dict with case, label, a_final (list), grad_norm,
        per_component (list of "interior"/"at_lower"/"at_upper" per i),
        n_episodes_used.
        """
        if episode_df is None or len(episode_df) == 0:
            return {"case": "no_data", "label": "no episodes recorded",
                    "a_final": [], "grad_norm": float("nan"),
                    "per_component": [], "n_episodes_used": 0}
        if "a_value" not in episode_df.columns or "a_grad" not in episode_df.columns:
            return {"case": "no_data",
                    "label": "episode_df missing a_value/a_grad columns",
                    "a_final": [], "grad_norm": float("nan"),
                    "per_component": [], "n_episodes_used": 0}

        def _parse_listlike(x):
            # CSV serialization may give us a Python list (when called in-
            # process with the diag dict) or a string repr (when loaded
            # from disk). Handle both.
            if isinstance(x, str):
                import ast
                try:
                    return list(ast.literal_eval(x))
                except Exception:
                    return []
            try:
                return list(x)
            except Exception:
                return []

        n = min(int(tail), len(episode_df))
        recent      = episode_df.iloc[-n:]
        a_last      = _parse_listlike(recent["a_value"].iloc[-1])
        a_grad_last = _parse_listlike(recent["a_grad"].iloc[-1])
        if not a_last or not a_grad_last or len(a_last) != len(a_grad_last):
            return {"case": "no_data", "label": "could not parse a_value/a_grad",
                    "a_final": a_last, "grad_norm": float("nan"),
                    "per_component": [], "n_episodes_used": n}
        a_arr      = np.asarray(a_last,      dtype=np.float64)
        a_grad_arr = np.asarray(a_grad_last, dtype=np.float64)

        per_comp = []
        any_active_wall = False
        for i, (ai, gi) in enumerate(zip(a_arr, a_grad_arr)):
            at_lower = ai <= a_min + tol_bound
            at_upper = ai >= a_max - tol_bound
            if at_lower:
                per_comp.append("at_lower")
                if not np.isnan(gi) and gi > 0:
                    any_active_wall = True
            elif at_upper:
                per_comp.append("at_upper")
                if not np.isnan(gi) and gi < 0:
                    any_active_wall = True
            else:
                per_comp.append("interior")

        grad_norm = float(np.linalg.norm(a_grad_arr[~np.isnan(a_grad_arr)])) \
                    if not np.all(np.isnan(a_grad_arr)) else float("nan")
        all_interior = all(c == "interior" for c in per_comp)

        if all_interior and not np.isnan(grad_norm) and grad_norm < tol_grad:
            case, label = "interior", "interior optimum"
        elif any_active_wall:
            case, label = "boundary_active", (
                f"boundary active (per-component: {per_comp})"
            )
        else:
            case, label = "not_converged", (
                f"not converged after {len(episode_df)} episodes "
                f"(||∇_a L̂||≈{grad_norm:.2e})"
            )

        return {
            "case":            case,
            "label":           label,
            "a_final":         a_arr.tolist(),
            "grad_norm":       grad_norm,
            "per_component":   per_comp,
            "n_episodes_used": n,
        }

    # ──────────────────────────────────────────────────────────────────────────
    def save_artifacts(self, run_dir: str) -> None:
        """
        Persist artifacts to a directory:
          g_phi.pt       — policy network weights
          theta_base.npy — frozen anchor
          lambda.pt      — current λ value (mostly useful in adapt_lambda; in
                           pretrain it's just 1.0; in deploy it's whatever the
                           operator set; in baseline it's 0.0)
          a_vec.pt       — current a vector (n_a,) — meaningful in adapt_ba;
                           saved in every mode for symmetry (zeros elsewhere)
          B_matrix.pt    — fixed projection (7, n_a) — saved so deploy can
                           reuse it and so the operator can audit B

        Safe to call mid-run for incremental checkpoints. In pretrain and
        adapt_ba we save after each end_episode and once at end of run.
        """
        os.makedirs(run_dir, exist_ok=True)
        torch.save(self.policy.state_dict(), os.path.join(run_dir, self.POLICY_FILE))
        torch.save(self.lambda_t.detach().cpu(),
                   os.path.join(run_dir, self.LAMBDA_FILE))
        torch.save(self.a_t.detach().cpu(),
                   os.path.join(run_dir, self.A_FILE))
        torch.save(self.B.detach().cpu(),
                   os.path.join(run_dir, self.B_FILE))
        np.save(os.path.join(run_dir, self.THETA_BASE_FILE), self.theta_base)
        # Observation-normalization constants travel with the checkpoint —
        # a policy evaluated under different normalization than it was
        # trained with produces silently wrong outputs.
        with open(os.path.join(run_dir, self.OBS_NORM_FILE), "w") as f:
            json.dump({"v_mean": self.v_mean, "v_std": self.v_std,
                       "k_mean": self.k_mean, "k_std": self.k_std}, f)

    def _load_artifacts(self, run_dir: str, require: bool) -> None:
        """
        Load g_phi.pt and theta_base.npy from a run dir. lambda.pt is loaded
        only in resume scenarios (currently: adapt_lambda mode resuming from
        a previous adapt_lambda run). In other modes, λ is set explicitly by
        the simulator's CONFIG (DEPLOY_LAMBDA, LAMBDA_INITIAL, etc.) and the
        on-disk lambda.pt is informational only — printed for the operator
        but not loaded into the live tensor.

        a_vec.pt + B_matrix.pt: optional. If BOTH are present:
          - adapt_ba (resume): pre-load a and B (a_initial in __init__ will
            then overwrite if the operator wants a fresh start; resume is the
            caller's call).
          - deploy: auto-switch parametrization to B·a by setting
            self._deploy_use_ba = True and using the loaded (a, B).
          - other modes: informational only.
        Missing → backward compatible: old runs keep working unchanged.

        Old runs may have an `a.pt` file from the previous parametrization;
        it is silently ignored.
        """
        policy_path = os.path.join(run_dir, self.POLICY_FILE)
        base_path   = os.path.join(run_dir, self.THETA_BASE_FILE)
        for p in (policy_path, base_path):
            if not os.path.exists(p):
                if require:
                    raise FileNotFoundError(f"missing artifact: {p}")
                return

        self.policy.load_state_dict(torch.load(policy_path))

        # Restore the obs-normalization the checkpoint was trained with.
        # Checkpoints predating obs_norm.json were all trained with the
        # original hardcoded constants — fall back to those, not to the
        # class defaults (which may have moved since).
        norm_path = os.path.join(run_dir, self.OBS_NORM_FILE)
        if os.path.exists(norm_path):
            with open(norm_path) as f:
                norm = json.load(f)
            self.v_mean = float(norm["v_mean"])
            self.v_std  = float(norm["v_std"])
            self.k_mean = float(norm["k_mean"])
            self.k_std  = float(norm["k_std"])
        else:
            self.v_mean, self.v_std = 10.0, 3.0
            self.k_mean, self.k_std = 0.0, 0.05
            if self.verbose:
                print(f"[Tuner] no {self.OBS_NORM_FILE} in {run_dir} — "
                      f"using legacy obs-norm (v: 10/3, k: 0/0.05).")

        # Inform the operator about the saved λ if it exists, but don't apply
        # it here — the simulator's CONFIG controls the live λ.
        lambda_path = os.path.join(run_dir, self.LAMBDA_FILE)
        if os.path.exists(lambda_path):
            try:
                saved_lambda = float(torch.load(lambda_path).item())
                if self.verbose:
                    print(f"[Tuner] {self.LAMBDA_FILE} on disk: λ_saved={saved_lambda:+.4f}"
                          f" (informational; live λ set by mode/CONFIG)")
            except Exception as exc:
                if self.verbose:
                    print(f"[Tuner] could not read {lambda_path}: {exc}")

        # ── a_vec.pt + B_matrix.pt (optional) ──────────────────────────────
        # Only deploy mode adopts the on-disk pair as the live (a, B); other
        # modes use the operator's CONFIG (n_a, B_init, a_initial). The
        # informational print still happens so the operator sees what's on
        # disk.
        a_path = os.path.join(run_dir, self.A_FILE)
        B_path = os.path.join(run_dir, self.B_FILE)
        a_present = os.path.exists(a_path)
        B_present = os.path.exists(B_path)
        if a_present and B_present:
            try:
                a_loaded = torch.load(a_path)
                B_loaded = torch.load(B_path)
                if a_loaded.ndim != 1 or B_loaded.ndim != 2 or B_loaded.shape[0] != 7:
                    raise ValueError(
                        f"unexpected artifact shapes: a={tuple(a_loaded.shape)}, "
                        f"B={tuple(B_loaded.shape)}"
                    )
                loaded_n_a = int(a_loaded.shape[0])
                if B_loaded.shape[1] != loaded_n_a:
                    raise ValueError(
                        f"a and B disagree on n_a: a has {loaded_n_a}, "
                        f"B has {B_loaded.shape[1]}"
                    )
                if self.mode == "deploy":
                    # Adopt as live state and switch deploy parametrization.
                    self.n_a = loaded_n_a
                    self.a_t = torch.nn.Parameter(
                        a_loaded.detach().to(torch.float32).clone(),
                        requires_grad=False,
                    )
                    self.B = B_loaded.detach().to(torch.float32).clone()
                    self.last_a_grad = np.full(self.n_a, float("nan"), dtype=np.float64)
                    self._deploy_use_ba = True
                    if self.verbose:
                        print(f"[Tuner] deploy loaded {self.A_FILE} + {self.B_FILE} "
                              f"(n_a={self.n_a}); "
                              f"a={self.a_t.detach().numpy().tolist()} "
                              f"→ deploy will use B·a parametrization")
                else:
                    if self.verbose:
                        print(f"[Tuner] {self.A_FILE} + {self.B_FILE} on disk "
                              f"(n_a_loaded={loaded_n_a}, a_loaded="
                              f"{a_loaded.detach().numpy().tolist()}); "
                              f"informational only — live (a, B) come from CONFIG.")
            except Exception as exc:
                if self.verbose:
                    print(f"[Tuner] could not load a_vec.pt/B_matrix.pt: {exc}")
        elif a_present ^ B_present:
            # Only one of the pair present — ambiguous; warn and ignore both.
            if self.verbose:
                missing = self.B_FILE if a_present else self.A_FILE
                print(f"[Tuner] WARNING: {missing} missing alongside the other "
                      f"B·a artifact — ignoring both.")

        loaded_base = np.load(base_path)
        if loaded_base.shape != self.theta_base.shape:
            raise ValueError(f"loaded theta_base shape {loaded_base.shape} "
                             f"!= expected {self.theta_base.shape}")
        # Mode-dependent θ_base semantics (unchanged from previous design).
        dict_base = self.theta_base
        if not np.allclose(loaded_base, dict_base, rtol=1e-6, atol=1e-9):
            if self.mode in ("deploy", "adapt_lambda"):
                print(f"[Tuner] WARNING: loaded theta_base differs from dict.")
                print(f"        loaded: {np.array2string(loaded_base, precision=4)}")
                print(f"        dict:   {np.array2string(dict_base,   precision=4)}")
                print(f"        {self.mode} mode → using LOADED (paired with policy).")
                self.theta_base = loaded_base.astype(np.float64).copy()
            else:  # pretrain
                print(f"[Tuner] WARNING: loaded theta_base differs from dict.")
                print(f"        loaded: {np.array2string(loaded_base, precision=4)}")
                print(f"        dict:   {np.array2string(dict_base,   precision=4)}")
                print(f"        pretrain mode → using DICT. The loaded g_phi was")
                print(f"        trained relative to a different anchor, so its")
                print(f"        outputs will be miscalibrated. Consider starting")
                print(f"        fresh (LOAD_FROM=None).")
        else:
            self.theta_base = loaded_base.astype(np.float64).copy()


# ─────────────────────────────────────────────
# Module-level solver singletons
# ─────────────────────────────────────────────
# The tuner is NOT auto-constructed here. Each simulator builds its own
# DifferentiableMPCTuner with the right mode and assigns it to
# `diff_wmpc.tuner` before the controller's first call.
constraint, model, acados_solver, sensitivity_solver = acados_settings()
tuner: "DifferentiableMPCTuner | None" = None