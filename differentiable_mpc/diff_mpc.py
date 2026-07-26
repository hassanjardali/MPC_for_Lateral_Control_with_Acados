import time
import numpy as np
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
    "Q":      [0.05, 1.0, 0.1, 2.0, 2.0],
    "Q_beta": [1.0],
    "R":      [10.1],
    "Qe":     [0.05, 1.0, 0.1, 2.0, 2.0],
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

Q_BOUNDS = (1e-3, 10.0)
R_BOUNDS = (1e-3, 50.0)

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
# Differentiable MPC Tuner
# ─────────────────────────────────────────────
class DifferentiableMPCTuner:
    """
    Gradient-based online tuner for MPC cost weights Q, R, Q_beta.

    Gradient derivation
    -------------------
    Loss at each step:
        L = alpha_n     * x1[0]^2   (lateral deviation)
          + alpha_psi   * x1[2]^2   (heading error)
          + alpha_r     * x1[3]^2   (yaw rate error)
          + alpha_delta * x1[4]^2   (steering angle)
          + alpha_u     * u0[0]^2   (steering rate)

    Chain rule (forward sensitivity):
        dL/dθ = dL/dx1 @ (dx1/dθ) + dL/du0 @ (du0/dθ)

    where θ = [Q(5), R(1), Q_beta(1)] = p_global.

    Both dx1/dθ and du0/dθ are computed by eval_solution_sensitivity()
    immediately after each nominal solve — so the sensitivity always
    matches the iterate that produced it (Issue 1 fix).

    Log-weights are used for stability (Issue 7 fix):
        θ_i = exp(η_i)
        dL/dη_i = dL/dθ_i * θ_i

    Usage
    -----
        # after every successful nominal solve:
        tuner.update(x0)
    """

    # Loss weights — tune these to express what you care about
    ALPHA_N     = 1.0    # not sensitive at stage 1 — keep 0
    ALPHA_PSI   = 1.0    # not sensitive at stage 1 — keep 0
    ALPHA_R     = 1.0    # not sensitive at stage 1 — keep 0
    ALPHA_DELTA = 1.0    # x1[4] = delta — directly sensitive ✓
    ALPHA_U     = 1.0    # u0    = delta_dot — directly sensitive ✓

    def __init__(
        self,
        acados_solver: AcadosOcpSolver,
        sensitivity_solver: AcadosOcpSolver,
        mpc_params_dict = mpc_params_dict,
        update_every: int = 1,          # update every solve (Option A)
        lr: float = 1e-3,
        q_bounds: tuple = Q_BOUNDS,
        r_bounds: tuple = R_BOUNDS,
        verbose: bool = True,
    ):
        self.nominal      = acados_solver
        self.sens         = sensitivity_solver
        self.params       = mpc_params_dict
        self.update_every = update_every
        self.lr           = lr
        self.q_bounds     = q_bounds
        self.r_bounds     = r_bounds
        self.verbose      = verbose
        self._solve_count = 0

        # Initialise log-weights from current dict values
        Q_init      = np.array(mpc_params_dict["Q"],      dtype=float)
        R_init      = np.array(mpc_params_dict["R"],      dtype=float)
        Q_beta_init = np.array(mpc_params_dict["Q_beta"], dtype=float)
        theta_init  = np.hstack([Q_init, R_init, Q_beta_init])   # (7,)
        self.eta    = np.log(theta_init)   # log-weights — what we actually update
        self.theta  = theta_init.copy()    # exp(eta) — the actual weights

    # ──────────────────────────────────────────────────────────────────────────
    def update(self, x0: np.ndarray) -> None:
        """
        Call once per MPC solve, immediately after a successful nominal solve().
        Sensitivity is computed against the current nominal iterate — no buffering.
        """
        self._solve_count += 1
        if self._solve_count % self.update_every != 0:
            return
        self._gradient_step(x0)

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _transfer_iterate(src: AcadosOcpSolver, dst: AcadosOcpSolver) -> None:
        """
        Bulk-copy x, u, pi, p from nominal to sensitivity solver.
        Slack/dual fields (sl, su, lam) are skipped — they differ in size
        between ERK+soft-constraints nominal and DISCRETE sensitivity solver.
        """
        dst.set_flat("x",  src.get_flat("x"))
        dst.set_flat("u",  src.get_flat("u"))
        dst.set_flat("pi", src.get_flat("pi"))
        dst.set_flat("p",  src.get_flat("p"))   # stage params must match

    # ──────────────────────────────────────────────────────────────────────────
    def _gradient_step(self, x0: np.ndarray) -> None:
        t0 = time.perf_counter()

        # 1. Seed sensitivity solver with CURRENT nominal iterate
        self._transfer_iterate(self.nominal, self.sens)

        # 2. Match the sensitivity solver's initial-state constraint to nominal
        self.sens.set(0, "lbx", x0)
        self.sens.set(0, "ubx", x0)

        # 3. Sync p_global to sensitivity solver
        self.sens.set_p_global_and_precompute_dependencies(self.theta)

        # 4. Factorise KKT at current operating point
        self.sens.setup_qp_matrices_and_factorize()

        if self.sens.status not in [0, 2]:
            if self.verbose:
                print(f"[Tuner] sens status={self.sens.status} — skipping update.")
            return

        # 5. Compute state sensitivities at selected prediction stages.
        stages = [1, 5, 10]
        stage_weights = {
            1: 0.2,
            5: 1.0,
            10: 0.8,
        }
        out = self.sens.eval_solution_sensitivity(
            stages, "p_global",
            return_sens_x=True,
            return_sens_u=False,
        )

        # 6. Accumulate multi-stage state loss gradient.
        grad_theta = np.zeros(7)
        x_stages = []
        sens_x_norms = []

        for local_idx, stage in enumerate(stages):
            x_i = self.nominal.get(stage, "x")
            sens_x_i = out["sens_x"][local_idx]
            weight = stage_weights[stage]

            dL_dx = np.zeros(5)
            dL_dx[0] = 2.0 * weight * self.ALPHA_N   * x_i[0]   # n
            dL_dx[2] = 2.0 * weight * self.ALPHA_PSI * x_i[2]   # psi
            dL_dx[3] = 2.0 * weight * self.ALPHA_R   * x_i[3]   # psidot

            grad_theta += dL_dx @ sens_x_i
            x_stages.append(x_i)
            sens_x_norms.append(np.linalg.norm(sens_x_i))

        # 7. Add steering-rate loss gradient from u0 sensitivity.
        out_u = self.sens.eval_solution_sensitivity(
            [0], "p_global",
            return_sens_x=False,
            return_sens_u=True,
        )

        u0 = self.nominal.get(0, "u")   # (1,)
        sens_u0 = out_u["sens_u"][0]    # (nu=1, np_global=7)  du0/dθ

        dL_du0 = np.array([2.0 * self.ALPHA_U * u0[0]])
        grad_theta += dL_du0 @ sens_u0   # (7,)

        # 8. Convert to log-weight gradient: dL/dη_i = dL/dθ_i * θ_i
        grad_eta    = grad_theta * self.theta   # (7,)

        if self.verbose:
            print(f"[Tuner diag] solve={self._solve_count} | "
                  f"x_stages={[np.round(x_i,6).tolist() for x_i in x_stages]} | "
                  f"grad_theta={np.round(grad_theta,8).tolist()} | "
                  f"sens_x norms={np.round(sens_x_norms,6).tolist()} | "
                  f"sens_u0 norm={np.linalg.norm(sens_u0):.6f}")

        # 9. Gradient descent on log-weights
        self.eta   -= self.lr * grad_eta

        # 10. Recover actual weights and apply bounds
        theta_new   = np.exp(self.eta)
        theta_new[:5] = np.clip(theta_new[:5], *self.q_bounds)   # Q
        theta_new[5]  = np.clip(theta_new[5],  *self.r_bounds)   # R
        theta_new[6]  = np.clip(theta_new[6],  *self.q_bounds)   # Q_beta
        # Re-sync eta after clipping to avoid drift
        self.eta    = np.log(theta_new)
        self.theta  = theta_new

        # 11. Write back to param dict (controller reads Q/R from here)
        self.params["Q"]      = theta_new[0:5].tolist()
        self.params["R"]      = theta_new[5:6].tolist()
        self.params["Q_beta"] = theta_new[6:7].tolist()

        # 12. Push updated p_global to both solvers
        self.nominal.set_p_global_and_precompute_dependencies(theta_new)
        self.sens.set_p_global_and_precompute_dependencies(theta_new)

        if self.verbose:
            dt_ms = 1e3 * (time.perf_counter() - t0)
            print(f"[Tuner] solve={self._solve_count} | "
                  f"Q={np.round(theta_new[:5],4).tolist()} | "
                  f"R={float(theta_new[5]):.4f} | "
                  f"Q_beta={float(theta_new[6]):.4f} | "
                  f"dt={dt_ms:.2f}ms")


# ─────────────────────────────────────────────
# Initialise
# ─────────────────────────────────────────────
constraint, model, acados_solver, sensitivity_solver = acados_settings()

tuner = DifferentiableMPCTuner(
    acados_solver=acados_solver,
    sensitivity_solver=sensitivity_solver,
    update_every=1,
    lr=0.1, #1e-3,
    verbose=True,
)