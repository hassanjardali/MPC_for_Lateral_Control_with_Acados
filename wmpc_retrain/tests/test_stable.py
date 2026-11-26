"""wmpc_retrain/tests/test_stable.py -- the stable lateral MPC in the trainer against the controller on the car.

Run: cd ~/repos/MPC_for_Lateral_Control_with_Acados && python3 -m pytest -q -p no:anyio wmpc_retrain/tests/test_stable.py

What is pinned, and why each is a specification rather than a recording:
  * the trainer's nominal solver IS the stack's stable solver: generated from the same generate_mpc.py, its C sources
    equal the stack's c_generated_code file for file (the Makefile differs only in its include paths);
  * the sensitivity replica describes the same problem: at a solved tick its cost equals the production NLS cost,
    and its discrete dynamics reproduce the production ERK integrator on the production solution (both to rounding);
  * the gradient the tuner uses is the gradient of the controller: replica sensitivities of u0 and of a predicted
    state with respect to the weights match central finite differences of the production RTI step;
  * the stage inputs follow lateral_mpc_controller.cpp: the weights on every stage, delta_ref in p[16] AND yref[4],
    delta_ref = the integrated command when the steering feedforward is off, the tyre schedule's secant stiffness;
  * the base weights are the W1 tuned set of the framework config;
  * an exported policy around W1 reproduces the trainer's weights through policy_network.cpp (W1's Q_n = 81 lies
    above the weighted MPC's clip of 40, so the export must write bounds that never bind).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wmpc_retrain import stable
from wmpc_retrain.policy import PolicyNet, ARM_MASKS
from wmpc_retrain.tuner import TrainCfg

pre = stable.import_preproc()
CPRM = pre.ControllerParams.from_yaml(str(stable.STABLE_YAML))
SP = stable.StableParams.from_yaml(str(stable.STABLE_YAML))
NOM, SENS, _ = stable.solvers()
CTRL = stable.StableController(NOM, pre, CPRM, SP)
THETA = np.array(SP.theta_yaml)
ITER = ("x", "u", "pi", "lam", "sl", "su")


def circle_tick(R=120.0, v=37.0, n_off=0.3, psi_off=0.01, delta=0.02, extra_yaw_rate=0.0):
    """One controller tick on a left circle: the car 0.3 m left of its path, heading 0.01 rad left of it."""
    n, ds = 200, 0.5
    th = np.arange(n) * 2 * np.arcsin(ds / (2 * R))
    path = pre.LocalPath(R * np.sin(th), R * (1 - np.cos(th)) - n_off, th - psi_off, np.full(n, v + 1.0))
    return pre.build_horizon(path, pre.VehicleState(v, 0.0, v / R + extra_yaw_rate), delta, 1.0 / R, CPRM)


def snapshot(s):
    return {f: s.get_flat(f) for f in ITER}


def restore(s, it):
    for f, v in it.items():
        s.set_flat(f, v)


def test_base_weights_are_w1():
    """theta_base is the W1 tuned set the framework config carries (Q 81, 1, 2.5, 2, 2; R 5.5; Q_beta 1), and the
    controller constants are that config's (no steering feedforward, no v_y, tyre schedule on)."""
    assert SP.theta_yaml == (81.0, 1.0, 2.5, 2.0, 2.0, 5.5, 1.0)
    assert not CPRM.use_steering_feedforward and not CPRM.use_vy and SP.tyre_schedule_enable


def test_nominal_is_the_stack_solver():
    """Every generated C source of the trainer's nominal solver equals the stack's c_generated_code (the file the
    controller compiles); the Makefile differs only in its -I include paths."""
    stack = stable.MPC_DIR / "c_generated_code"
    if not stack.exists():
        pytest.skip("the stack checkout has no generated stable solver")
    mine = Path(NOM.acados_ocp.code_export_directory)
    srcs = sorted(p.relative_to(stack) for p in stack.rglob("*") if p.suffix in (".c", ".h") and p.is_file())
    assert srcs, "no sources in the stack tree"
    for rel in srcs:
        assert (mine / rel).read_bytes() == (stack / rel).read_bytes(), rel
    a = [l for l in (stack / "Makefile").read_text().splitlines() if "-I" not in l]
    b = [l for l in (mine / "Makefile").read_text().splitlines() if "-I" not in l]
    assert a == b


def test_replica_cost_equals_production():
    """At a solved tick the replica's EXTERNAL cost, 1/2 sum W (y - yref)^2, equals the production NLS cost."""
    hz = circle_tick()
    CTRL.load_nominal(hz, THETA)
    assert NOM.solve() == 0
    CTRL.seed_sensitivity(SENS, hz, THETA)
    c0, c1 = NOM.get_cost(), SENS.get_cost()
    assert c1 == pytest.approx(c0, rel=1e-12)


def test_replica_dynamics_equal_the_erk_integrator():
    """The model is linear in (x, u), so the production RTI solution satisfies x_{k+1} = F(x_k, u_k) of its ERK
    integrator; the replica's discrete map (Kutta RK3, 4 steps) must reproduce every step to rounding."""
    from casadi import Function
    hz = circle_tick()
    CTRL.load_nominal(hz, THETA)
    assert NOM.solve() == 0
    m = stable.build_sensitivity_ocp(stable.load_generator()).model
    F = Function("F", [m.x, m.u, m.p], [m.disc_dyn_expr])
    P = stable.sens_params(CTRL.last)
    N = CPRM.N
    X = [np.asarray(NOM.get(k, "x")) for k in range(N + 1)]
    U = [np.asarray(NOM.get(k, "u")) for k in range(N)]
    res = max(np.abs(np.asarray(F(X[k], U[k], P[k])).ravel() - X[k + 1]).max() for k in range(N))
    assert res < 1e-12


def test_sensitivities_match_finite_differences_of_the_controller():
    """d u0 / d theta and d x_10 / d theta of the replica (seeded with the solved iterate, as the tuner seeds it)
    equal central differences of the production RTI step from the same warm start, within 1e-5 of the largest
    component."""
    hz0 = circle_tick()
    CTRL.load_nominal(hz0, THETA)
    NOM.solve()
    NOM.solve()
    warm = snapshot(NOM)
    hz = circle_tick(extra_yaw_rate=0.01, delta=0.021)

    def step(th):
        restore(NOM, warm)
        CTRL.load_nominal(hz, th)
        assert NOM.solve() == 0
        return float(NOM.get(0, "u")[0]), np.asarray(NOM.get(10, "x"))

    fd_u, fd_x = np.zeros(7), np.zeros((5, 7))
    for i in range(7):
        e = 1e-5 * THETA[i]
        up, xp = step(THETA + e * np.eye(7)[i])
        um, xm = step(THETA - e * np.eye(7)[i])
        fd_u[i], fd_x[:, i] = (up - um) / (2 * e), (xp - xm) / (2 * e)
    step(THETA)
    CTRL.seed_sensitivity(SENS, hz, THETA)
    SENS.setup_qp_matrices_and_factorize()
    assert SENS.status in (0, 2)
    su = np.asarray(SENS.eval_solution_sensitivity([0], "p_global", return_sens_x=False,
                                                   return_sens_u=True)["sens_u"][0]).reshape(-1)
    sx = np.asarray(SENS.eval_solution_sensitivity([10], "p_global", return_sens_x=True,
                                                   return_sens_u=False)["sens_x"][0])
    assert np.abs(su - fd_u).max() <= 1e-5 * np.abs(fd_u).max()
    assert np.abs(sx - fd_x).max() <= 1e-5 * np.abs(fd_x).max()


def test_stage_inputs_follow_the_controller():
    """lateral_mpc_controller.cpp: constant_params copies the weights into every stage; p[16] = delta_ref and
    yref[4] = delta_ref (subtracted twice); with the feedforward off delta_ref is the integrated command x0[4];
    yref[6] is never written (taken as 0); the terminal reference carries delta_ref at stage N."""
    hz = circle_tick(delta=0.031)
    si = stable.stage_inputs(hz, THETA, SP)
    N = CPRM.N
    assert si.p.shape == (N + 1, 18) and si.yref.shape == (N, 7)
    assert np.all(si.p[:, 5:12] == THETA)
    assert np.all(si.p[:, 16] == 0.031) and np.all(si.yref[:, 4] == 0.031) and si.yref_e[4] == 0.031
    assert np.all(si.yref[:, 6] == 0.0) and np.all(si.p[:, 12:16] == 0.0) and np.all(si.p[:, 17] == 0.0)
    assert np.all(si.p[:, 0] == hz.v_pred) and np.all(si.p[:, 1] == hz.kappa_pred)


def test_tyre_schedule_secant_stiffness():
    """Per tyre, the secant of the axle curve F = D sin(C atan(B a)) halved: at no load the initial slope B C D / 2;
    at the force F(a) of a slip a below the peak, F(a) / (2 a)."""
    B, C, D = SP.tyre_mf_front
    assert stable.secant_stiffness_per_side((B, C, D), 0.0, 0.97) == pytest.approx(0.5 * B * C * D)
    a = 0.03
    F = D * math.sin(C * math.atan(B * a))
    assert stable.secant_stiffness_per_side((B, C, D), F, 0.97) == pytest.approx(F / (2 * a), rel=1e-9)
    cf, cr = stable.stage_stiffness(40.0, 1.0 / 150.0, SP)
    L = SP.Lf + SP.Lr
    ay = 40.0 ** 2 / 150.0
    assert cf == pytest.approx(stable.secant_stiffness_per_side(SP.tyre_mf_front, SP.mass * SP.Lr / L * ay, 0.97))
    assert cr == pytest.approx(stable.secant_stiffness_per_side(SP.tyre_mf_rear, SP.mass * SP.Lf / L * ay, 0.97))


def test_export_around_w1_reproduces_the_trainer(tmp_path):
    """A seeded non-trivial policy around W1 exported to policy.bin gives the trainer's weights through
    policy_network.cpp within 1e-5 relative on the 2,000 golden observations; Q_n = 81 e^g passes unclipped."""
    from wmpc_retrain import export as ex
    torch.manual_seed(5)
    net = PolicyNet(ARM_MASKS["full"])
    torch.nn.init.normal_(net.fc3.weight, std=0.2)
    lo, hi = THETA * np.exp(-1.0001), THETA * np.exp(1.0001)
    tc = TrainCfg(theta_lo=lo.tolist(), theta_hi=hi.tolist()).to_dict()
    ck = {"state_dict": net.state_dict(), "lap": 0, "arm": "full", "mask": ARM_MASKS["full"].tolist(),
          "theta_base": THETA.tolist(), "obs_norm": {"mean": [30.0, 0, 0, 0, 0, 0], "std": [10.0] + [0.01] * 5},
          "train_cfg": tc, "controller": "stable", "val_n_rms": None}
    torch.save(ck, tmp_path / "ck.pt")
    rec = ex.export(str(tmp_path / "ck.pt"), str(tmp_path / "out"))
    assert rec["parity_pass"], rec["parity_output"]
    assert rec["clip_bounds"]["q_hi"] > 81.0 * math.e
