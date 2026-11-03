"""wmpc_retrain/tests/test_retrain.py -- the retrain pipeline against its specification.

Run: cd ~/repos/MPC_for_Lateral_Control_with_Acados && python3 -m pytest -q -p no:anyio wmpc_retrain/tests

Each test pins something the trainer must share with the car or with physics, not a recorded output:
  * the controller definition comes from the pinned stack worktree, with the deployed tyre constants;
  * the observation and stage parameters follow the C++ rules (stage indices, the 3-point curvature, the velocity
    index), checked on inputs whose answer is known in closed form;
  * every arm starts at the anchor, masked inputs have no effect, a clipped weight passes no gradient;
  * the plant reduces to the kinematic steering law at low speed;
  * stations and lateral offsets use the planner's and the controller's conventions;
  * an exported policy.bin reproduces the trainer's weights through policy_network.cpp.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from wmpc_retrain import bridge
from wmpc_retrain.plant import PlantParams
from wmpc_retrain.policy import PolicyNet, ARM_MASKS, squash, theta_of
from wmpc_retrain.track import Track, Pose
from wmpc_retrain.tuner import Tuner, TrainCfg, LossCfg
from wmpc_retrain.train import THETA_BASE, RACELINE

HERE = Path(__file__).resolve().parents[1]
gw, pre = bridge.import_stack()
CPRM = pre.ControllerParams.from_yaml(str(bridge.STACK_YAML))


def test_controller_is_the_deployed_one():
    """The OCP and preprocessing are imported from the pinned stack worktree, and the stage tyre stiffness is the
    deployed YAML's (178570 / 278000 N/rad per tyre), not the 90000 / 145000 the old trainer used."""
    assert Path(gw.__file__).parent.resolve() == bridge.MPC_DIR.resolve()
    assert (CPRM.C_af, CPRM.C_ar) == (178570.0, 278000.0)
    assert (CPRM.Tf, CPRM.N) == (1.6, 45)
    assert gw.mpc_params_dict["Tf"] == CPRM.Tf and gw.mpc_params_dict["N"] == CPRM.N


def circle_path(R: float, n: int = 200, ds: float = 0.5):
    """A left-hand circular local path of radius R starting at the ego origin, tangent to x, vertices ds apart in
    chord length (the controller's path arc length is the sum of chords)."""
    th = np.arange(n) * 2.0 * np.arcsin(ds / (2.0 * R))
    return pre.LocalPath(R * np.sin(th), R * (1 - np.cos(th)), th, np.full(n, 30.0))


def test_curvature_of_a_circle_is_one_over_r():
    """Three points on a circle of radius R define curvature 1/R (left positive). With the path vertices spaced by
    the stencil half width (kappa_coef v dt) and the query at a vertex, the three stencil points are vertices, so
    the formula must return 1/R to rounding. (Between vertices the controller interpolates linearly along the chords,
    which lie inside the circle; that reads a few percent high and is the controller's behaviour too.)"""
    v = 30.0
    ds = CPRM.kappa_coef * v * CPRM.dt
    for R in (40.0, 150.0, 900.0):
        p = circle_path(R, n=200, ds=ds)
        s = pre.path_arclength(p)
        q = s[[5, 20, 60]]
        k = pre.path_curvature(p, s, q, v_x=v, prm=CPRM)
        assert np.allclose(k, 1.0 / R, rtol=1e-6)


def test_observation_stages_and_speed():
    """obs[0] = max(v, 6.7); obs[1+i] = kappa_pred at stage (i (N-1)) // 4 = 0, 11, 22, 33, 44."""
    assert list(pre.obs_stage_indices(45)) == [0, 11, 22, 33, 44]
    hz = pre.build_horizon(circle_path(100.0), pre.VehicleState(5.0, 0.0, 0.05), 0.0, 0.0, CPRM)
    assert hz.obs[0] == pytest.approx(6.7)
    assert np.allclose(hz.obs[1:], hz.kappa_pred[[0, 11, 22, 33, 44]])


def test_velocity_preview_index_rule():
    """v_pred[j+1] = velocity[int(s_pred[j] / dt / v)] - (velocity[0] - v), floored at 6.7 (use_velocity_error,
    use_lower_bound_velocity_idx false), the C++ rule including its time-index quirk."""
    p = circle_path(500.0)
    p.velocity = np.linspace(30.0, 40.0, len(p.x))
    v = 28.0
    hz = pre.build_horizon(p, pre.VehicleState(v, 0.0, v / 500.0), 0.0, 0.0, CPRM)
    for j in (0, 10, 30):
        idx = int(hz.s_pred[j] / CPRM.dt / v)
        assert hz.v_pred[j + 1] == pytest.approx(max(p.velocity[idx] - (p.velocity[0] - v), 6.7))


def test_x0_signs():
    """A car left of its path heading left of it: n > 0 and psi > 0 (path point lies to the right, at y < 0)."""
    p = pre.LocalPath(np.linspace(0, 50, 100), np.full(100, -0.4), np.full(100, -0.02), np.full(100, 30.0))
    hz = pre.build_horizon(p, pre.VehicleState(30.0, 0.0, 0.0), 0.0, 0.0, CPRM)
    assert hz.x0[0] == pytest.approx(0.4) and hz.x0[2] == pytest.approx(0.02)


@pytest.mark.parametrize("arm", sorted(ARM_MASKS))
def test_every_arm_starts_at_the_anchor(arm):
    """The output layer starts at zero, so g = 0 and theta = theta_base for any input, in every arm."""
    t = Tuner(PolicyNet(ARM_MASKS[arm]), np.array(THETA_BASE), np.array([30.0] + [0.0] * 5),
              np.array([10.0] + [0.01] * 5), TrainCfg(), LossCfg())
    th, _, g, _ = t.theta(np.array([45.0, 0.01, -0.02, 0.0, 0.005, 0.01]))
    assert np.allclose(g, 0.0) and np.allclose(th, THETA_BASE)


def test_masked_inputs_have_no_effect():
    """The static arm ignores every input; the speed arm ignores the five curvatures."""
    torch.manual_seed(0)
    for arm, vary in (("static", range(6)), ("speed", range(1, 6))):
        net = PolicyNet(ARM_MASKS[arm])
        torch.nn.init.normal_(net.fc3.weight, std=0.3)
        x = torch.randn(6)
        y = net.forward_raw(x)
        for i in vary:
            x2 = x.clone(); x2[i] += 3.0
            assert torch.allclose(net.forward_raw(x2), y)


def test_clipped_weight_passes_no_gradient():
    """theta = clip(theta_base exp(lambda g)): an entry held at the bound has zero derivative (the solver saw the
    bound, not the unclipped value); an interior entry has the analytic derivative theta * lambda * dg/draw."""
    raw = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0], requires_grad=True)   # R = 20.5 e^{tanh 3} > 40
    th = theta_of(squash(raw, 1.0, "tanh"), torch.tensor(THETA_BASE), 1.0)
    th.sum().backward()
    assert th[5].item() == pytest.approx(40.0)
    assert raw.grad[5].item() == 0.0
    assert raw.grad[0].item() == pytest.approx(THETA_BASE[0] * 1.0, rel=1e-6)    # d/draw [2.5 e^{tanh raw}] at 0


def test_plant_is_kinematic_at_low_speed():
    """At walking pace the tyres need no slip: the steady steering is the kinematic L kappa (L = lf + lr), so the
    command in stack units is L kappa / steer_ratio_factor."""
    from wmpc_retrain.calibrate.steady import steady_delta
    prm = PlantParams.from_json(str(HERE / "data/plant_params.json"))
    L = prm.lf + prm.lr
    for k in (0.01, 0.03):
        d = steady_delta(prm, 3.0, k)
        assert d * prm.steer_ratio_factor == pytest.approx(math.atan(L * k), rel=0.03)


def test_planner_stations_and_lateral_sign():
    """Row i of the raceline is planner station i * spacing (closed lap / rows); a car placed 0.5 m left of the
    line projects to +0.5 m and the controller's n (= -y[0] of the local path) is +0.5 m."""
    tr = Track(str(bridge.STACK_DIR / RACELINE))
    for i in (0, 100, 700):
        assert float(tr.planner_s(tr._chord_rows[i])) == pytest.approx(i * tr.spacing, abs=1e-9)
    s = float(tr.chord_s(1000.0))
    pose = tr.pose_at(s, lateral=0.5)
    tr.reset_projection()
    s_p, lat = tr.project(pose.X, pose.Y)
    assert lat == pytest.approx(0.5, abs=1e-3)
    x, y, h, v = tr.local_path(pose, s_p, type("P", (), {"__call__": lambda self, s: np.full_like(s, 30.0)})())
    assert -y[0] == pytest.approx(0.5, abs=1e-3)


def test_export_reproduces_the_trainer(tmp_path):
    """A seeded non-trivial policy exported to policy.bin gives the trainer's weights through policy_network.cpp
    (the code the car runs) within 1e-5 relative on the 2,000 golden observations."""
    from wmpc_retrain import export as ex
    torch.manual_seed(3)
    net = PolicyNet(ARM_MASKS["speed"])
    torch.nn.init.normal_(net.fc3.weight, std=0.2)
    ck = {"state_dict": net.state_dict(), "lap": 0, "arm": "speed", "mask": ARM_MASKS["speed"].tolist(),
          "theta_base": THETA_BASE, "obs_norm": {"mean": [30.0, 0, 0, 0, 0, 0], "std": [10.0] + [0.01] * 5},
          "train_cfg": TrainCfg().to_dict(), "val_n_rms": None}
    torch.save(ck, tmp_path / "ck.pt")
    rec = ex.export(str(tmp_path / "ck.pt"), str(tmp_path / "out"))
    assert rec["parity_pass"], rec["parity_output"]
