#!/usr/bin/env python3
"""Headless demo of the LPV-MPC lateral controller (replication helper, not upstream code).

Runs the upstream 2d_simulator.animate_simulation() in its `plots_only_complete_lap=True`
mode (no animation): kinematic bicycle car, PID longitudinal controller and the acados
LPV-MPC lateral controller, same initial state and gains as 2d_simulator.main(), on
racelines/raceline_PP.csv, until one closed lap is completed (or 200 s simulated).
Reads the velocity / steering / cross-track-error traces back from the upstream figure,
times every acados solve, saves the figure and prints `[demo] RESULT: PASS|FAIL`
(PASS = lap closed, converged to the raceline, mean CTE after convergence < DEMO_MAX_CTE,
< 5 % of acados solves with status != 0).

Env: DEMO_OUT [/out] (lap.png, lap.csv), DEMO_MAX_CTE [0.1] (mean CTE threshold after convergence, m).
"""
import importlib.util
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)

OUT = os.environ.get("DEMO_OUT", "/out")
MAX_MEAN_CTE = float(os.environ.get("DEMO_MAX_CTE", "0.1"))
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location("sim2d", os.path.join(REPO, "2d_simulator.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

captured = {}
plt.show = lambda *a, **k: captured.setdefault("fig", plt.gcf())

DT = 0.01
MAX_TIME = 200.0

raceline = sim.load_raceline("./racelines/raceline_PP.csv")
pts = raceline.to_numpy()
track_len = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
print(f"[demo] raceline_PP.csv: {len(pts)} points, length {track_len:.1f} m, "
      f"target speed {pts[:, 2].min():.1f}-{pts[:, 2].max():.1f} m/s")

# same setup as 2d_simulator.main()
car = sim.CarKinematicModel(x=-69.0, y=35.0, yaw=-2.2, velocity=0.0)
pid = sim.PIDController(kp=15.0, ki=0.1, kd=1.5)
t0 = time.time()
mpc = sim.MPCController()
print(f"[demo] acados OCP generated + compiled in {time.time() - t0:.1f} s "
      f"(N={mpc.N}, Tf={mpc.acados_solver.acados_ocp.solver_options.tf} s, "
      f"{mpc.acados_solver.acados_ocp.solver_options.nlp_solver_type}/"
      f"{mpc.acados_solver.acados_ocp.solver_options.qp_solver})")

solve_times, statuses = [], []
_solve = mpc.acados_solver.solve


def timed_solve():
    ts = time.perf_counter()
    st = _solve()
    solve_times.append(time.perf_counter() - ts)
    statuses.append(st)
    return st


mpc.acados_solver.solve = timed_solve

t0 = time.time()
sim.animate_simulation(car, raceline, pid, mpc, dt=DT, max_time=MAX_TIME,
                       N_pred=mpc.N + 1, plots_only_complete_lap=True)
wall = time.time() - t0

fig = captured.get("fig", plt.gcf())
ax_v, ax_s, ax_c = fig.axes[:3]
t, v = (np.asarray(a) for a in ax_v.lines[0].get_data())
v_tgt = np.asarray(ax_v.lines[1].get_data()[1])
steer = np.asarray(ax_s.lines[0].get_data()[1])
cte = np.asarray(ax_c.lines[0].get_data()[1])
fig.savefig(os.path.join(OUT, "lap.png"), dpi=110)
np.savetxt(os.path.join(OUT, "lap.csv"), np.c_[t, v, v_tgt, steer, cte], delimiter=",",
           header="t,v,v_target,steering,cte", comments="")

lap_time = float(t[-1]) if len(t) else float("nan")
lap_done = len(t) < int(MAX_TIME / DT)
st = np.asarray(statuses)
sol = np.asarray(solve_times) * 1e3
# 2d_simulator.main() starts the car from standstill ~39.8 m away from raceline_PP (nearest point
# idx 1379), so the lap begins with a convergence transient; tracking statistics are computed after
# the convergence time t_conv = first time after which CTE stays < 0.5 m for 1 s.
win = int(1.0 / DT)
below = cte < 0.5
t_conv = next((t[i] for i in range(len(t) - win) if below[i:i + win].all()), float("nan"))
trk = t >= t_conv
print(f"[demo] simulated {len(t)} steps ({lap_time:.2f} s sim, {wall:.1f} s wall), "
      f"lap completed: {lap_done}")
print(f"[demo] speed: mean {v.mean():.2f} m/s, max {v.max():.2f} m/s "
      f"(target max {v_tgt.max():.1f}); speed RMSE (tracking) "
      f"{np.sqrt(((v - v_tgt)[trk] ** 2).mean()):.3f} m/s")
print(f"[demo] whole lap: CTE start {cte[0]:.2f} m, mean {cte.mean():.4f} m, max {cte.max():.3f} m, "
      f"max |delta| {np.abs(steer).max():.3f} rad")
print(f"[demo] converged to the raceline at t = {t_conv:.2f} s")
print(f"[demo] tracking ({t_conv:.2f}-{lap_time:.2f} s, {trk.sum()} steps): CTE mean "
      f"{cte[trk].mean():.4f} m, RMS {np.sqrt((cte[trk] ** 2).mean()):.4f} m, "
      f"p99 {np.percentile(cte[trk], 99):.4f} m, max {cte[trk].max():.4f} m; "
      f"max |delta| {np.abs(steer[trk]).max():.4f} rad")
print(f"[demo] acados solves: {len(st)}, status!=0: {int((st != 0).sum())} "
      f"(codes {sorted(set(st.tolist()))}); solve time mean {sol.mean():.3f} ms, "
      f"p99 {np.percentile(sol, 99):.3f} ms, max {sol.max():.3f} ms")
print(f"[demo] outputs: {OUT}/lap.png, {OUT}/lap.csv")

ok = (lap_done and np.isfinite(cte).all() and np.isfinite(t_conv)
      and cte[trk].mean() < MAX_MEAN_CTE and (st != 0).mean() < 0.05)
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
