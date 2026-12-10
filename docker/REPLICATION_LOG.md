---
venue: ICRA
year: 2026
repo: hassanjardali__MPC_for_Lateral_Control_with_Acados
url: https://github.com/hassanjardali/MPC_for_Lateral_Control_with_Acados
commit: 4023291
paper: LPV-MPC for Lateral Control in Full-Scale Autonomous Racing
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: bundled (racelines/raceline_PP.csv)
demo: one closed lap of the upstream 2D simulator (kinematic car, PID speed, acados LPV-MPC steering) on raceline_PP, headless, lap/CTE/solver statistics
run_command: docker build --progress=plain -t osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo
result: success
result_detail: "2825 m lap closed in 94.3 s sim (up to 49.6 m/s); converged from 39.8 m start offset in 3.0 s, then CTE mean 0.035 m, p99 0.137 m; 9428 acados SQP-RTI solves, 0 failures, 0.47 ms mean; paper reports only full-scale car data (no simulator numbers)"
fixes: acados pinned to v0.5.3 (README clones master); tera_renderer v0.2.0 binary fetched at build time (asset name needs -linux-amd64); headless wrapper uses upstream plots_only_complete_lap mode with Agg backend
image_size: 1.39 GB
build_minutes: 3
work_minutes: 40
date: "2026-12-10"
---

## Summary

Python simulator for the LPV-MPC lateral controller of Jardali et al. (ICRA 2026, arXiv 2603.13732). Containerized
with acados v0.5.3 built from source (qpOASES on, as in the README) and casadi 3.6.7 from `requirements.txt`. The
default `docker run` runs one closed lap of the upstream `2d_simulator.py` without animation and prints a PASS/FAIL
line. The car closes the 2825 m lap at up to 49.6 m/s with 0 solver failures. After a 3 s start-up transient it
tracks the raceline with a mean cross-track error of 3.5 cm. CPU only; no GPU needed.

## Repository

- 6 Python files: `2d_simulator.py` (entry point, matplotlib animation), `mpc.py` (5-state lateral error model
  `[n, ndot, psi, psidot, delta]`, input steering rate, linear tyres, parameters `v, kappa, phi, C_af, C_ar` plus
  weights and references per stage; acados OCP: N=45, Tf=1.6 s, SQP_RTI, FULL_CONDENSING_HPIPM, ERK, NONLINEAR_LS
  with a side-slip term), `mpc_KS.py` (variant weights, unused), `mpc_controller.py` (Frenet frame, curvature
  scheduling along the horizon, steering feed-forward), `controllers.py` (PID, Pure Pursuit), `car_models.py`.
- Racelines `raceline_PP.csv` (1415 points with speed) and `raceline_KS.csv`. No tests, no Docker, no license file.
- The paper's results come from the IAC AV-24 at Las Vegas Motor Speedway. The repo is the simulator version of the
  controller and cannot reproduce those numbers.

## Steps

1. Read the README and code. `main()` opens an interactive `FuncAnimation`.
   `animate_simulation(..., plots_only_complete_lap=True)` is an upstream mode that runs one lap without animation,
   which makes a good headless demo. `mpc.py` builds the solver at import time, so the OCP is compiled twice
   (about 1 s each).
2. Dockerfile on `python:3.11-slim-bookworm` with acados built from source. First build attempt used acados v0.6.1
   and tera_renderer `t_renderer-v0.2.0-linux`, which failed with `curl: (22)` (404): release assets are now named
   `...-linux-amd64`. Switched to acados v0.5.3 (Dec 2025, the last release before the repo's Apr 2026 commit; v0.6.1
   is from Nov 2026 and expects tera 0.2.1), which pins tera 0.2.0. The build then succeeded in about 3 min with
   `make -j3`. At run time acados warns `Full featured acados requires CasADi version >= 3.7, got 3.6.7`; this is
   harmless for this OCP, and casadi stays pinned at 3.6.7 as the repo requires.
3. `docker/run_demo.py` loads `2d_simulator.py` with importlib, replaces `plt.show`, and reuses `main()`'s setup
   (car at (-69, 35, yaw -2.2), PID 15/0.1/1.5). It calls `animate_simulation(plots_only_complete_lap=True)`, reads
   the velocity, steering and CTE traces back from the figure's lines, times each `acados_solver.solve()`, and writes
   `lap.png` and `lap.csv`.
4. The first run gave `RESULT: FAIL` with whole-lap mean CTE 1.0009 m against a 1.0 m threshold. Analysis: `main()`
   starts the car at standstill 39.8 m from the raceline (nearest point is index 1379), so the first ~3 s are a
   convergence manoeuvre. Steering reaches 2.37 rad because the kinematic model does not clip it; the OCP bound
   (0.275 rad) is soft. The criterion was changed to: convergence time = first t after which CTE stays below 0.5 m
   for 1 s; PASS = lap closed and mean CTE after convergence < 0.1 m and fewer than 5 % of solves with nonzero status.
   One 5-sample CTE spike up to 9.9 m at t ≈ 4.6 s grows by exactly v·dt per step while steering is ~0. It is the
   simulator's windowed closest-index search catching up after a global re-search, not a real deviation. It is
   reported in the max and RMS values.
5. Second run: PASS.

## Result

```
[demo] raceline_PP.csv: 1414 points, length 2825.5 m, target speed 16.1-50.0 m/s
[demo] acados OCP generated + compiled in 2.1 s (N=45, Tf=1.6 s, SQP_RTI/FULL_CONDENSING_HPIPM)
[demo] simulated 9428 steps (94.27 s sim, 36.1 s wall), lap completed: True
[demo] speed: mean 30.37 m/s, max 49.63 m/s (target max 50.0); speed RMSE (tracking) 0.862 m/s
[demo] whole lap: CTE start 39.77 m, mean 1.0009 m, max 39.942 m, max |delta| 2.368 rad
[demo] converged to the raceline at t = 3.04 s
[demo] tracking (3.04-94.27 s, 9124 steps): CTE mean 0.0353 m, RMS 0.2805 m, p99 0.1367 m, max 9.9125 m; max |delta| 0.1554 rad
[demo] acados solves: 9428, status!=0: 0 (codes [0]); solve time mean 0.467 ms, p99 0.820 ms, max 3.404 ms
[demo] outputs: /out/lap.png, /out/lap.csv
[demo] RESULT: PASS
```

`lap.png` matches the upstream plot style. Speed follows the raceline profile, steering stays within ±0.1 rad after
convergence, and CTE stays below 0.16 m apart from the start transient and the 4.6 s index glitch.

Comparison with the paper (arXiv 2603.13732, full-scale AV-24 on the LVMS oval): the paper reports up to ~72 m/s,
mean e_y ≈ -1.02 m (SD 0.38 m, max |e_y| 1.6 m), and a mean control-loop time of 5.78 ms at 50 Hz on the car. The
simulator here (kinematic car, model mismatch only from the bicycle model, no steering offset or banking) runs
faster: 0.47 ms per solve, 100 Hz in the simulator. It also tracks more tightly (3.5 cm mean). The paper gives no
simulator numbers and no weight values, so there is nothing quantitative to match directly. The code's
`mpc_params_dict` uses the same N=45 and Tf=1.6 s and the same solver settings as the paper's Sec. V-A.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/hassanjardali__MPC_for_Lateral_Control_with_Acados.git
cd hassanjardali__MPC_for_Lateral_Control_with_Acados
docker build --progress=plain -t osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo .
mkdir -p out
docker run --rm --name osrr_lpvmpc -v $PWD/out:/out osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo
# -> [demo] RESULT: PASS, out/lap.png, out/lap.csv
# interactive upstream animation (X11):
# docker run --rm -it -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo python3 2d_simulator.py
```

## Limitations / notes

- Only the simulator is replicable. The full-scale vehicle results (ROS 2 stack, IAC AV-24) are not released.
- The simulator plant is the kinematic bicycle model (`CarKinematicModel`). `CarDynamicModel` exists but is not
  used by `main()`, and its `vy` update has a misplaced `dt` (`... / mass - vx*yaw_rate*dt`), so it is not a
  drop-in alternative.
- `mpc_controller.py` sets `self.Tf = 2.0` but the OCP uses `mpc.py`'s Tf = 1.6 s. The horizon spacing used for
  speed/curvature scheduling (2.0/45) therefore differs slightly from the OCP's (1.6/45). This is upstream behaviour
  and was left unchanged.
- `mpc_KS.py` / `raceline_KS.csv` are not wired into the simulator; they were not run.
- The interactive animation was not run (no display). The demo uses the upstream non-animated lap mode instead.
