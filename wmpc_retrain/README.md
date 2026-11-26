# wmpc_retrain — the Putnam Park weight policy, retrained on a calibrated plant

Trains an anchored weight policy (θ = clip(θ_base · exp(λ · c·tanh(raw/c)))) and its two simpler alternatives
through one pipeline, tests them in the trainer sim (and, for the weighted MPC, in dSPACE), and exports them as
`policy.bin` for the car. Two controllers can host it (`train.py --controller`):

- `wmpc` (default): the weighted lateral MPC, θ in p_global, around the May-19 anchor, clip [0.1, 40];
- `stable`: the stable lateral MPC (`LateralMPCController`) around its YAML weights, the W1 tuned set the per-corner
  adaptation framework runs on (`stable.py`). θ is in the stable controller's YAML semantics (Q(5), R, Q_β), enters
  every stage's parameters as the car writes them, and is clipped at θ_base · e^{±1.0001 c}, which the anchored map
  never reaches — as the trust-factor hook on the car.

## What is shared with the car

| piece | source | check |
|---|---|---|
| OCP (model, cost, constraints, both solvers) | the stack's `generate_wmpc.py`, imported from a pinned worktree (`bridge.py`, `WMPC_STACK`, default `~/repos/iulart-wmpc`) | `tests::test_controller_is_the_deployed_one` |
| x0, horizon sweep, stage parameters, observation | the stack's `wmpc_preproc.py` (line-for-line mirror of `WeightedLateralMPCController::getControl`) | `tests::test_curvature_*`, `test_observation_*`, `test_velocity_preview_index_rule`, `test_x0_signs` |
| controller constants | `configs/av24_real_params_PP_sim.yaml` of the worktree (`ControllerParams.from_yaml`) | idem |
| per-input normalization | `data/obs_norm.json`, written into `policy.bin` by the exporter | `export.py` parity |
| policy forward pass | trainer: `policy.py`; car: `policy_network.cpp` | `export.py` runs `wmpc_policy_parity` on 2,000 field and sim observations, 1e-5 relative |

For the stable controller (`stable.py`, checkout `STABLE_STACK`, default the main checkout
`~/repos/iulart-autonomy-stack`, read only):

| piece | source | check |
|---|---|---|
| nominal OCP | the stack's `generate_mpc.py`, executed with its module-level solver build intercepted, generated into `solver_cache/` | `test_stable::test_nominal_is_the_stack_solver`: every C source equals the stack's `c_generated_code` |
| sensitivity solver | a replica: acados gives parameter sensitivities only for EXTERNAL cost and DISCRETE dynamics, so the NLS cost ½ Σ W (y − yref)² and the ERK integrator (Kutta RK3, 4 steps) are rewritten in that form, θ in p_global, exact Hessian | `test_replica_cost_equals_production` (cost equal to 1e-12), `test_replica_dynamics_equal_the_erk_integrator` (< 1e-12), `test_sensitivities_match_finite_differences_of_the_controller` (du0/dθ and dx10/dθ against the production RTI step, 1e-5) |
| stage inputs | `stable.stage_inputs` on top of `wmpc_preproc.build_horizon`: 18 parameters per stage, δ_ref in p[16] and in yref[4] (the controller subtracts it twice), yref[6] (never written by the controller) taken as 0, the tyre-stiffness schedule | `test_stage_inputs_follow_the_controller`, `test_tyre_schedule_secant_stiffness` |
| controller constants and θ_base | `configs/av24_real_params_PP_sim_envelope.yaml` (`STABLE_YAML`) | `test_base_weights_are_w1` |
| export | the stable checkout's `export_policy.py`, with clip bounds that cannot bind (W1's Q_n = 81 is above the weighted MPC's 40) | `test_export_around_w1_reproduces_the_trainer` |

## The plant (`plant.py`, `data/plant_params.json`)

The dSPACE ASM car as a dynamic bicycle: per-wheel MF6.2 lateral force (the Firestone Firehawk set the ASM runs),
the fitted ASM wheel-load model, axle force and stiffness scales, toe, trail, and the steering actuator. Calibrated on
dSPACE logs (`calibrate/`):

- actuator: `delta_meas` follows `delta_cmd` 90 ms later, gain 1.007, no lag (anchor laps, RMS 9.7e-4 rad);
- steady steering law: δ_meas = 0.937·L·κ + 0.990 °/g·a_y on anchor laps; the plant matches it with
  `steer_ratio_factor` 1.074 and front `kscale_f` 0.606 (`calibrate/steady.py`);
- open-loop replay (`calibrate/replay.py`): yaw rate within 10 %, lateral acceleration within 12 % (normalized RMS) over
  2 s windows. The logged `beta_true` is not usable (a heading-dependent offset, +3° on straights); `ay_true` is
  right-positive.

### The sensor chain (`sim.SensorModel`)

How the plant reaches the controller matters as much as the plant:

- the planner's local path is 200 points at 0.02 s along the raceline in the ego frame; its heading is the segment
  heading (1 m ahead). Both dSPACE and the May-19 car show ψ ≈ −4·κ m from the planner side.
- `dspace_campaign`: the Sep-2026 paper campaign published INSPVA every 100 ms; the sim odometry held the pose 10 ticks
  and reported a yaw rate ≈ 8.5× the true one (a 100 ms yaw change divided by 0.01 s). The controller ran wide in every
  corner. Not used for training.
- `dspace10` (default): the 10 ms INSPVA override (`docker-compose-1car-PP-retrain.yml`); state at 100 Hz, v_y = 0.
- `car`: 100 Hz state with measured v_y.

### Where the plant stops matching dSPACE (stable controller, W1)

On the framework's base profile (`data/profiles/w1_r3base.csv`, the published speed of the dSPACE base run R3_base),
the W1 anchor in the trainer weaves with growing amplitude on the main straight at 58 m/s and leaves the track
(|n| > 2.5 m) at the first braking zone, where dSPACE holds the line to 0.06 m above 50 m/s. The weave needs the
plant's 90 ms steering dead time (without it the lap completes). Capping the profile:

| cap | n_rms [m] | n_max [m] | straight max |a_y| [m/s²] |
|---|---|---|---|
| 45 m/s | 0.157 | 0.69 | 0.85 |
| 48 m/s | 0.240 | 1.41 | 1.1 |
| 52 m/s | 0.248 | 1.38 | 8.8 |
| none (58 m/s) | diverges | | 18 |

dSPACE R3_base over 8 laps: cross-track error rms 0.153 m, max 0.52 m. The trainer therefore trains the stable
controller on the base profile capped at 45 m/s (`w1_r3base_cap45.csv`), where it reproduces dSPACE's tracking level;
above that the plant is not calibrated for this controller.

## Arms and protocol (`train.py`)

| arm | inputs the network sees | question |
|---|---|---|
| static | none (constant g) | is one retune enough? |
| speed | speed | does speed dependence help? |
| full | speed + curvature at stages 0/11/22/33/44 | does the preview help? |

Same MLP, initialization per seed, LR 2e-4, one Adam step per 15 ticks, loss coefficients, c = 1, λ = 1, clip
[0.1, 40] (weighted MPC) or θ_base · e^{±1.0001 c} (stable). Curriculum caps 12.0 → 49.2 m/s (one lap each; the
stable runs stop at 44.7), then the full profile; per-lap seeded jitter on speed,
tyre scale and initial offset; validation (no updates, no jitter, fixed start) at lap 0 and every 2 laps; exactly
40 training laps; the selected checkpoint is the lowest validation n_rms. Lap 0 equals the anchor (zero-initialized
output layer).

## Running

```bash
cd ~/repos/MPC_for_Lateral_Control_with_Acados
python3 -m pytest -q -p no:anyio wmpc_retrain/tests                     # pipeline tests
python3 -m wmpc_retrain.calibrate.gates --store /media/hjardali/IU12/wmpc_retrain/dspace   # gate.json
python3 -m wmpc_retrain.night1 --tag night1                             # train, test, export, dSPACE, report
python3 -m wmpc_retrain.w1_stable                                       # stable controller around W1: train, test, export
```

Profiles of the framework's dSPACE runs: `calibrate/profile_from_witness.py` (median published speed per metre of a
run's witness log). Single stages: `train.py`, `evaluate.py`, `coverage.py`, `export.py`, `report.py` (each `--help`;
`--controller stable` for the stable controller). Results go to
`/media/hjardali/IU12/wmpc_retrain/<tag>/`, never into git. Every run's `manifest.json` records all settings, the
seed, the plant, the sensor chain, and both repositories' commits and diffs.
