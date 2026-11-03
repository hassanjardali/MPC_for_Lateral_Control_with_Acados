# wmpc_retrain — the Putnam Park weight policy, retrained on a calibrated plant

Trains the anchored weight policy of the weighted lateral MPC (θ = clip(θ_base · exp(λ · c·tanh(raw/c)))) and its two
simpler alternatives through one pipeline, tests them in the trainer sim and in dSPACE, and exports them as
`policy.bin` for the car.

## What is shared with the car

| piece | source | check |
|---|---|---|
| OCP (model, cost, constraints, both solvers) | the stack's `generate_wmpc.py`, imported from a pinned worktree (`bridge.py`, `WMPC_STACK`, default `~/repos/iulart-wmpc`) | `tests::test_controller_is_the_deployed_one` |
| x0, horizon sweep, stage parameters, observation | the stack's `wmpc_preproc.py` (line-for-line mirror of `WeightedLateralMPCController::getControl`) | `tests::test_curvature_*`, `test_observation_*`, `test_velocity_preview_index_rule`, `test_x0_signs` |
| controller constants | `configs/av24_real_params_PP_sim.yaml` of the worktree (`ControllerParams.from_yaml`) | idem |
| per-input normalization | `data/obs_norm.json`, written into `policy.bin` by the exporter | `export.py` parity |
| policy forward pass | trainer: `policy.py`; car: `policy_network.cpp` | `export.py` runs `wmpc_policy_parity` on 2,000 field and sim observations, 1e-5 relative |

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

## Arms and protocol (`train.py`)

| arm | inputs the network sees | question |
|---|---|---|
| static | none (constant g) | is one retune enough? |
| speed | speed | does speed dependence help? |
| full | speed + curvature at stages 0/11/22/33/44 | does the preview help? |

Same MLP, initialization per seed, LR 2e-4, one Adam step per 15 ticks, loss coefficients, c = 1, λ = 1, clip
[0.1, 40]. Curriculum caps 12.0 → 49.2 m/s (one lap each), then the full profile; per-lap seeded jitter on speed,
tyre scale and initial offset; validation (no updates, no jitter, fixed start) at lap 0 and every 2 laps; exactly
40 training laps; the selected checkpoint is the lowest validation n_rms. Lap 0 equals the anchor (zero-initialized
output layer).

## Running

```bash
cd ~/repos/MPC_for_Lateral_Control_with_Acados
python3 -m pytest -q -p no:anyio wmpc_retrain/tests                     # pipeline tests
python3 -m wmpc_retrain.calibrate.gates --store /media/hjardali/IU12/wmpc_retrain/dspace   # gate.json
python3 -m wmpc_retrain.night1 --tag night1                             # train, test, export, dSPACE, report
```

Single stages: `train.py`, `evaluate.py`, `coverage.py`, `export.py`, `report.py` (each `--help`). Results go to
`/media/hjardali/IU12/wmpc_retrain/<tag>/`, never into git. Every run's `manifest.json` records all settings, the
seed, the plant, the sensor chain, and both repositories' commits and diffs.
