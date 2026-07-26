# Overnight results — diff-MPC pretrain → deploy (LS track)

_Last updated: 2026-07-23 morning, after iteration 1. If an iteration-2 section
exists below, it supersedes the headline._

## Headline (iteration 1)

**The learned policy beats the fixed baseline at full raceline speed (32 m/s):**

| metric | baseline | deploy (learned) | Δ |
|---|---|---|---|
| CTE RMS | 0.1693 | **0.1563** | **−7.6%** |
| max \|CTE\| | 0.638 | 0.606 | −5.0% |
| ψ RMS | 0.0036 | 0.0035 | −2.4% |
| steer-rate RMS | 0.0221 | 0.0221 | ±0 |
| lap time | 111.19 s | 111.19 s | ±0 |

- Baseline: `runs/LS/baseline_20260722-222414_LS_b6_3p5` (3 laps, θ = θ_base fixed)
- Deploy:   `runs/LS/deploy_20260723-095121_LS_b6_3p5` (3 laps, policy from the
  9-lap curriculum checkpoint below; comparison plots in its `plots/`)
- Best checkpoint: **`runs/LS/pretrain_20260722-235138_LS_b6_3p5`**
  (9-lap velocity curriculum 40→85 mph, healthy training: 0% hard-clip,
  no tanh saturation, gradients alive throughout)

The improvement is real but short of the ≥15% target I set. Yaw and steering
smoothness are unchanged — the CTE gain is free.

## What was wrong originally (and is now fixed)

Your 22:38 run was degenerate for four compounding reasons, all fixed in the
working tree (uncommitted — review with `git diff`):

1. **Loss weights ignored CTE** — `ALPHA_N=0.08` vs `ALPHA_PSI=150`. Restored
   to 12.0 / 400.0 / 5.0 (`differentiable_mpc/diff_wmpc.py`).
2. **R could exceed its hard bound** — `LOG_OFFSET_MAX=1.0` allowed θ₅ up to
   55.7 vs bound 40, so the out-of-autograd clip was active 93.5% of steps and
   gradients were wrong. Now 0.65 → clip activations are 0%.
3. **The anti-runaway L2 reg was applied post-tanh** — past saturation the
   tanh derivative kills both data and reg gradients, so saturation was
   sticky (θ pinned at bounds 60–94% of steps). Reg now acts on the raw
   pre-tanh output (`PolicyNetwork.forward_raw`); saturation in the final
   run: 0% on all 7 components.
4. **Deploy was out-of-distribution** — training capped at 40–45 mph while
   deploy runs at ~72 mph, and obs normalization (`v_mean=10, v_std=3`) put
   deploy speeds at +7σ. Fixed: full 40–85 mph curriculum trained, norm is
   now `v_mean=23, v_std=8`, and **checkpoints carry their normalization**
   (`obs_norm.json`, auto-loaded; old checkpoints fall back to legacy 10/3).

## Safety findings (important)

- **The deploy watchdog was a silent no-op for B·a-parametrized policies**:
  it snapped λ→0, but the B·a θ-formula never reads λ. Verified live in
  `deploy_20260723-095121`: watchdog "triggered" at t=9.71 s, θ kept
  modulating. Fixed in `diff_wmpc_simulator.py` — deploy-with-B·a now uses
  the `_safety_kill_to_base` switch.
- **`WATCHDOG_CTE_MAX=0.5` is below the track's unavoidable T1 excursion**
  (baseline peaks at 0.64 m at raceline speed) → every full-speed deploy
  "triggered" ~10 s in. Raised to 0.75 so it only catches real divergence.

## Where the remaining error lives

Nearly all residual CTE is one signature: the T1 corner complex at full speed
(±0.6 m excursions, same location every lap, in baseline AND learned runs).
The policy currently gets no training signal on straights
(`RANDOM_OFFSET_RANGE=0`) and trained mostly below deploy speed.

## Iteration 2 (launched — check `runs/LS/` for the newest pretrain/deploy pair)

Changes: `RANDOM_OFFSET_RANGE=0.3` (lateral-offset excitation so the CTE term
has signal everywhere) + 3-lap curriculum at `[55, 70, 85]` mph (all training
at deploy-relevant speeds). If its deploy beats 0.1563 RMS, the new checkpoint
is the one to use; the section below will say so.

## How to reproduce the headline comparison

```bash
python3 compare_runs.py \
  runs/LS/baseline_20260722-222414_LS_b6_3p5 \
  runs/LS/deploy_20260723-095121_LS_b6_3p5
```

## Suggested next steps

- λ-sweep deploys (0.4 / 0.7 / 1.0) from the best checkpoint — cheap (12 min
  each) and maps the blend curve the formal spec envisions.
- `adapt_lambda` / `adapt_ba` on top of the best pretrain for on-track
  fine-tuning.
- If T1 remains the bottleneck: raceline/bounds review at that corner, or a
  curvature-preview observation (the policy currently sees only local κ).
