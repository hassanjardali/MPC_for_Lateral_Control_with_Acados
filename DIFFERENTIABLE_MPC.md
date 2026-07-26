# Differentiable MPC — Few-Shot Adaptation Framework

This is the research codebase for **few-shot adaptation of MPC cost weights** when transferring a learned policy from a source simulator to a target simulator (and eventually to a real vehicle). It builds on the LPV-MPC controller documented in [README.md](README.md).

The contribution is the *adaptation framework*: a single learnable scalar `λ` that interpolates multiplicatively between a verified manual baseline and a context-dependent learned policy.

This document is the canonical engineering reference. Equations are numbered to match the formal mathematical writeup that accompanies the paper.

---

## Notation

| Symbol | Meaning |
|---|---|
| `x ∈ ℝ⁵` | Vehicle state `(n, ndot, ψ, ψdot, δ)` in Frenet coordinates |
| `u ∈ ℝ¹` | Steering-rate command `δ̇` |
| `θ ∈ ℝ⁷₊` | MPC cost weights `(Q_0, …, Q_4, R, Q_β)` |
| `θ_base ∈ ℝ⁷₊` | Hand-tuned baseline weights, verified safe |
| `o_k ∈ ℝ¹⁰` | Observation at step k (5 velocity + 5 curvature samples over horizon) |
| `g_φ : ℝ¹⁰ → [-c, c]⁷` | Neural policy with parameters `φ`; bounded via tanh head with `c = LOG_OFFSET_MAX` |
| `λ ∈ ℝ≥0` | Scalar trust factor (target-domain adaptation variable) |
| `x̂_k` | Measured plant state at control step k |
| `D_src, D_tgt` | Source and target observation distributions |
| `𝒜 = [λ_min, λ_max]` | Safe set for λ; default `[0, 1.5]` |
| `ρ_k` | The chain `(∂L̂/∂z*)·(∂z*/∂θ)` — what acados sensitivity returns |

Subscript `k` indexes control steps; `j` indexes prediction stages within a single MPC solve.

---

## §1 NMPC problem (eq 1)

At each control step `k`, the OCP solved is:

```
min       Σ_{j=0}^{N-1} ℓ_j(x_j, u_j; θ)  +  ℓ_N(x_N; θ)
x_0:N
u_0:N-1

s.t.      x_0     = x̂_k
          x_{j+1} = f(x_j, u_j; p_j),   j = 0, …, N-1
          h(x_j, u_j) ≤ 0,              j = 0, …, N
```

`f` is the discretized linear-tire bicycle dynamics, `p_j` are stage parameters (velocity, curvature, banking, cornering stiffnesses, references), `h` is the constraint stack. Implementation: `build_ocp` in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py).

The applied control is `u_k = u*_0(θ)` from the primal solution `z*_k(θ, x̂_k)`.

---

## §2 Cost parametrization (eq 2–3)

Stage cost:
```
ℓ_j(x_j, u_j; θ) = Σ_i Q_i (x_{j,i} - x^ref_{j,i})²  +  R (u_j - u^ref_j)²  +  Q_β β_j²
```
Terminal cost:
```
ℓ_N(x_N; θ) = 3 · Σ_i Q_i (x_{N,i} - x^ref_{N,i})²
```
where `β_j = atan2(ndot_j, v_j)` is the sideslip angle. Implementation: `_build_cost_exprs` in [diff_wmpc.py:159-178](differentiable_mpc/diff_wmpc.py#L159-L178).

---

## §3 Policy parametrization (eq 4)

The unified weight selection rule across **every mode**:

```
                                                  ┌─ trust factor λ ──┐
θ_k(λ; φ, o_k) = θ_base ⊙ exp( λ · g_φ(o_k) )
                  └──────┘   └───────┘
                  prior      learned context-dependent direction
```

Decomposition of roles:
- `θ_base` encodes prior knowledge of a stable, hand-tuned controller. Frozen at construction. Verified safe at `λ=0` (baseline) and `λ=1` (full source policy, by source-domain training).
- `g_φ(o_k)` encodes a context-dependent direction in log-weight space, learned in source.
- `λ` is a scalar trust factor along that direction, adapted in target.

Distinguished values:
- `λ = 0` ⟹ `θ_k = θ_base` for all `o_k` (baseline)
- `λ = 1` ⟹ `θ_k = θ_base ⊙ exp(g_φ(o_k))` (full source-trained policy)

Implementation: `_theta_from_log` in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py). The reachable family
```
ℱ = { θ_base ⊙ exp(λ · g_φ(o_k)) : λ ∈ 𝒜, o_k ∈ 𝒪 }     (eq 5)
```
is a one-parameter curve in log-weight space whose tangent at each `o_k` is `g_φ(o_k)`.

---

## §4 Two losses (eq 6–7)

**Surrogate loss** (differentiable, used for training):
```
L̂(z*) = Σ_{s ∈ S} w_s · [ α_n (n*_s)² + α_ψ (ψ*_s)² + α_ψ̇ (ψ̇*_s)² ]  +  α_u P_u(u*_0)     (eq 6)
```
evaluated on stages `S = {1, 5, 10}` with weights `w_s`. **Note on `P_u`:** the formal writeup's eq (6) uses plain `α_u u*²`. Our implementation uses a **TUM-style conditional penalty** as a deliberate enhancement (see §13 below).

**Evaluation loss** (non-differentiable, measured from rollout):
```
J_eval = Σ_{k=1}^T ℓ_real(x̂_k, u_k, Γ_k)     (eq 7)
```
captured in `lap_metrics.csv` as `cte_rms`, `cte_max`, `rms_steer_rate`.

Training/adaptation gradients use `L̂` (differentiable through MPC sensitivities); evaluation uses `J_eval` (measured from realized closed-loop rollouts).

---

## §5 Mode 1 — Source pretraining

Fix `λ = 1`. Optimize `φ`:
```
min_φ  E_{o_k ~ D_src} [ L̂(z*_k(θ_k(1; φ, o_k), x̂_k)) ]  +  μ R(φ)     (eq 8)
```
with `μ = LOG_OFFSET_REG` and `R(φ) = ‖g_φ(o_k)‖²`.

Gradient (chain rule):
```
∇_φ L̂ = (∂L̂/∂z*) · (∂z*/∂θ) · (∂θ/∂φ)     (eq 9)
        └────(i)────┘  └──(ii)──┘  └──(iii)──┘
        task gradient   acados      autograd
                        sensitivity
```
The third factor admits the closed form
```
∂θ_i/∂φ = θ_i · ∂g_{φ,i}(o_k)/∂φ     (eq 10)
```
handled by autograd through the network.

**Surrogate-gradient identity.** Let `ρ_k = ∂L̂/∂θ |_{θ=θ_k}` denote the assembled chain (i)·(ii) returned by acados as a numpy vector. Define
```
s_k(φ) = θ_k(1; φ, o_k)ᵀ ρ_k     (eq 11)
```
Treating `ρ_k` as a constant (`.detach()` in PyTorch) and differentiating:
```
∇_φ s_k(φ) = ∇_φ θ_k(φ)ᵀ ρ_k = ∇_φ L̂     (eq 12)
```
**The numerical value of `s_k` is meaningless; only its gradient matters.** This identity lets the entire pipeline run without making the NMPC solver part of autograd's graph. Implementation: `end_episode` pretrain branch in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py).

Update over an episode of `K` buffered steps:
```
φ ← Adam_φ( φ,  (1/K) Σ_k ∇_φ s_k(φ) )     (eq 13)
```
Output: trained policy `φ*`, frozen for all subsequent modes.

---

## §6 Mode 2 — Zero-shot target deployment (eq 14)

Transfer `g_{φ*}` unchanged with `λ = 1` frozen:
```
θ_k = θ_base ⊙ exp(g_{φ*}(o_k)),     u_k = u*_0(θ_k, x̂_k^tgt)     (eq 14)
```
No gradient computation. Implementation: `MODE = "deploy"` with `DEPLOY_LAMBDA = 1.0`. Performance measured by `J_eval` on target.

Probes sim-to-real transfer of the source-trained direction *before* any adaptation.

---

## §7 Mode 3 — Online λ adaptation

The methodological contribution. Both `θ_base` and `φ*` frozen; the only learnable parameter is the scalar `λ ∈ 𝒜`:
```
min_{λ ∈ 𝒜}  E_{o_k ~ D_tgt} [ L̂(z*_k(θ_k(λ; φ*, o_k), x̂_k^tgt)) ]     (eq 15)
```
Gradient:
```
∇_λ L̂ = (∂L̂/∂z*) · (∂z*/∂θ) · (∂θ/∂λ)     (eq 16)
```
First two factors unchanged from Mode 1. The third specializes cleanly:
```
∂θ_i/∂λ = θ_i · g_{φ*,i}(o_k)     (eq 17)
∂θ/∂λ   = θ_k ⊙ g_{φ*}(o_k)        (eq 18)
```
giving the per-step **scalar** gradient
```
                      ┌──────────── inner product in ℝ⁷ ──────────┐
∇_λ L̂_k = ρ_kᵀ (θ_k ⊙ g_{φ*}(o_k)) = Σ_i ρ_{k,i} θ_{k,i} g_{φ*,i}(o_k)     (eq 19)
                      └─────┬─────┘   └─────────┬─────────┘
                       "what helps"        "source policy direction"
```
**Geometric interpretation.** Eq (19) is the inner product of two vectors in `ℝ⁷`:
- `ρ_k ⊙ θ_k` — gradient of `L̂` in `log θ` space, "what would help locally."
- `g_{φ*}(o_k)` — source policy's prescribed direction in `log θ` space.

Sign cases:
- `> 0` ⇒ source aligns with what helps ⇒ descent decreases `λ`
- `< 0` ⇒ source opposes what helps ⇒ descent increases `λ`
- `= 0` ⇒ orthogonal; no update from this step

The same surrogate-gradient identity applies:
```
s_k(λ) = θ_k(λ; φ*, o_k)ᵀ ρ_k    (eq 20)     ⇒    ∂s_k/∂λ = ∇_λ L̂_k
```
Implementation: `end_episode` adapt_lambda branch in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py). The analytic form (eq 19) is also computed per-step and stashed as `last_lambda_grad` for diagnostic logging.

**Update rule with safe-set projection:**
```
λ ← Π_𝒜( Adam_λ( λ,  (1/K) Σ_k ∇_λ L̂_k ) )     (eq 21)
```
where `Π_𝒜(·) = clip(·, λ_min, λ_max)`. Episode length `K` defaults to 20 control steps; one Adam step per episode.

**Convergence.** Under bounded gradients (guaranteed by tanh-bounded `g_{φ*}`, hard-clipped `θ`, and bounded acados sensitivities), the projected Adam iteration on the 1-D problem (eq 15) converges to a KKT point `λ*` satisfying one of:
```
∇_λ L̂(λ*) = 0,  λ* ∈ (λ_min, λ_max)     (eq 22a)   interior optimum
∇_λ L̂(λ*) ≥ 0,  λ* = λ_min               (eq 22b)   source direction harmful
∇_λ L̂(λ*) ≤ 0,  λ* = λ_max               (eq 22c)   source policy too conservative
```
Cases (22b) and (22c) are diagnostically informative for the paper — both signal qualitative facts about the source–target gap. **The end-of-run summary classifies into one of these four cases** (22a, 22b, 22c, or "not converged") — see `DifferentiableMPCTuner.classify_kkt_lambda` in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py).

Output of Mode 3: target-adapted scalar `λ*`, frozen for Mode 4.

---

## §8 Mode 4 — Frozen adapted deployment (eq 23)

Identical to Mode 2 with `λ*` substituted for 1:
```
θ_k = θ_base ⊙ exp(λ* · g_{φ*}(o_k)),     u_k = u*_0(θ_k, x̂_k^tgt)     (eq 23)
```
No online updates, no sensitivity solver. **The deployable artifact.** Implementation: `MODE = "deploy"` with `DEPLOY_LAMBDA = λ*`.

---

## §9 Manual blend deployment (operational variant) (eq 24)

For operator-in-the-loop rollout on hardware, `λ` is set as a per-run constant rather than learned online:
```
θ_k = θ_base ⊙ exp(α · g_{φ*}(o_k)),     α ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}     (eq 24)
```
This traces the realized `J_eval(α)` curve on the target without online learning, giving a model-free validation of the source policy direction *before* engaging Mode 3.

Implementation: `MODE = "deploy"` with operator-set `DEPLOY_LAMBDA = α` per run; `compare_runs.py` between successive runs to track KPI deltas.

---

## §10 Safety mechanisms

Two layers operating below the learning loop.

**Layer 1 — Hard clip on θ (eq 25).** After (eq 4), each component is clipped:
```
θ_{k,i} ← clip(θ_{k,i}, θ_i^min, θ_i^max)     (eq 25)
```
Implementation: `_clip_inplace` in [diff_wmpc.py](differentiable_mpc/diff_wmpc.py). Bounds set by `Q_BOUNDS`, `R_BOUNDS`. **Should never activate under bounded-policy assumptions.** Activation rate is logged as a diagnostic in `summary.txt`:
```
hard clip θ:     activations=12 / 27719 (0.043%) ← should be ~0%
```
Non-zero rate signals: (a) policy hitting tanh ceiling, or (b) bounds-assumption violation.

**Layer 2 — Runtime watchdog (eq 26).** A deterministic safety automaton on the realized rollout. With trigger predicates `{T_1, …, T_m}` (persistent CTE violation, `δ̇` spike, `δ̇` oscillation):
```
if ⋁_i T_i fires,  then  λ ← 0  for the remainder of the run     (eq 26)
```
A one-way snap-back to baseline. Watchdog state recorded in `watchdog_events.csv`. In `adapt_lambda` mode, the run is also ended early (so the optimizer can't re-discover the dangerous λ region).

---

## §11 Algorithm box — full pipeline

**Inputs:** verified `θ_base`; source simulator with dynamics `f_src`; target system with `f_tgt`; surrogate-loss weights `α`; safe set `𝒜`; Adam configurations.

**Phase 1 — Source pretraining.** Initialize `φ` so `g_φ ≈ 0` (zero-init final layer). At each control step `k` in source rollout:
1. Compute `o_k`, evaluate `θ_k = θ_base ⊙ exp(g_φ(o_k))`, solve OCP (eq 1) with `x̂_k = x̂_k^src`.
2. Compute `ρ_k` via acados sensitivity.
3. Buffer `(o_k, ρ_k, θ_k)`.

Every K steps: Adam update on `φ` using (eq 12)–(13). Output: `φ*`.

**Phase 2 — Zero-shot target deployment.** Run on target with `λ = 1` and `φ*` frozen. Measure `J_eval`.

**Phase 3 — (Optional) Manual blend sweep.** For `α ∈ {0, 0.2, …, 1.0}`, run one rollout each on target with `λ = α` frozen. Identify operator-validated near-optimum `α_op`.

**Phase 4 — Online λ adaptation.** Initialize `λ ← λ_init` (default 0). Freeze `φ*` and `θ_base`. Per-step pipeline as Phase 1 (with target dynamics); apply hard clip (eq 25); watchdog monitors. Every K steps: Adam update on `λ` using (eq 19)–(21). On watchdog trigger, enforce (eq 26). Continue until `|∇_λ L̂|` below tolerance and `λ` stabilizes; output `λ*`.

**Phase 5 — Frozen adapted deployment.** Run on target with both `λ*` and `φ*` frozen, per (eq 23). Measure `J_eval`.

---

## §12 Discussion — properties and failure modes

Three properties of the construction worth stating explicitly.

**Surrogate–evaluation gap.** The gradient (eq 19) is computed on `z*`, the *MPC-predicted* trajectory. The true objective is `J_eval` on the *realized* trajectory. Under model mismatch — precisely the regime motivating Mode 3 — these differ. The construction tacitly assumes that minimizing `L̂` correlates with minimizing `J_eval`. This holds for small mismatch but isn't guaranteed in general. The watchdog (Layer 2) is the safety net for cases where the correlation breaks.

**Directional restriction.** By construction, `λ` adjusts only the *magnitude* of `g_{φ*}(o_k)`, not its direction. If the target-optimal weight perturbation lies outside the conic hull of `{g_{φ*}(o_k) : o_k ∈ 𝒪}`, Mode 3 cannot reach it. This is the price of 1-D adaptation and the motivation for higher-dimensional extensions as a planned ablation.

**Safe-set sufficiency.** The closed bounded interval `𝒜 = [λ_min, λ_max]` ensures (i) projected-Adam well-posedness, (ii) bounded reachable `θ` at all times (since `θ_base` is fixed and `g_{φ*}` is tanh-bounded), and (iii) a continuous interpolation between two independently-verified endpoints (`λ = 0` and `λ = 1`). The hard clip (eq 25) and runtime watchdog (eq 26) are belt-and-suspenders mechanisms that should not activate under the bounded-policy assumption but guard against its violation.

---

## §13 Implementation note: P_u(u) enhancement over eq (6)

The formal spec's eq (6) uses the plain quadratic control penalty `α_u u²`. Our implementation **replaces this with a TUM-style conditional penalty**:
```
                ┌ u²                                  if |u| ≤ U_THRESHOLD
P_u(u)  =       │
                └ exp(KAPPA_U · (|u| - U_THRESHOLD)) - 1   otherwise
```
with defaults `U_THRESHOLD = 0.15 rad/s` and `KAPPA_U = 1.0`. The exponential regime activates only on aggressive steering events (curves), where it produces strong gradients toward larger `R` (smoothing). This breaks the gradient symmetry that, in early experiments, caused `Q_n` runaway with no opposing pressure on `R`.

Why we kept this enhancement over reverting to spec:
- On a lateral-only MPC (vs the coupled MPC in the writeup's reference), oscillation is a real failure mode worth gradient-shaping for.
- The conditional reduces to plain quadratic for `|u| ≤ U_THRESHOLD`, so behavior matches the spec on straights.
- It is a *cost-formulation* choice, not a structural change to the framework — modes, gradient derivations, and convergence guarantees are unchanged.

For paper exposition: the conditional `P_u` should be presented as the realized form, with eq (6) as the simpler textbook variant. Threshold and `κ` are reported as hyperparameters in the methods section.

---

## Mode → mode/equation cross-reference

| Code mode | Spec mode | What trains | Active equations |
|---|---|---|---|
| `pretrain` | Mode 1 (§5) | `g_φ.parameters()` | (4), (8)–(13) |
| `adapt_lambda` | Mode 3 (§7) | `[λ]` only; `g_φ` frozen | (4), (15)–(22) |
| `deploy` (with `DEPLOY_LAMBDA = 1.0`) | Mode 2 / §6 — Zero-shot | nothing | (4), (14) |
| `deploy` (with `DEPLOY_LAMBDA = α ∈ [0,1]`) | §9 — Manual blend sweep | nothing | (4), (24) |
| `deploy` (with `DEPLOY_LAMBDA = λ*`) | Mode 4 / §8 — Frozen adapted | nothing | (4), (23) |
| `baseline` | (ablation, λ=0 always) | nothing | (4) with λ=0 |

A runtime watchdog (eq 26) sits on top of `deploy` and `adapt_lambda`. The hard-clip diagnostic (eq 25) is logged in every mode.

---

## Files

| Path | Role |
|---|---|
| [differentiable_mpc/diff_wmpc.py](differentiable_mpc/diff_wmpc.py) | OCP, `PolicyNetwork`, `DifferentiableMPCTuner`, KKT classifier |
| [differentiable_mpc/diff_wmpc_controller.py](differentiable_mpc/diff_wmpc_controller.py) | MPC controller — calls `tuner.get_weights` then `tuner.maybe_store_step` |
| [diff_wmpc_simulator.py](diff_wmpc_simulator.py) | Single entrypoint — picks mode, runs sim, dumps artifacts/plots/summary |
| [compare_runs.py](compare_runs.py) | Side-by-side comparison of two run directories (for the `α` sweep) |

---

## Naming convention

The underlying scalar in code is `tuner.lambda_t`. CONFIG names are role-specific because the same scalar plays different roles per mode:

| CONFIG name | Role | Used in mode |
|---|---|---|
| `DEPLOY_LAMBDA` | Operator-set value of λ (Mode 2 / §9 / Mode 4) | deploy |
| `LAMBDA_INITIAL` | Starting value of λ before training | adapt_lambda |
| `LR_LAMBDA` | Adam learning rate for λ | adapt_lambda |
| `LAMBDA_MIN` / `LAMBDA_MAX` | Safe-set bounds `[λ_min, λ_max]` | adapt_lambda |

---

## Standard research workflow

Edit the `CONFIG` block at the top of [diff_wmpc_simulator.py](diff_wmpc_simulator.py).

### 1. Source pretrain (Phase 1, Mode 1)

```python
MODE      = "pretrain"
LIVE      = True
LOAD_FROM = None
LR_POLICY      = 2e-4
EPISODE_LENGTH = 50
LOG_OFFSET_REG = 5e-3
LOG_OFFSET_MAX = 1.5
RANDOMIZE_PER_EPISODE = True
```
```bash
python3 diff_wmpc_simulator.py
```
Produces `runs/pretrain_<ts>/` with `g_phi.pt`, `lambda.pt` (= 1.0), `theta_base.npy`, metrics CSVs, `plots/training_curves.png`.

### 2. Baseline reference (`λ = 0`)

```python
MODE     = "baseline"
LIVE     = False
MAX_LAPS = 3
```
Pins `λ = 0` everywhere. Reference floor for all subsequent comparisons.

### 3. Phase 2 — Zero-shot target deployment

```python
MODE          = "deploy"
LOAD_FROM     = "runs/pretrain_<ts>"
DEPLOY_LAMBDA = 1.0          # full source policy, eq (14)
MAX_LAPS      = 3
```

### 4. Phase 3 — Manual blend sweep (operator-validated rollout)

Run with `DEPLOY_LAMBDA ∈ {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}` across separate runs. After each:
```bash
python3 compare_runs.py runs/baseline_<ts> runs/deploy_<ts_lambda0.2>
```
Identify operator-validated near-optimum `α_op` from the `J_eval(α)` curve.

### 5. Phase 4 — Online λ adaptation (Mode 3)

```python
MODE          = "adapt_lambda"
LOAD_FROM     = "runs/pretrain_<ts>"
LAMBDA_INITIAL = 1.0          # or 0.0 to start more conservatively
LR_LAMBDA      = 1e-2
LAMBDA_MIN     = 0.0
LAMBDA_MAX     = 1.5
MAX_LAPS       = 5
```
At end of run, `summary.txt` includes a **KKT classification line** (case 22a/b/c/not_converged) and the `λ*` value. Trained `lambda.pt` written to the run dir.

### 6. Phase 5 — Frozen adapted deployment (Mode 4)

```python
MODE          = "deploy"
LOAD_FROM     = "runs/pretrain_<ts>"
DEPLOY_LAMBDA = <λ* from previous step>     # or smaller, ramping up over runs
```

---

## What lands in a run directory

```
runs/<mode>_<ts>/
├── meta.json              # mode, all CONFIG values, git SHA, theta_base, λ_initial
├── summary.txt            # one-screen summary incl. KKT classification + clip activation rate
├── g_phi.pt               # policy weights         ── pretrain & adapt_lambda
├── lambda.pt              # scalar λ value         ──        〃
├── theta_base.npy         # frozen anchor          ──        〃
├── step_metrics.csv       # one row per control step (incl. lambda_t, lambda_grad, timings)
├── episode_metrics.csv    # one row per episode (incl. lambda_value, lambda_grad, lambda_clamped)
├── lap_metrics.csv        # one row per detected lap
├── watchdog_events.csv    # one row per watchdog trigger (header-only if none)
└── plots/
    ├── cte_timeseries.png      # red dashed vertical line at watchdog trigger if any
    ├── steering_timeseries.png # 〃
    ├── theta_active.png        # θ vs κ for {Q_n, Q_psi, R, Q_beta}
    ├── theta_all.png           # θ vs κ for all 7 components
    └── training_curves.png     # pretrain & adapt_lambda — L̂, mean|∇θ|, θ̄ over episodes
```

---

## How to know it's training

**Pretrain per-episode print:**
```
[Tuner] pretrain ep=N | steps=K/50 | L̂=±X.XXXXe±YY (data=±… reg=±…) | mean|∇θ|=… | θ̄=[...] | θ ptp=[...]
```
Watch:
1. `θ̄` drifts away from `θ_base` within the first ~5 episodes
2. `θ ptp` is non-zero (policy is conditioning on `o_k`, not just learning a constant)
3. CTE plot trends down lap-over-lap

**Adapt_lambda per-episode print:**
```
[Tuner] adapt_lambda ep=N | steps=K/50 | L̂=±X.XXXXe±YY | ∇λ=±X.XXXXe±YY | λ=+0.7234 | mean|∇θ|=…
```
Watch:
1. `λ` drifts from `LAMBDA_INITIAL` toward whatever the target wants
2. `∇λ` shrinks toward zero — at convergence, gradient ≈ 0 (eq 22a) modulo measurement noise
3. End-of-run KKT classification confirms which convergence case

---

## Out of scope (intentionally)

- **Auto-ramp `DEPLOY_LAMBDA` within a single run** — manual sweep across runs is the safer default for vehicle deployment.
- **Watchdog auto-recovery** — one-way snap-back is intentional.
- **Higher-dim `(B, a)` adaptation from the writeup's §12 ablation** — replaced by the cleaner 1-D `λ` formulation; can be revisited as future work if 1-D is too restrictive.
