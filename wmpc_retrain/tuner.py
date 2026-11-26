"""wmpc_retrain/tuner.py -- the policy-gradient step: MPC solution sensitivities, the loss, and the Adam update.

Per control tick (training only), the sensitivity solver is seeded with the nominal RTI iterate and returns
dz*/dtheta at the loss stages. The loss gradient with respect to theta is

    rho = sum_i w_i (2 alpha * x_i)^T dx_i/dtheta  +  alpha_u dP(u0)/du0 du0/dtheta

where x_i is the MPC's predicted state at stage i (the original surrogate). With `beta_real` > 0 the predicted x_i is
blended with the realized state at the tick the car reaches stage i's station (arc-length alignment), keeping the
prediction sensitivity as the approximate gradient: rho = (1 - beta) rho_pred + beta rho_real. An entry then waits
until the car has passed its last loss stage.

Every `episode_len` completed entries, one Adam step on the surrogate mean_k(theta(o_k) . rho_k) + reg mean_k|raw|^2,
with theta(o) the clipped anchored map, so autograd composes d theta / d phi.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from .policy import PolicyNet, squash, theta_of, clip_mask, THETA_LO, THETA_HI


@dataclass
class LossCfg:
    """Loss coefficients (values at trainer HEAD b84081e, diff_wmpc.py ALPHA_* and stage weights)."""
    alpha_n: float = 12.0
    alpha_psi: float = 400.0
    alpha_psidot: float = 5.0
    alpha_u: float = 0.4
    u_threshold: float = 0.15     # [rad/s]
    kappa_u: float = 1.0
    stages: List[int] = field(default_factory=lambda: [1, 5, 10])
    stage_weights: List[float] = field(default_factory=lambda: [0.2, 1.0, 0.8])
    beta_real: float = 0.0        # 0 = predicted-trajectory surrogate only

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TrainCfg:
    """Optimizer and policy-shape settings."""
    lr: float = 2e-4
    episode_len: int = 15
    reg: float = 1e-5             # on raw^2 (pre-squash), as diff_wmpc_simulator LOG_OFFSET_REG
    grad_clip: float = 1.0
    c: float = 1.0                # box half width, log units
    lam: float = 1.0              # training lambda
    form: str = "tanh"            # "tanh" (anchored) | "clip" (hard box ablation)
    theta_lo: Optional[List[float]] = None   # (7,) clip bounds; None = policy.THETA_LO / THETA_HI (weighted MPC)
    theta_hi: Optional[List[float]] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class Tuner:
    """Holds the policy, maps observations to theta, buffers sensitivities and steps Adam."""

    def __init__(self, policy: PolicyNet, theta_base: np.ndarray, obs_mean: np.ndarray, obs_std: np.ndarray,
                 tcfg: TrainCfg, lcfg: LossCfg):
        self.policy, self.tcfg, self.lcfg = policy, tcfg, lcfg
        self.theta_base = np.asarray(theta_base, dtype=np.float64)
        self.theta_base_t = torch.tensor(self.theta_base, dtype=torch.float32)
        self.obs_mean, self.obs_std = np.asarray(obs_mean, float), np.asarray(obs_std, float)
        self.opt = torch.optim.Adam(policy.parameters(), lr=tcfg.lr)
        self.alpha = np.array([lcfg.alpha_n, 0.0, lcfg.alpha_psi, lcfg.alpha_psidot, 0.0])
        self.lo = np.asarray(THETA_LO if tcfg.theta_lo is None else tcfg.theta_lo, dtype=np.float64)
        self.hi = np.asarray(THETA_HI if tcfg.theta_hi is None else tcfg.theta_hi, dtype=np.float64)
        self.pending: deque = deque()
        self.buffer: List[Dict] = []
        self.n_updates = 0

    # ── forward ─────────────────────────────────────────────────────────────────────────
    def norm(self, obs: np.ndarray) -> np.ndarray:
        """Returns: (obs - mean) / std as float32 (the mask is applied inside the network)."""
        return ((np.asarray(obs, float) - self.obs_mean) / self.obs_std).astype(np.float32)

    def theta(self, obs: np.ndarray, lam: Optional[float] = None):
        """Weights for one observation.

        Args:
            obs: (6,) raw observation.
            lam: lambda; None = the training lambda.
        Returns:
            (theta clipped (7,), clip mask int, g (7,), raw (7,)).
        """
        lam = self.tcfg.lam if lam is None else lam
        with torch.no_grad():
            raw = self.policy.forward_raw(torch.from_numpy(self.norm(obs)))
            g = squash(raw, self.tcfg.c, self.tcfg.form)
        g_np = g.numpy().astype(np.float64)
        th_u = self.theta_base * np.exp(lam * g_np)
        th = np.clip(th_u, self.lo, self.hi)
        return th, clip_mask(th_u, self.lo, self.hi), g_np, raw.numpy().astype(np.float64)

    # ── sensitivities ───────────────────────────────────────────────────────────────────
    def sensitivity(self, nominal, sens, x0: np.ndarray, theta: np.ndarray, obs: np.ndarray,
                    s_pred: np.ndarray, odo: float, seed: Optional[Callable[[], None]] = None) -> bool:
        """Computes this tick's sensitivities and queues the entry.

        Args:
            nominal: the nominal solver right after its solve.
            sens: the sensitivity solver.
            x0: initial state of the solve.
            theta: the (clipped) weights the nominal solve used.
            obs: raw observation of this tick.
            s_pred: (N+1,) stage stations along the local path [m].
            odo: the car's unwrapped distance along the raceline at this tick [m].
            seed: loads the nominal iterate, x0, the stage parameters and theta into `sens` (the controller's
                  seed_sensitivity); None = the weighted MPC's, whose two solvers share one parameter layout.
        Returns:
            True if the sensitivity solve succeeded (status 0 or 2); False drops the tick.
        """
        if seed is not None:
            seed()
        else:
            for f in ("x", "u", "pi", "p"):
                sens.set_flat(f, nominal.get_flat(f))
            sens.set(0, "lbx", x0)
            sens.set(0, "ubx", x0)
            sens.set_p_global_and_precompute_dependencies(theta)
        sens.setup_qp_matrices_and_factorize()
        if sens.status not in (0, 2):
            return False
        st = list(self.lcfg.stages)
        out = sens.eval_solution_sensitivity(st, "p_global", return_sens_x=True, return_sens_u=False)
        out_u = sens.eval_solution_sensitivity([0], "p_global", return_sens_x=False, return_sens_u=True)
        S = [np.asarray(out["sens_x"][i]) for i in range(len(st))]
        x_pred = [np.asarray(nominal.get(s, "x")) for s in st]
        u0 = float(nominal.get(0, "u")[0])
        L = self.lcfg
        if abs(u0) <= L.u_threshold:
            dP = 2.0 * u0
        else:
            dP = L.kappa_u * np.sign(u0) * np.exp(L.kappa_u * (abs(u0) - L.u_threshold))
        rho_u = L.alpha_u * dP * np.asarray(out_u["sens_u"][0]).reshape(-1)
        rho_pred = rho_u.copy()
        for w, x_i, S_i in zip(L.stage_weights, x_pred, S):
            rho_pred += (2.0 * w * self.alpha * x_i) @ S_i
        entry = {"obs": np.asarray(obs, float).copy(), "theta": theta.copy(), "rho_pred": rho_pred,
                 "loss_pred": float(sum(w * np.sum(self.alpha * x_i ** 2) for w, x_i in zip(L.stage_weights, x_pred))),
                 "S": S, "rho_u": rho_u, "targets": [odo + float(s_pred[s]) for s in st], "real": []}
        if L.beta_real <= 0.0:
            entry["rho"] = rho_pred
            self.buffer.append(entry)
        else:
            self.pending.append(entry)
        return True

    def observe(self, x0: np.ndarray, odo: float):
        """Feeds the realized state of this tick to entries waiting for it (beta_real > 0 only).

        Args:
            x0: this tick's controller state (n, ndot, psi, psidot, delta).
            odo: the car's unwrapped distance along the raceline [m].
        """
        if self.lcfg.beta_real <= 0.0:
            return
        L, b = self.lcfg, self.lcfg.beta_real
        for e in self.pending:
            while len(e["real"]) < len(e["targets"]) and odo >= e["targets"][len(e["real"])]:
                e["real"].append(np.asarray(x0, float).copy())
        while self.pending and len(self.pending[0]["real"]) == len(self.pending[0]["targets"]):
            e = self.pending.popleft()
            rho_real = e["rho_u"].copy()
            for w, x_i, S_i in zip(L.stage_weights, e["real"], e["S"]):
                rho_real += (2.0 * w * self.alpha * x_i) @ S_i
            e["rho"] = (1.0 - b) * e["rho_pred"] + b * rho_real
            e["loss_real"] = float(sum(w * np.sum(self.alpha * x ** 2) for w, x in zip(L.stage_weights, e["real"])))
            self.buffer.append(e)

    def drop_pending(self):
        """Discards entries whose realized states will never arrive (after a reset of the car)."""
        self.pending.clear()

    # ── update ──────────────────────────────────────────────────────────────────────────
    def maybe_update(self) -> Optional[Dict]:
        """One Adam step once `episode_len` entries are buffered.

        Returns:
            None if not yet due; otherwise diagnostics {surrogate, data, reg, grad_norm, rho_norm, loss_pred}.
        """
        if len(self.buffer) < self.tcfg.episode_len:
            return None
        batch, self.buffer = self.buffer[: self.tcfg.episode_len], self.buffer[self.tcfg.episode_len:]
        x = torch.from_numpy(np.stack([self.norm(e["obs"]) for e in batch]))
        rho = torch.from_numpy(np.stack([e["rho"] for e in batch]).astype(np.float32))
        self.opt.zero_grad()
        raw = self.policy.forward_raw(x)
        th = theta_of(squash(raw, self.tcfg.c, self.tcfg.form), self.theta_base_t, self.tcfg.lam, self.lo, self.hi)
        data = (th * rho).sum(dim=1).mean()
        reg = self.tcfg.reg * raw.pow(2).sum(dim=1).mean()
        (data + reg).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.tcfg.grad_clip))
        self.opt.step()
        self.n_updates += 1
        return {"update": self.n_updates, "surrogate": float((data + reg).detach()), "data": float(data.detach()), "reg": float(reg.detach()),
                "grad_norm": gn, "rho_norm": float(rho.norm(dim=1).mean()),
                "loss_pred": float(np.mean([e["loss_pred"] for e in batch])),
                "loss_real": float(np.mean([e.get("loss_real", np.nan) for e in batch]))}
