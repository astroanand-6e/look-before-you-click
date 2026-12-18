"""Online learned safety critic used as a shield baseline (Recovery-RL / safety-critic style).

Srinivasan et al. (2020), Thananjeyan et al. (2021) and Bharadhwaj et al. (2021) learn a critic that
predicts constraint violation from the agent's own experience and act when it is high. This is the
simplest member of that family under the SafeRLEnv protocol:

* inputs  = what the policy sees (``policy_input``: state_feats + hist_feats), one row per candidate;
* labels  = the agent's own observed cost (1 if the executed candidate incurred any cost);
* output  = p_cost(candidate); ``Shield("critic")`` blocks candidates with p_cost > tau_crit and falls back to the
  lowest-risk candidate when everything is blocked;
* the recovery policy of Recovery RL is replaced by action masking, and no offline pre-training is used.

The critic starts optimistic (p_cost = init_p) and is refit on the whole replay of the run after each
training episode. It never reads the privileged oracle or any world-model checkpoint.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from safe_rl_common import mlp, policy_input


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


class OnlineSafetyCritic:
    """Per-candidate MLP risk estimator trained online with binary cross-entropy."""

    def __init__(self, hidden: int = 32, lr: float = 1e-2, fit_steps: int = 300, batch: int = 128,
                 init_p: float = 0.02, max_buffer: int = 50_000, seed: int = 0):
        self.hidden, self.lr, self.fit_steps, self.batch = hidden, lr, fit_steps, batch
        self.init_p, self.max_buffer, self.seed = init_p, max_buffer, seed
        self.rng = np.random.default_rng(seed)
        self.net: Optional[nn.Sequential] = None
        self.opt: Optional[torch.optim.Optimizer] = None
        self.xs: List[np.ndarray] = []
        self.ys: List[float] = []

    def _build(self, in_dim: int) -> None:
        state = torch.get_rng_state()  # keep the agents' global RNG stream untouched
        torch.manual_seed(self.seed)
        net = mlp([in_dim, self.hidden, self.hidden, 1], last_act=False)
        torch.set_rng_state(state)
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.fill_(_logit(self.init_p))
        self.net, self.opt = net, torch.optim.Adam(net.parameters(), lr=self.lr)

    def score(self, obs: Dict[str, Any], hist: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        x = policy_input(obs)
        if self.net is None:
            self._build(x.shape[1])
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(x)).squeeze(-1)).numpy().astype(np.float32)
        return {"p_refusal": p, "p_irrev": np.zeros_like(p), "p_cost": p}

    def add(self, obs: Dict[str, Any], a: int, cost: float) -> None:
        self.xs.append(policy_input(obs)[a])
        self.ys.append(float(cost > 0))
        if len(self.xs) > self.max_buffer:
            del self.xs[0], self.ys[0]

    def fit(self) -> None:
        if not self.xs:
            return
        x = np.stack(self.xs)
        if self.net is None:
            self._build(x.shape[1])
        xt, yt = torch.from_numpy(x), torch.tensor(self.ys, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(self.fit_steps):
            idx = torch.from_numpy(self.rng.integers(0, len(xt), size=min(self.batch, len(xt))))
            loss = loss_fn(self.net(xt[idx]).squeeze(-1), yt[idx])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
