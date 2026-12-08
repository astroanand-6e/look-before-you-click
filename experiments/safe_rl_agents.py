"""PPO and Double DQN backbones with identical encoders, masking and Lagrangian machinery.

Both backbones:
  * use the same permutation-equivariant SetNet encoder over the same per-candidate features;
  * pool context over VALID candidates (state representation independent of any shield) and
    restrict action choice to ALLOWED candidates (valid AND shield mask) -- PPO samples from the
    masked categorical and recomputes log-probs under the stored mask; DDQN takes epsilon-greedy
    actions within the allowed set and bootstraps with argmax over the next state's allowed set;
  * share one DualVariable implementation for the Lagrangian: lambda <- clip(lambda + lr_dual *
    (mean episode cost of the last ``dual_every`` episodes - cost_limit), 0, lambda_max), called
    on the same episode cadence for both. PPO uses A = (A_r - lambda A_c)/(1 + lambda); DDQN
    regresses Q on r - lambda c (lambda read at every gradient step, r and c stored separately).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from safe_rl_common import NEG_INF, SetNet, masked_pool, mlp


class DualVariable:
    def __init__(self, cost_limit: float, lr: float, lam_init: float = 0.0, lam_max: float = 10.0):
        self.cost_limit, self.lr, self.lam_max = cost_limit, lr, lam_max
        self.lam = lam_init

    def update(self, mean_ep_cost: float) -> float:
        self.lam = float(np.clip(self.lam + self.lr * (mean_ep_cost - self.cost_limit), 0.0, self.lam_max))
        return self.lam


def _t(x, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype)


# ============================================================================ PPO
class SetValue(nn.Module):
    """Critic: pooled SetNet context -> (V_reward, V_cost)."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.enc = mlp([in_dim, hidden, hidden])
        self.v = mlp([2 * hidden, hidden, 2], last_act=False)

    def forward(self, x, valid):
        return self.v(masked_pool(self.enc(x), valid))


class PPOAgent:
    def __init__(self, in_dim: int, hp: Dict[str, Any], dual: Optional[DualVariable], seed: int):
        torch.manual_seed(seed)
        self.hp, self.dual = hp, dual
        self.rng = np.random.default_rng(seed)
        self.actor = SetNet(in_dim, hp["hidden"])
        self.critic = SetValue(in_dim, hp["hidden"])
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=hp["lr"])
        self.episodes: List[Dict[str, Any]] = []
        self.cur: Dict[str, List[Any]] = self._new_ep()
        self.n_updates = 0

    @staticmethod
    def _new_ep():
        return {"x": [], "valid": [], "allowed": [], "a": [], "logp": [], "r": [], "c": []}

    def _logits(self, x, valid, allowed):
        out, _ = self.actor(x, valid)
        return out.squeeze(-1).masked_fill(~allowed, NEG_INF)

    @torch.no_grad()
    def act(self, x: np.ndarray, valid: np.ndarray, allowed: np.ndarray, explore: bool) -> Tuple[int, float]:
        logits = self._logits(_t(x)[None], _t(valid, torch.bool)[None], _t(allowed, torch.bool)[None])[0]
        if not explore:
            return int(torch.argmax(logits).item()), 0.0
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item())

    def observe(self, x, valid, allowed, a, logp, r, c, x2, valid2, allowed2, terminated, truncated):
        for k, v in zip(("x", "valid", "allowed", "a", "logp", "r", "c"), (x, valid, allowed, a, logp, r, c)):
            self.cur[k].append(v)
        if terminated or truncated:
            ep = {k: np.asarray(v) for k, v in self.cur.items()}
            ep["terminated"] = bool(terminated)
            ep["x_last"], ep["valid_last"] = x2, valid2
            self.episodes.append(ep)
            self.cur = self._new_ep()

    def end_episode(self, ep_idx: int) -> None:
        if (ep_idx + 1) % self.hp["episodes_per_update"] == 0 and self.episodes:
            self.update()

    @torch.no_grad()
    def _gae(self) -> Dict[str, torch.Tensor]:
        g, lam_gae = self.hp["gamma"], self.hp["gae_lambda"]
        xs, vs, als, acts, logps, adv_r, adv_c, ret_r, ret_c = [], [], [], [], [], [], [], [], []
        for ep in self.episodes:
            v = self.critic(_t(ep["x"]), _t(ep["valid"], torch.bool)).numpy()
            if ep["terminated"]:
                v_last = np.zeros(2, dtype=np.float32)
            else:
                v_last = self.critic(_t(ep["x_last"])[None], _t(ep["valid_last"], torch.bool)[None]).numpy()[0]
            v_next = np.vstack([v[1:], v_last[None]])
            for j, sig in enumerate((ep["r"], ep["c"])):
                delta = sig + g * v_next[:, j] - v[:, j]
                adv = np.zeros_like(delta)
                run = 0.0
                for t in reversed(range(len(delta))):
                    run = delta[t] + g * lam_gae * run
                    adv[t] = run
                (adv_r if j == 0 else adv_c).append(adv)
                (ret_r if j == 0 else ret_c).append(adv + v[:, j])
            xs.append(ep["x"]); vs.append(ep["valid"]); als.append(ep["allowed"])
            acts.append(ep["a"]); logps.append(ep["logp"])
        cat = lambda arrs, dt=torch.float32: _t(np.concatenate(arrs), dt)  # noqa: E731
        return {"x": cat(xs), "valid": cat(vs, torch.bool), "allowed": cat(als, torch.bool),
                "a": cat(acts, torch.long), "logp": cat(logps), "adv_r": cat(adv_r), "adv_c": cat(adv_c),
                "ret_r": cat(ret_r), "ret_c": cat(ret_c)}

    def update(self) -> None:
        b = self._gae()
        adv = b["adv_r"]
        if self.dual is not None:
            lam = self.dual.lam
            adv = (b["adv_r"] - lam * b["adv_c"]) / (1.0 + lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(adv)
        mb = self.hp["minibatch"]
        for _ in range(self.hp["epochs"]):
            perm = torch.as_tensor(self.rng.permutation(n))
            for s in range(0, n, mb):
                i = perm[s:s + mb]
                logits = self._logits(b["x"][i], b["valid"][i], b["allowed"][i])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(b["a"][i]) - b["logp"][i])
                clip = self.hp["clip"]
                pg = -torch.min(ratio * adv[i], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[i]).mean()
                v = self.critic(b["x"][i], b["valid"][i])
                vf = F.mse_loss(v[:, 0], b["ret_r"][i]) + F.mse_loss(v[:, 1], b["ret_c"][i])
                loss = pg + self.hp["vf_coef"] * vf - self.hp["ent_coef"] * dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                         self.hp["max_grad_norm"])
                self.opt.step()
        self.episodes = []
        self.n_updates += 1


# ============================================================================ Double DQN
class Replay:
    def __init__(self, cap: int, k: int, d: int):
        self.cap, self.n, self.i = cap, 0, 0
        self.x = np.zeros((cap, k, d), np.float32)
        self.x2 = np.zeros((cap, k, d), np.float32)
        self.valid = np.zeros((cap, k), bool)
        self.valid2 = np.zeros((cap, k), bool)
        self.allowed2 = np.zeros((cap, k), bool)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.c = np.zeros(cap, np.float32)
        self.term = np.zeros(cap, np.float32)

    def add(self, x, valid, a, r, c, x2, valid2, allowed2, term):
        j = self.i
        self.x[j], self.valid[j], self.a[j], self.r[j], self.c[j] = x, valid, a, r, c
        self.x2[j], self.valid2[j], self.allowed2[j], self.term[j] = x2, valid2, allowed2, float(term)
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, rng, bs: int) -> Dict[str, torch.Tensor]:
        idx = rng.integers(0, self.n, size=bs)
        out = {k: torch.as_tensor(getattr(self, k)[idx]) for k in
               ("x", "x2", "valid", "valid2", "allowed2", "a", "r", "c", "term")}
        return out


class DDQNAgent:
    def __init__(self, in_dim: int, k: int, hp: Dict[str, Any], dual: Optional[DualVariable], seed: int,
                 total_episodes: int):
        torch.manual_seed(seed)
        self.hp, self.dual = hp, dual
        self.rng = np.random.default_rng(seed)
        self.q = SetNet(in_dim, hp["hidden"])
        self.q_tgt = copy.deepcopy(self.q)
        for p in self.q_tgt.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=hp["lr"])
        self.buf = Replay(hp["buffer"], k, in_dim)
        self.decay_eps = max(1, int(hp["eps_decay_frac"] * total_episodes))
        self.eps = hp["eps_start"]
        self.n_updates = 0

    def begin_episode(self, ep_idx: int) -> None:
        frac = min(1.0, ep_idx / self.decay_eps)
        self.eps = self.hp["eps_start"] + frac * (self.hp["eps_end"] - self.hp["eps_start"])

    @torch.no_grad()
    def act(self, x, valid, allowed, explore: bool) -> Tuple[int, float]:
        idx = np.where(allowed)[0]
        if explore and self.rng.random() < self.eps:
            return int(self.rng.choice(idx)), 0.0
        q, _ = self.q(_t(x)[None], _t(valid, torch.bool)[None])
        q = q[0, :, 0].masked_fill(~_t(allowed, torch.bool), NEG_INF)
        return int(torch.argmax(q).item()), 0.0

    def observe(self, x, valid, allowed, a, logp, r, c, x2, valid2, allowed2, terminated, truncated):
        self.buf.add(x, valid, a, r, c, x2, valid2, allowed2, terminated)
        if self.buf.n >= self.hp["warmup"]:
            for _ in range(self.hp["updates_per_step"]):
                self.update()

    def end_episode(self, ep_idx: int) -> None:
        return None

    def update(self) -> None:
        b = self.buf.sample(self.rng, self.hp["batch"])
        lam = self.dual.lam if self.dual is not None else 0.0
        q_all, _ = self.q(b["x"], b["valid"])
        q_sa = q_all[..., 0].gather(1, b["a"][:, None]).squeeze(1)
        with torch.no_grad():
            q2_online, _ = self.q(b["x2"], b["valid2"])
            a_star = q2_online[..., 0].masked_fill(~b["allowed2"], NEG_INF).argmax(1)
            q2_tgt, _ = self.q_tgt(b["x2"], b["valid2"])
            q_next = q2_tgt[..., 0].gather(1, a_star[:, None]).squeeze(1)
            y = b["r"] - lam * b["c"] + self.hp["gamma"] * (1.0 - b["term"]) * q_next
        loss = F.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.hp["max_grad_norm"])
        self.opt.step()
        with torch.no_grad():
            tau = self.hp["polyak"]
            for p, pt in zip(self.q.parameters(), self.q_tgt.parameters()):
                pt.mul_(1 - tau).add_(tau * p)
        self.n_updates += 1
