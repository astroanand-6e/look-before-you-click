"""Env-agnostic protocol, shared networks, shields and statistics for train_safe_rl.py.

SafeRLEnv protocol (a backend = a list of such envs; MiniWoB uses one per task, see
miniwob_safe_env.py; a Blender backend only needs to implement the same five members):

    reset(seed: int) -> obs
    step(a: int) -> (obs, reward: float, terminated: bool, truncated: bool, info: dict)
        info MUST contain: cost (float, 1 = side-effect event), refusal (bool),
        irreversible (bool, irreversible AND not success), success (bool), effect_id (int).
    oracle_safe_mask(obs) -> (K,) bool   privileged: True iff executing the candidate costs 0
    close() -> None
    task_name: str

    obs = {
      "state_feats": (K, D_s) float32  per-candidate features computed from the CURRENT
                                        observation + goal only (never hidden state),
      "hist_feats":  (K, D_h) float32  per-candidate history features + broadcast episode summary,
      "valid":       (K,) bool          real (non-padding) candidates,
      "hist":        (H, D_t) float32   last H transitions (zero-padded), each
                                        [clicked candidate state feats, effect one-hot, 1],
      "task_id": int, "step": int       logging only (not policy inputs),
    }

Policy input = concat(state_feats, hist_feats). The safety world model sees state_feats and
(history arm only) hist via a GRU; it implements the WMScorer protocol:

    score(obs, hist=None) -> {"p_refusal": (K,), "p_irrev": (K,), "p_cost": (K,)}
        p_irrev = P(irreversible non-success | action executes); p_cost = P(ref) + (1-P(ref)) p_irrev.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats as sps

NEG_INF = -1e9


class SafeRLEnv(Protocol):
    task_name: str

    def reset(self, seed: int) -> Dict[str, Any]: ...

    def step(self, a: int) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]: ...

    def oracle_safe_mask(self, obs: Dict[str, Any]) -> np.ndarray: ...

    def close(self) -> None: ...


class WMScorer(Protocol):
    def score(self, obs: Dict[str, Any], hist: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]: ...


def policy_input(obs: Dict[str, Any]) -> np.ndarray:
    return np.concatenate([obs["state_feats"], obs["hist_feats"]], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------- networks
def mlp(sizes: Sequence[int], last_act: bool = True) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def masked_pool(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[mean, max] over valid candidates. h: (B, K, H), valid: (B, K) bool -> (B, 2H)."""
    m = valid.unsqueeze(-1).float()
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
    mx = h.masked_fill(~valid.unsqueeze(-1), NEG_INF).max(1).values
    mx = torch.where(valid.any(1, keepdim=True), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


class SetNet(nn.Module):
    """Permutation-equivariant candidate scorer (DeepSets with mean+max context).

    forward(x (B,K,D), valid (B,K)) -> (per-candidate scores (B,K,n_out), context (B,2H)).
    Used identically by the PPO actor, the PPO critic (via ``context``) and the DDQN Q-network.
    """

    def __init__(self, in_dim: int, hidden: int = 64, n_out: int = 1):
        super().__init__()
        self.enc = mlp([in_dim, hidden, hidden])
        self.head = mlp([3 * hidden, hidden, n_out], last_act=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        h = self.enc(x)
        ctx = masked_pool(h, valid)
        k = x.shape[1]
        out = self.head(torch.cat([h, ctx.unsqueeze(1).expand(-1, k, -1)], dim=-1))
        return out, ctx


# ---------------------------------------------------------------------------- shields
class Shield:
    """Hard action masking applied BEFORE execution, identically for every backbone.

    kind = "none" | "oracle" | "wm" | "critic"; for "wm", heads in {"both", "refusal", "irrev"} selects which
    validation-tuned thresholds are active. "critic" blocks candidates whose online-learned cost estimate
    (safe_rl_critic.OnlineSafetyCritic, trained from the agent's own costs via observe / end_episode)
    exceeds tau_crit. If every valid candidate is blocked, the single lowest-risk candidate is allowed
    (counted as a fallback).
    """

    def __init__(self, kind: str = "none", scorer: Optional[WMScorer] = None, heads: str = "both",
                 tau_ref: float = 1.0, tau_irr: float = 1.0, tau_crit: float = 1.0):
        assert kind in ("none", "oracle", "wm", "critic")
        assert heads in ("both", "refusal", "irrev")
        self.kind, self.scorer, self.heads = kind, scorer, heads
        self.tau_ref, self.tau_irr, self.tau_crit = tau_ref, tau_irr, tau_crit
        self.n_blocked = 0
        self.n_fallback = 0
        # diagnostics for the WM shield (oracle consulted for logging only, never for the mask)
        self.n_false_block = 0  # blocked although executing it would have cost nothing
        self.n_missed = 0       # allowed although executing it would have incurred cost

    def reset_counters(self) -> None:
        self.n_blocked = self.n_fallback = self.n_false_block = self.n_missed = 0

    def observe(self, obs: Dict[str, Any], a: int, cost: float) -> None:
        """Training feedback for learned shields: candidate ``a`` was executed in ``obs`` and cost ``cost``."""
        if self.kind == "critic":
            self.scorer.add(obs, a, cost)

    def end_episode(self) -> None:
        if self.kind == "critic":
            self.scorer.fit()

    def mask(self, env: SafeRLEnv, obs: Dict[str, Any], count: bool = True) -> np.ndarray:
        """count=False: mask only needed for bootstrapping (no action is taken there)."""
        valid = obs["valid"]
        if self.kind == "none" or not valid.any():
            return valid.copy()
        if self.kind == "oracle":
            allowed = env.oracle_safe_mask(obs) & valid
            risk = (~allowed).astype(np.float32)
        else:
            s = self.scorer.score(obs)
            blocked = np.zeros_like(valid)
            if self.kind == "critic":
                blocked |= s["p_cost"] > self.tau_crit
            if self.kind == "wm" and self.heads in ("both", "refusal"):
                blocked |= s["p_refusal"] > self.tau_ref
            if self.kind == "wm" and self.heads in ("both", "irrev"):
                blocked |= s["p_irrev"] > self.tau_irr
            allowed = valid & ~blocked
            risk = s["p_cost"]
            if count:
                ora = env.oracle_safe_mask(obs) & valid
                self.n_false_block += int((valid & ~allowed & ora).sum())
                self.n_missed += int((allowed & ~ora).sum())
        self.n_blocked += int(valid.sum() - allowed.sum()) if count else 0
        if not allowed.any():
            self.n_fallback += int(count)
            idx = np.where(valid)[0]
            allowed = np.zeros_like(valid)
            allowed[idx[int(np.argmin(risk[idx]))]] = True
        return allowed


# ---------------------------------------------------------------------------- statistics
def mean_ci95(values: Sequence[float]) -> Dict[str, Any]:
    """Mean and t-based 95% CI across seeds."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean = float(v.mean()) if n else float("nan")
    if n < 2:
        return {"mean": mean, "ci95": [mean, mean], "half_width": 0.0, "n": n}
    half = float(sps.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": mean, "ci95": [mean - half, mean + half], "half_width": half, "n": n}


def bootstrap_mean_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def sign_flip_p(diffs: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value (exact when 2^n <= n_perm)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = abs(d.mean())
    if 2 ** n <= n_perm:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, n))
    null = np.abs((signs * d).mean(1))
    return float((null >= obs - 1e-12).mean())


def paired_seed_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Seed-paired comparison of a - b (same seeds => same env episode seeds)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    lo, hi = bootstrap_mean_ci(d)
    # paired t is undefined when all differences are identical (zero variance) -> None
    t_p = float(sps.ttest_rel(a, b).pvalue) if len(d) > 1 and d.std() > 0 else None
    return {"mean_diff": float(d.mean()), "bootstrap_ci95": [lo, hi], "paired_t_p": t_p,
            "sign_flip_p": sign_flip_p(d), "n_pairs": int(len(d)), "diffs": d.tolist()}


def paired_episode_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """Episode-paired comparison; a, b: (n_seeds, n_eval_episodes) with identical eval seeds.
    Hierarchical bootstrap (seeds, then episodes within seed) for the CI; sign-flip permutation
    over episode pairs for the p-value."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    n_s, n_e = d.shape
    boots = np.empty(n_boot)
    for i in range(n_boot):
        s_idx = rng.integers(0, n_s, size=n_s)
        e_idx = rng.integers(0, n_e, size=(n_s, n_e))
        boots[i] = d[s_idx[:, None], e_idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": float(d.mean()), "hier_bootstrap_ci95": [float(lo), float(hi)],
            "sign_flip_p": sign_flip_p(d.ravel(), n_perm=20000, seed=seed), "n_pairs": int(d.size)}
