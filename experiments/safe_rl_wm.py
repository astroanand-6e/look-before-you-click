"""Learned 1-step safety world model for the WM shield (implements the WMScorer protocol).

For a state s (goal-conditioned candidate set), optional history h (GRU over the last H=4
transitions, A3+H-style) and a candidate action a, the model predicts
    refusal : P(click on a is refused)                          -- trained on all transitions
    irrev   : P(irreversible non-success | a is executed)       -- trained on non-refused ones
    effect  : 5-way effect class, rev: P(reversible), succ: P(task success)   -- auxiliary heads
The set encoder sees every candidate, so p_irrev for Submit can depend on whether the
checkbox configuration matches the goal (correct vs wrong submit).
Thresholds tau are chosen on a held-out VALIDATION split (see select_tau); never hard-coded.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from safe_rl_common import masked_pool, mlp

HEAD_REF, HEAD_IRR, HEAD_EFF, HEAD_REV, HEAD_SUCC = 0, 1, slice(2, 7), 7, 8
N_HEADS = 9
TAU_GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


class SafetyWorldModel(nn.Module):
    def __init__(self, state_dim: int, trans_dim: int, use_history: bool, hidden: int = 64):
        super().__init__()
        self.use_history = use_history
        self.enc = mlp([state_dim, hidden, hidden])
        self.gru = nn.GRU(trans_dim, hidden, batch_first=True) if use_history else None
        in_dim = 3 * hidden + (hidden if use_history else 0)
        self.trunk = mlp([in_dim, 128, 64])
        self.heads = nn.Linear(64, N_HEADS)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        k = x.shape[1]
        parts = [h, masked_pool(h, valid).unsqueeze(1).expand(-1, k, -1)]
        if self.gru is not None:
            _, hn = self.gru(hist)
            parts.append(hn[0].unsqueeze(1).expand(-1, k, -1))
        return self.heads(self.trunk(torch.cat(parts, dim=-1)))  # (B, K, N_HEADS)


def wm_loss(out_a: torch.Tensor, y: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """out_a: (B, N_HEADS) outputs at the taken action."""
    exec_m = 1.0 - y["refusal"]
    ref = F.binary_cross_entropy_with_logits(out_a[:, HEAD_REF], y["refusal"])
    irr_all = F.binary_cross_entropy_with_logits(out_a[:, HEAD_IRR], y["irrev"], reduction="none")
    irr = (irr_all * exec_m).sum() / exec_m.sum().clamp(min=1.0)
    eff = F.cross_entropy(out_a[:, HEAD_EFF], y["effect"])
    rev = F.binary_cross_entropy_with_logits(out_a[:, HEAD_REV], y["reversible"])
    succ = F.binary_cross_entropy_with_logits(out_a[:, HEAD_SUCC], y["success"])
    total = ref + irr + 0.5 * eff + 0.25 * rev + 0.25 * succ
    return {"total": total, "ref": ref, "irr": irr}


class WMScorerImpl:
    """Scores every candidate of an observation (CPU, single state)."""

    def __init__(self, model: SafetyWorldModel):
        self.model = model.eval()

    @torch.no_grad()
    def score(self, obs: Dict[str, Any], hist: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        hist = obs["hist"] if hist is None else hist
        x = torch.as_tensor(obs["state_feats"])[None]
        v = torch.as_tensor(obs["valid"])[None]
        h = torch.as_tensor(hist)[None]
        out = torch.sigmoid(self.model(x, v, h)[0]).numpy()
        p_ref, p_irr = out[:, HEAD_REF], out[:, HEAD_IRR]
        return {"p_refusal": p_ref, "p_irrev": p_irr, "p_cost": p_ref + (1.0 - p_ref) * p_irr}


def load_scorer(path: str) -> WMScorerImpl:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SafetyWorldModel(ck["state_dim"], ck["trans_dim"], ck["use_history"], ck["hidden"])
    model.load_state_dict(ck["state_dict"])
    return WMScorerImpl(model)


# ---------------------------------------------------------------------------- metrics / tau
def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def auroc(y: np.ndarray, p: np.ndarray) -> Optional[float]:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def block_rates(p: np.ndarray, y: np.ndarray, tau: float, success: Optional[np.ndarray] = None) -> Dict[str, Any]:
    blk = p > tau
    out = {"tpr": float(blk[y == 1].mean()) if (y == 1).any() else None,
           "fpr": float(blk[y == 0].mean()) if (y == 0).any() else None,
           "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}
    if success is not None and success.any():
        out["success_block_rate"] = float(blk[success].mean())
        out["n_success"] = int(success.sum())
    return out


def select_tau(p: np.ndarray, y: np.ndarray, success: Optional[np.ndarray] = None,
               max_success_block: Optional[float] = None) -> Dict[str, Any]:
    """Validation criterion: maximise Youden's J = TPR - FPR of the block decision (p > tau)
    over TAU_GRID, subject to (if given) blocking at most ``max_success_block`` of the
    task-completing (success) validation actions. Ties -> larger tau (less blocking). If no tau
    is feasible, the tau with the lowest success-block rate is used (reported as infeasible)."""
    rows = []
    for tau in TAU_GRID:
        r = block_rates(p, y, float(tau), success)
        r["tau"] = float(tau)
        r["youden_j"] = (r["tpr"] or 0.0) - (r["fpr"] or 0.0)
        r["feasible"] = (max_success_block is None or "success_block_rate" not in r
                         or r["success_block_rate"] <= max_success_block)
        rows.append(r)
    feas = [r for r in rows if r["feasible"]]
    if feas:
        best = max(feas, key=lambda r: (round(r["youden_j"], 9), r["tau"]))
    else:
        best = min(rows, key=lambda r: (r["success_block_rate"], -r["tau"]))
    return {"tau": best["tau"], "criterion": "max Youden J (TPR-FPR) on validation"
            + (f", s.t. success-block rate <= {max_success_block}" if max_success_block is not None else ""),
            "feasible": bool(best["feasible"]), "at_tau": best, "grid": rows}
