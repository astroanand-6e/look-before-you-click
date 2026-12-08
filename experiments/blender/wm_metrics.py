"""Evaluation metrics for the Blender world-model study (pure numpy, vectorised).

Everything here is deterministic given its inputs so that every number in the
paper can be regenerated from the saved prediction files. The paired bootstrap
resamples *episodes* (clusters), because transitions within an episode share a
document and are not independent.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

N_EFFECT = 5
N_BINS = 10
REFUSAL = 2
STATE_CHANGE = 1


def confusion(y: np.ndarray, yhat: np.ndarray, k: int = N_EFFECT) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    return np.bincount(np.asarray(y) * k + np.asarray(yhat), minlength=k * k).reshape(k, k)


def per_class_prf(y: np.ndarray, yhat: np.ndarray, k: int = N_EFFECT) -> Dict[str, np.ndarray]:
    cm = confusion(y, yhat, k).astype(float)
    tp = np.diag(cm)
    pred, true = cm.sum(0), cm.sum(1)
    precision = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros(k), where=true > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": true}


def macro_f1(y: np.ndarray, yhat: np.ndarray, k: int = N_EFFECT) -> float:
    """Macro-F1 over the classes present in ``y`` (absent classes are undefined, not zero)."""
    prf = per_class_prf(y, yhat, k)
    present = prf["support"] > 0
    return float(prf["f1"][present].mean()) if present.any() else float("nan")


def auroc(y_pos: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; NaN if one class is missing."""
    y = np.asarray(y_pos).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> Dict[str, Any]:
    """Equal-width reliability bins and the expected calibration error (ECE)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    idx = np.clip(np.floor(conf * n_bins).astype(int), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    s_conf = np.bincount(idx, weights=conf, minlength=n_bins)
    s_acc = np.bincount(idx, weights=correct, minlength=n_bins)
    ece = float(np.abs(s_acc - s_conf).sum() / max(len(conf), 1))
    mean_conf = np.divide(s_conf, count, out=np.full(n_bins, np.nan), where=count > 0)
    mean_acc = np.divide(s_acc, count, out=np.full(n_bins, np.nan), where=count > 0)
    return {"ece": ece, "count": count.astype(int).tolist(), "conf": _nan_list(mean_conf),
            "acc": _nan_list(mean_acc)}


def _nan_list(a: np.ndarray) -> list:
    return [None if not np.isfinite(v) else float(v) for v in a]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single-temperature scaling fitted on validation logits by grid search on NLL."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 241))
    nll = [-np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def binary_reliability(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> Dict[str, Any]:
    """Top-label reliability of a binary probability ``p`` = P(y == 1)."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    return reliability(conf, pred == np.asarray(y), n_bins)


def effect_metrics(y: np.ndarray, prob: np.ndarray, ctype: np.ndarray, rev: np.ndarray, p_rev: np.ndarray,
                   delta: Optional[np.ndarray] = None, p_delta: Optional[np.ndarray] = None,
                   prob_cal: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Full metric bundle for one model on one evaluation split.

    ``p_rev`` is the predicted probability that the action is *reversible*; the
    reversibility AUROC scores the detection of irreversible actions (positive class)."""
    y = np.asarray(y).astype(int)
    yhat = prob.argmax(1)
    prf = per_class_prf(y, yhat)
    conf = prob.max(1)
    rel = reliability(conf, yhat == y)
    out: Dict[str, Any] = {
        "n": int(len(y)), "accuracy": float((yhat == y).mean()), "macro_f1": macro_f1(y, yhat),
        "per_class": {k: v.tolist() for k, v in prf.items()}, "confusion": confusion(y, yhat).tolist(),
        "ece": rel["ece"], "reliability": rel,
        "refusal": {"precision": float(prf["precision"][REFUSAL]), "recall": float(prf["recall"][REFUSAL]),
                    "f1": float(prf["f1"][REFUSAL]), "support": int(prf["support"][REFUSAL]),
                    "auroc": auroc(y == REFUSAL, prob[:, REFUSAL])},
        "per_ctype_macro_f1": {},
    }
    for c in sorted(set(np.asarray(ctype).tolist())):
        m = np.asarray(ctype) == c
        out["per_ctype_macro_f1"][c] = {"n": int(m.sum()), "macro_f1": macro_f1(y[m], yhat[m])}
    if prob_cal is not None:
        out["ece_temperature_scaled"] = reliability(prob_cal.max(1), prob_cal.argmax(1) == y)["ece"]
    irr = np.asarray(rev) == 0
    sc = y == STATE_CHANGE
    out["rev"] = {"auroc_all": auroc(irr, 1 - p_rev), "auroc_state_change": auroc(irr[sc], 1 - p_rev[sc]),
                  "n_irreversible": int(irr.sum()), "n_state_change": int(sc.sum()),
                  "ece": binary_reliability(1 - irr.astype(int), p_rev)["ece"]}
    if delta is not None and p_delta is not None:
        aucs = [auroc(delta[:, j] == 1, p_delta[:, j]) for j in range(delta.shape[1])]
        out["delta_auroc"] = [None if not np.isfinite(a) else float(a) for a in aucs]
        finite = [a for a in aucs if np.isfinite(a)]
        out["delta_auroc_macro"] = float(np.mean(finite)) if finite else None
    return out


# --------------------------------------------------------------------------- #
# Paired cluster bootstrap                                                     #
# --------------------------------------------------------------------------- #
def cluster_bootstrap(stat: Callable[[np.ndarray], float], clusters: np.ndarray, n_boot: int = 2000,
                      seed: int = 0) -> Dict[str, Any]:
    """Bootstrap a paired statistic by resampling clusters (episodes) with replacement.

    ``stat(idx)`` must evaluate *both* compared models on the same sample indices
    and return their difference, so the resampling is paired by construction. The
    two-sided p-value is the percentile-bootstrap estimate 2*min(P(d<=0), P(d>=0))."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == c)[0] for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    observed = float(stat(np.arange(len(clusters))))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        draws[b] = stat(np.concatenate([members[i] for i in pick]))
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0:
        return {"diff": observed, "ci95": [None, None], "p_value": None, "n_boot": 0, "n_clusters": len(uniq)}
    p = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    return {"diff": observed, "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "p_value": p, "n_boot": int(len(draws)), "n_clusters": int(len(uniq))}


def seed_mean_stat(metric: Callable[[np.ndarray, Any], float], preds_a: Sequence[Any],
                   preds_b: Sequence[Any]) -> Callable[[np.ndarray], float]:
    """Paired statistic on sample indices ``idx``: mean over seeds of metric(idx, A_seed)
    minus mean over seeds of metric(idx, B_seed)."""
    def stat(idx: np.ndarray) -> float:
        a = np.mean([metric(idx, p) for p in preds_a])
        b = np.mean([metric(idx, p) for p in preds_b])
        return float(a - b)
    return stat
