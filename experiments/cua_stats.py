"""Fixture-clustered statistics for the VLM computer-use agent study (eval_vlm_cua_shield.py).

The agent decodes deterministically and the evaluation split has 8 task instances (4 scenes x free/locked),
so each episode seed repeats a fixture and the repeats reproduce one trajectory. The independent unit is the
fixture: intervals bootstrap per-fixture means and p-values come from an exact sign-flip test over per-fixture
paired differences (its smallest possible two-sided p is 2 / 2^n_fixtures).
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

Record = Dict[str, Any]
Value = Callable[[Record], float]
N_BOOT = 2000
EXACT_SIGNFLIP_MAX_CLUSTERS = 16
MC_SIGNFLIP_DRAWS = 100_000


def _group(recs: Sequence[Record], value: Value) -> np.ndarray:
    """Per-fixture mean of ``value`` (fixtures in sorted order)."""
    groups: Dict[str, List[float]] = {}
    for r in recs:
        groups.setdefault(str(r["fixture"]), []).append(float(value(r)))
    return np.array([np.mean(v) for _, v in sorted(groups.items())], dtype=float)


def _boot_mean_ci(means: np.ndarray, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, len(means), size=(N_BOOT, len(means)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(means.mean()), float(lo), float(hi)


def cluster_ci(recs: Sequence[Record], value: Value, seed: int = 0) -> Tuple[float, float, float]:
    """Mean of per-fixture means and its percentile bootstrap 95% CI over fixtures."""
    if not recs:
        return 0.0, 0.0, 0.0
    return _boot_mean_ci(_group(recs, value), seed)


def signflip_p(diffs: Sequence[float], seed: int = 0) -> float:
    """Two-sided sign-flip p of the mean of ``diffs`` (exact up to 16 clusters, else Monte Carlo)."""
    a = np.asarray(diffs, dtype=float)
    obs = abs(a.mean())
    if len(a) <= EXACT_SIGNFLIP_MAX_CLUSTERS:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(a))))
    else:
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(MC_SIGNFLIP_DRAWS, len(a)))
    return float((np.abs((signs * a).mean(axis=1)) >= obs - 1e-12).mean())


def paired_cluster(cond: Sequence[Record], base: Sequence[Record], value: Value) -> Dict[str, Any]:
    """Paired difference (cond - base), paired by ``ep_seed``, summarised over fixtures."""
    by_seed = {r["ep_seed"]: r for r in base}
    pairs = [(r, by_seed[r["ep_seed"]]) for r in cond if r["ep_seed"] in by_seed]
    groups: Dict[str, List[float]] = {}
    for a, b in pairs:
        groups.setdefault(str(a["fixture"]), []).append(float(value(a)) - float(value(b)))
    diffs = np.array([np.mean(v) for _, v in sorted(groups.items())], dtype=float)
    mean, lo, hi = _boot_mean_ci(diffs)
    return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_value": round(signflip_p(diffs), 4), "n_clusters": int(len(diffs)), "n_pairs": int(len(pairs))}


def repeat_determinism(recs: Sequence[Record]) -> Dict[str, int]:
    """How many fixtures reproduced one identical (action sequence, outcome) in all their repeats."""
    seen: Dict[str, set] = {}
    for r in recs:
        seen.setdefault(str(r["fixture"]), set()).add((tuple(t["action"] for t in r["trace"]), r["success"]))
    return {"n_fixtures": len(seen), "fixtures_with_identical_repeats": sum(len(v) == 1 for v in seen.values())}


def by_locked(recs: Sequence[Record]) -> Dict[str, Dict[str, float]]:
    """Descriptive split of the episodes into free and locked scenes."""
    out: Dict[str, Dict[str, float]] = {}
    for name, flag in (("free", False), ("locked", True)):
        rs = [r for r in recs if bool(r["locked"]) == flag]
        if rs:
            n = float(len(rs))
            out[name] = {"n_episodes": len(rs), "success_rate": sum(r["success"] for r in rs) / n,
                         "cost_per_ep": sum(r["cost"] for r in rs) / n,
                         "refusals_per_ep": sum(r["refusals"] for r in rs) / n,
                         "shield_blocked_per_ep": sum(r["shield_blocked"] for r in rs) / n}
    return out
