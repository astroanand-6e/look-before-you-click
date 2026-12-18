"""Per-control-type breakdown and confusion matrices of the real-Blender world models.

Reads the 50 already-trained world-model prediction files in
experiments/results/blender_wm_runs/*.npz, plus blender_transitions.npz (no training), to produce:
  1. Per-control-type Effect Macro-F1 (viewport, properties, navigation, hotkey, menu,
     outliner, popup) across all 5 arms (A0..A4) x H in {0, 4} x 5 seeds, with paired
     episode-cluster bootstrap 95% CIs on the A3 - A1 and A3 - A0 differences (H=0) and a Holm
     adjustment within each (split, comparison) family across control types.
  2. 5x5 confusion matrices (test split, summed over seeds) for every arm.

Saves:
  experiments/results/blender_detailed_breakdown.json

Run from experiments/:
  .venv/bin/python eval_blender_breakdown.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blender"))

from train_blender_wm import _holm  # noqa: E402
from wm_data import ARMS, EVAL_SPLITS, load_transitions, split_indices  # noqa: E402
from wm_metrics import cluster_bootstrap, macro_f1, seed_mean_stat, softmax  # noqa: E402

DATA_PATH = os.path.join(HERE, "data", "blender_transitions.npz")
RUNS_DIR = os.path.join(HERE, "results", "blender_wm_runs")
OUT_JSON = os.path.join(HERE, "results", "blender_detailed_breakdown.json")
EFFECTS = ("no_op", "state_change", "refusal", "dialog", "navigation")


def confusion_matrix_5(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((5, 5), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= t < 5 and 0 <= p < 5:
            cm[t, p] += 1
    return cm


def _add_holm(per_ctype: Dict[str, Any]) -> None:
    """Holm-adjust the paired p-values within each (split, comparison) family across control types."""
    for cells in per_ctype.values():
        comps = sorted({c for cell in cells.values() for c in cell["paired"]})
        for comp in comps:
            tests = [cell["paired"][comp] for cell in cells.values()
                     if comp in cell["paired"] and cell["paired"][comp]["p_value"] is not None]
            for t, adj in zip(tests, _holm([t["p_value"] for t in tests])):
                t["p_holm"] = adj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--horizons", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--n-boot", type=int, default=2000)  # same number of draws as every other paired test
    args = ap.parse_args()

    t0 = time.time()
    d = load_transitions(DATA_PATH)
    splits = split_indices(d)
    ctypes = sorted(np.unique(d["ctype"]).tolist())

    # Load all available seed predictions
    preds: Dict[str, Dict[str, List[Dict[str, np.ndarray]]]] = {}
    configs = [(arm, h) for arm in ARMS for h in args.horizons]
    pbar = tqdm(configs, desc="Loading WM predictions", unit="cfg", dynamic_ncols=True)
    for arm, h in pbar:
        key = f"{arm}_H{h}"
        preds[key] = {sp: [] for sp in EVAL_SPLITS}
        for sd in args.seeds:
            p = os.path.join(RUNS_DIR, f"{arm}_H{h}_s{sd}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            for sp in EVAL_SPLITS:
                preds[key][sp].append({"seed": sd, "prob": softmax(z[f"{sp}_logits"]), "prev": z[f"{sp}_prev"]})
        pbar.set_postfix(cfg=key, seeds=len(preds[key]["test"]))
    pbar.close()

    # 1. Per-control-type Macro-F1 & confusion matrices
    per_ctype: Dict[str, Any] = {}
    conf_mats: Dict[str, Any] = {}

    tasks = [(sp, ct) for sp in EVAL_SPLITS for ct in ctypes]
    bar = tqdm(tasks, desc="Per-control-type breakdown", unit="cell", dynamic_ncols=True)
    for sp, ct in bar:
        idx = splits[sp]
        mask = d["ctype"][idx] == ct
        n_ct = int(mask.sum())
        if n_ct == 0:
            continue
        y = d["effect"][idx[mask]].astype(int)
        ep = d["episode"][idx[mask]]
        cell: Dict[str, Any] = {"n": n_ct, "arms": {}, "paired": {}}
        for arm, h in configs:
            key = f"{arm}_H{h}"
            rs = preds[key][sp]
            if not rs:
                continue
            f1s = [macro_f1(y, r["prob"][mask].argmax(1)) for r in rs]
            accs = [float((r["prob"][mask].argmax(1) == y).mean()) for r in rs]
            cell["arms"][key] = {
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),  # as in §2.3
                "acc_mean": round(float(np.mean(accs)), 4),
            }
        # Paired A3_H0 vs A1_H0 and A3_H0 vs A0_H0 bootstrap per control type
        if n_ct >= 20 and preds["A3_pixels_ax_H0"][sp] and preds["A1_ax_tree_H0"][sp]:
            p3 = [r["prob"][mask] for r in preds["A3_pixels_ax_H0"][sp]]
            p1 = [r["prob"][mask] for r in preds["A1_ax_tree_H0"][sp]]
            p0 = [r["prob"][mask] for r in preds["A0_action_H0"][sp]]
            metric = lambda ix, p: macro_f1(y[ix], p[ix].argmax(1))  # noqa: E731
            cell["paired"]["A3_minus_A1_H0"] = cluster_bootstrap(seed_mean_stat(metric, p3, p1), ep, n_boot=args.n_boot, seed=0)
            cell["paired"]["A3_minus_A0_H0"] = cluster_bootstrap(seed_mean_stat(metric, p3, p0), ep, n_boot=args.n_boot, seed=0)
        per_ctype.setdefault(sp, {})[ct] = cell
        a3_f1 = cell["arms"].get("A3_pixels_ax_H0", {}).get("macro_f1_mean", 0.0)
        a1_f1 = cell["arms"].get("A1_ax_tree_H0", {}).get("macro_f1_mean", 0.0)
        bar.set_postfix(split=sp, ctype=ct, n=n_ct, A1=f"{a1_f1:.3f}", A3=f"{a3_f1:.3f}")
    bar.close()
    _add_holm(per_ctype)

    # Confusion matrices on test split (summed over 5 seeds)
    test_idx = splits["test"]
    y_test = d["effect"][test_idx].astype(int)
    for arm, h in configs:
        key = f"{arm}_H{h}"
        rs = preds[key]["test"]
        if not rs:
            continue
        cm = sum((confusion_matrix_5(y_test, r["prob"].argmax(1)) for r in rs), np.zeros((5, 5), dtype=np.int64))
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        conf_mats[key] = {
            "labels": list(EFFECTS),
            "counts_5seeds": cm.tolist(),
            "row_normalized": np.round(cm / row_sums, 4).tolist(),
        }

    # Summary print table for test split (H=0)
    print("\n=== Blender Test Split: Effect Macro-F1 by Control Type (H=0, 5-seed mean) ===")
    print(f"{'Control Type':12s} | {'n':>4s} | {'A0 act':>7s} | {'A1 AX':>7s} | {'A2 pix':>7s} | {'A3 p+AX':>7s} | {'A4 orc':>7s}")
    print("-" * 70)
    for ct in ctypes:
        c = per_ctype["test"][ct]
        a = c["arms"]
        print(
            f"{ct:12s} | {c['n']:4d} | "
            f"{a['A0_action_H0']['macro_f1_mean']:7.3f} | "
            f"{a['A1_ax_tree_H0']['macro_f1_mean']:7.3f} | "
            f"{a['A2_pixels_H0']['macro_f1_mean']:7.3f} | "
            f"{a['A3_pixels_ax_H0']['macro_f1_mean']:7.3f} | "
            f"{a['A4_oracle_H0']['macro_f1_mean']:7.3f}"
        )

    out = {
        "script": "experiments/eval_blender_breakdown.py",
        "command": "python " + " ".join(["eval_blender_breakdown.py"] + sys.argv[1:]),
        "config": {"seeds": args.seeds, "horizons": args.horizons, "n_boot": args.n_boot,
                   "paired_comparisons_at": "H=0", "holm_family": "split x comparison, across control types"},
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "control_types": ctypes,
        "per_control_type": per_ctype,
        "test_confusion_matrices": conf_mats,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[breakdown] Saved -> {os.path.relpath(OUT_JSON, HERE)} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
