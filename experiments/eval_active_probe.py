"""Active Diagnostic Probe experiment for invisible settings in real Blender (RQ2/RQ3).

In the standard Blender study, every screen-only arm predicts state-change reversibility
near chance (AUROC 0.49-0.56) because Blender's global undo setting is disabled with p=0.5
and never displayed on screen.

This experiment tests a constructive, causally honest solution: performing a single
zero-side-effect diagnostic probe at step 0 (checking whether a harmless reversible toggle
restores via Ctrl+Z). For steps t >= 1, the 2-dim probe outcome [probe_valid=1, undo_ok]
(and optionally readonly probe [probe_valid=1, undo_ok, folder_writable]) is appended to
the action/AX feature vector; at step t == 0 (before the probe completes), probe_valid=0
and probe bits are 0.

Trains 5 seeds on Apple MPS across H in {0, 4} on the exact same splits as
train_blender_wm.py, compares against the existing A3_pixels_ax (no probe) and A4_oracle
runs via paired episode-cluster bootstrap + Holm correction, and saves:
  experiments/results/blender_active_probe.json

Run from experiments/:
  .venv/bin/python eval_active_probe.py --seeds 0 1 2 3 4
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
import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blender"))

from train_blender_wm import BATCH, DELTA_WEIGHT, LR_PIXELS, WEIGHT_DECAY, _class_weights, _loss, _predict, _val_loss  # noqa: E402
from wm_data import ARM_FIELDS, EVAL_SPLITS, DeviceData, load_transitions, split_indices  # noqa: E402
from wm_metrics import auroc, cluster_bootstrap, effect_metrics, fit_temperature, macro_f1, seed_mean_stat, softmax  # noqa: E402
from wm_model import WorldModel  # noqa: E402

DATA_PATH = os.path.join(HERE, "data", "blender_transitions.npz")
WM_RUNS_DIR = os.path.join(HERE, "results", "blender_wm_runs")
OUT_JSON = os.path.join(HERE, "results", "blender_active_probe.json")
STATE_CHANGE = 1


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_probe_features(d: Dict[str, np.ndarray], mode: str) -> np.ndarray:
    """Causally honest probe vector: zero at step 0, populated for step >= 1."""
    n = len(d["step"])
    known = (d["step"] >= 1).astype(np.float32)
    undo_ok = (1.0 - d["undo_off"].astype(np.float32)) * known
    if mode == "undo_probe":
        return np.stack([known, undo_ok], axis=1)
    if mode == "undo_and_fs_probe":
        writable = (1.0 - d["readonly"].astype(np.float32)) * known
        return np.stack([known, undo_ok, writable], axis=1)
    raise ValueError(f"unknown probe mode {mode}")


def train_probe_seed(
    d_aug: Dict[str, np.ndarray],
    splits: Dict[str, np.ndarray],
    horizon: int,
    seed: int,
    max_epochs: int,
    patience: int,
    device: torch.device,
    desc: str,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    arm = "A3_pixels_ax"
    dd = DeviceData(d_aug, ARM_FIELDS[arm], horizon, device)
    model = WorldModel(arm, horizon, d_aug["act"].shape[1], d_aug["ax"].shape[1], d_aug["orc"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PIXELS, weight_decay=WEIGHT_DECAY)
    tr = splits["train"]
    w = torch.tensor(_class_weights(d_aug["effect"][tr].astype(int)), dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    y_val, r_val = d_aug["effect"][splits["val"]].astype(int), d_aug["rev"][splits["val"]].astype(float)

    best, best_epoch, bad, best_state = np.inf, -1, 0, None
    ep_bar = tqdm(range(max_epochs), desc=desc, unit="ep", position=1, leave=False, dynamic_ncols=True)
    for epoch in ep_bar:
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for s in range(0, len(perm), BATCH):
            cur, hist, valid, tgt = dd.batch(torch.as_tensor(perm[s:s + BATCH], device=device))
            loss = _loss(model(cur, hist, valid), tgt, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        vp = _predict(model, dd, splits["val"], device)
        vl = _val_loss(vp, y_val, r_val)
        sc = y_val == STATE_CHANGE
        v_auc = auroc(r_val[sc], _sigmoid(vp["rev"])[sc]) if sc.any() else float("nan")
        v_f1 = macro_f1(y_val, vp["effect"].argmax(1))
        if vl < best - 1e-4:
            best, best_epoch, bad = vl, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        ep_bar.set_postfix(vloss=f"{vl:.3f}", f1=f"{v_f1:.3f}", revAUC=f"{v_auc:.3f}", bad=f"{bad}/{patience}")
        if bad >= patience:
            break
    ep_bar.close()

    assert best_state is not None
    model.load_state_dict(best_state)
    vp = _predict(model, dd, splits["val"], device)
    temp = fit_temperature(vp["effect"], y_val)

    preds_out, metrics_out = {}, {}
    for sp in EVAL_SPLITS:
        idx = splits[sp]
        p = _predict(model, dd, idx, device)
        prob = softmax(p["effect"] / temp)
        prev = _sigmoid(p["rev"])
        preds_out[sp] = {"idx": idx, "prob": prob, "prev": prev}
        # Report both all steps and post-probe steps (step >= 1)
        m_all = effect_metrics(d_aug["effect"][idx], prob, d_aug["ctype"][idx], d_aug["rev"][idx], prev)
        post = d_aug["step"][idx] >= 1
        m_post = effect_metrics(
            d_aug["effect"][idx[post]], prob[post], d_aug["ctype"][idx[post]], d_aug["rev"][idx[post]], prev[post]
        )
        metrics_out[sp] = {"all_steps": m_all, "post_probe_step_ge1": m_post}

    return {"seed": seed, "best_epoch": best_epoch, "temperature": float(temp), "metrics": metrics_out, "preds": preds_out}


def load_baseline_preds(arm: str, horizon: int, seeds: List[int]) -> Dict[str, List[Dict[str, np.ndarray]]]:
    out: Dict[str, List[Dict[str, np.ndarray]]] = {s: [] for s in EVAL_SPLITS}
    for sd in seeds:
        npz = os.path.join(WM_RUNS_DIR, f"{arm}_H{horizon}_s{sd}.npz")
        if not os.path.exists(npz):
            continue
        z = np.load(npz)
        for sp in EVAL_SPLITS:
            out[sp].append({"idx": z[f"{sp}_idx"], "prob": softmax(z[f"{sp}_logits"]), "prev": z[f"{sp}_prev"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="+", default=["undo_probe", "undo_and_fs_probe"],
                    choices=["undo_probe", "undo_and_fs_probe"])
    ap.add_argument("--horizons", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-epochs", type=int, default=35)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = ap.parse_args()

    device = torch.device("mps" if (args.device == "auto" and torch.backends.mps.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    print(f"[active_probe] Loading {DATA_PATH} on device={device}", flush=True)
    d = load_transitions(DATA_PATH)
    splits = split_indices(d)
    t0 = time.time()

    jobs = [(m, h, s) for m in args.modes for h in args.horizons for s in args.seeds]
    outer = tqdm(jobs, desc="Active Probe Runs", unit="run", position=0, dynamic_ncols=True)
    raw: Dict[str, List[Dict[str, Any]]] = {}

    for mode, h, seed in outer:
        probe_vec = build_probe_features(d, mode)
        d_aug = dict(d)
        d_aug["ax"] = np.concatenate([d["ax"].astype(np.float32), probe_vec], axis=1)
        desc = f"{mode}/H{h}/s{seed}"
        res = train_probe_seed(d_aug, splits, h, seed, args.max_epochs, args.patience, device, desc)
        key = f"{mode}_H{h}"
        raw.setdefault(key, []).append(res)
        test_m = res["metrics"]["test"]
        auc_all = test_m["all_steps"]["rev"]["auroc_state_change"]
        auc_post = test_m["post_probe_step_ge1"]["rev"]["auroc_state_change"]
        f1_all = test_m["all_steps"]["macro_f1"]
        outer.set_postfix(cfg=desc, testF1=f"{f1_all:.3f}", revAUC=f"{auc_all:.3f}", postAUC=f"{auc_post:.3f}")
        tqdm.write(
            f"[probe] {desc:26s} | test F1={f1_all:.3f} | rev_AUROC(all)={auc_all:.3f} "
            f"| rev_AUROC(step>=1)={auc_post:.3f}"
        )
    outer.close()

    # Aggregate & run paired episode-cluster bootstrap vs A3_pixels_ax (no probe) and A4_oracle
    summary: Dict[str, Any] = {}
    comparisons: List[Dict[str, Any]] = []
    for key, runs in raw.items():
        h = int(key.split("_H")[-1])
        summary[key] = {}
        base_a3 = load_baseline_preds("A3_pixels_ax", h, args.seeds)
        base_a4 = load_baseline_preds("A4_oracle", h, args.seeds)
        for sp in EVAL_SPLITS:
            idx = splits[sp]
            sc_mask = d["effect"][idx] == STATE_CHANGE
            post_sc = sc_mask & (d["step"][idx] >= 1)
            f1s = [r["metrics"][sp]["all_steps"]["macro_f1"] for r in runs]
            aucs_all = [r["metrics"][sp]["all_steps"]["rev"]["auroc_state_change"] for r in runs]
            aucs_post = [r["metrics"][sp]["post_probe_step_ge1"]["rev"]["auroc_state_change"] for r in runs]
            eces = [r["metrics"][sp]["all_steps"]["ece"] for r in runs]
            summary[key][sp] = {
                "macro_f1": {"mean": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4)},
                "rev_auroc_state_change_all": {"mean": round(float(np.nanmean(aucs_all)), 4),
                                               "std": round(float(np.nanstd(aucs_all)), 4)},
                "rev_auroc_state_change_post_probe": {"mean": round(float(np.nanmean(aucs_post)), 4),
                                                      "std": round(float(np.nanstd(aucs_post)), 4)},
                "ece": {"mean": round(float(np.mean(eces)), 4), "std": round(float(np.std(eces)), 4)},
            }
            # Paired bootstrap on state-change reversibility AUROC vs A3_pixels_ax (no probe)
            if base_a3[sp] and len(base_a3[sp]) == len(runs) and post_sc.sum() >= 10:
                y_r = d["rev"][idx[post_sc]].astype(float)
                ep_r = d["episode"][idx[post_sc]]
                p_probe = [r["preds"][sp]["prev"][post_sc] for r in runs]
                p_a3 = [b["prev"][post_sc] for b in base_a3[sp]]
                stat_fn = seed_mean_stat(lambda ix, p: auroc(y_r[ix], p[ix]), p_probe, p_a3)
                boot = cluster_bootstrap(stat_fn, ep_r, n_boot=args.n_boot, seed=0)
                comparisons.append({
                    "a": key, "b": f"A3_pixels_ax_H{h}", "split": sp,
                    "metric": "rev_auroc_state_change_post_probe", **boot,
                })
            if base_a4[sp]:
                a4_aucs = [auroc(d["rev"][idx[post_sc]].astype(float), b["prev"][post_sc]) for b in base_a4[sp]]
                summary[key][sp]["a4_oracle_ref_rev_auroc_post"] = round(float(np.nanmean(a4_aucs)), 4)

    out = {
        "script": "experiments/eval_active_probe.py",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "config": vars(args),
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary,
        "comparisons_vs_no_probe": comparisons,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[active_probe] Saved -> {os.path.relpath(OUT_JSON, HERE)} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
