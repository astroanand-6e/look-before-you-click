"""Train and evaluate action-conditioned world models on the real-Blender transitions.

Factorial: arms {A0_action, A1_ax_tree, A2_pixels, A3_pixels_ax, A4_oracle} x history
H in {0, 4} x seeds {0..4}, on experiments/data/blender_transitions.npz written by
experiments/blender/collect_blender_data.py. Splits (from the collector): train / val /
test are episode-disjoint draws of the training families; heldout_gate and
heldout_scene are unseen gate / scene families.

Per run: AdamW, class-weighted cross-entropy (effect) + BCE (reversible) + 0.5 BCE
(Delta-s), early stopping on validation loss, one temperature fitted on validation.
Outputs:
  experiments/results/blender_wm_runs/<arm>_H<h>_s<seed>.{json,npz}   metrics / predictions
  experiments/checkpoints/blender_wm/<arm>_H<h>_s<seed>.pt              model
  experiments/results/blender_wm_results.json                          aggregate
The aggregate holds mean/std over seeds, pooled reliability bins, summed confusion
matrices and paired episode-cluster bootstrap comparisons with Holm-adjusted p-values.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "blender"))

from wm_data import ARM_FIELDS, ARMS, EVAL_SPLITS, DeviceData, load_transitions, split_indices  # noqa: E402
from wm_metrics import (auroc, cluster_bootstrap, effect_metrics, fit_temperature, macro_f1,  # noqa: E402
                        per_class_prf, reliability, seed_mean_stat, softmax)
from wm_model import PIXEL_ARMS, WorldModel  # noqa: E402
from log_format import scrub  # noqa: E402

DATA = os.path.join(HERE, "data", "blender_transitions.npz")
DATA_SUMMARY = os.path.join(HERE, "data", "blender_summary.json")
RUNS = os.path.join(HERE, "results", "blender_wm_runs")
CKPT = os.path.join(HERE, "checkpoints", "blender_wm")
RESULTS = os.path.join(HERE, "results", "blender_wm_results.json")
LR_PIXELS, LR_OTHER, WEIGHT_DECAY = 5e-4, 1e-3, 1e-4
BATCH, DELTA_WEIGHT, LATENCY_SAMPLES, LATENCY_WARMUP = 128, 0.5, 110, 10
STATE_CHANGE, REFUSAL = 1, 2
SPLITS_OUT = ("val",) + EVAL_SPLITS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _class_weights(y: np.ndarray, k: int = 5) -> np.ndarray:
    n = np.bincount(y, minlength=k).astype(float)
    w = np.where(n > 0, np.sqrt(n.sum() / (k * np.maximum(n, 1.0))), 0.0)
    return w / w[n > 0].mean()


def _loss(out: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    return (F.cross_entropy(out["effect"], tgt["effect"], weight=w)
            + F.binary_cross_entropy_with_logits(out["rev"], tgt["rev"])
            + DELTA_WEIGHT * F.binary_cross_entropy_with_logits(out["delta"], tgt["delta"]))


@torch.no_grad()
def _predict(model: WorldModel, dd: DeviceData, idx: np.ndarray, device: torch.device, bs: int = 256):
    model.eval()
    outs: Dict[str, List[np.ndarray]] = {"effect": [], "rev": [], "delta": []}
    for s in range(0, len(idx), bs):
        cur, hist, valid, _ = dd.batch(torch.as_tensor(idx[s:s + bs], device=device))
        o = model(cur, hist, valid)
        for k in outs:
            outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def _val_loss(pred: Dict[str, np.ndarray], y: np.ndarray, rev: np.ndarray) -> float:
    logp = np.log(softmax(pred["effect"]) + 1e-12)[np.arange(len(y)), y]
    p = np.clip(_sigmoid(pred["rev"]), 1e-7, 1 - 1e-7)
    return float(-logp.mean() - (rev * np.log(p) + (1 - rev) * np.log(1 - p)).mean())


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def _latency(model: WorldModel, dd: DeviceData, idx: np.ndarray, device: torch.device) -> Dict[str, Any]:
    """Single-action forward latency (batch 1) on the training device; excludes screen capture."""
    model.eval()
    times = []
    for i in idx[:LATENCY_SAMPLES]:
        cur, hist, valid, _ = dd.batch(torch.as_tensor([int(i)], device=device))
        _sync(device)
        t = time.perf_counter()
        model(cur, hist, valid)
        _sync(device)
        times.append((time.perf_counter() - t) * 1e3)
    t = np.asarray(times[LATENCY_WARMUP:])
    return {"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90)), "n": int(len(t)),
            "device": str(device)}


def _device(arm: str, choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    use_mps = arm in PIXEL_ARMS and torch.backends.mps.is_available()
    return torch.device("mps" if use_mps else "cpu")


def run_one(arm: str, horizon: int, seed: int, d: Dict[str, np.ndarray], splits: Dict[str, np.ndarray],
            args: argparse.Namespace) -> Dict[str, Any]:
    tag = f"{arm}_H{horizon}_s{seed}"
    device = _device(arm, args.device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dd = DeviceData(d, ARM_FIELDS[arm], horizon, device)
    model = WorldModel(arm, horizon, d["act"].shape[1], d["ax"].shape[1], d["orc"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PIXELS if arm in PIXEL_ARMS else LR_OTHER,
                            weight_decay=WEIGHT_DECAY)
    tr = splits["train"]
    w = torch.tensor(_class_weights(d["effect"][tr].astype(int)), dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    y_val, r_val = d["effect"][splits["val"]].astype(int), d["rev"][splits["val"]].astype(float)
    best, best_epoch, bad, best_state, curve = np.inf, -1, 0, None, []
    t0 = time.time()
    for epoch in range(args.max_epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        total = 0.0
        for s in range(0, len(perm), BATCH):
            cur, hist, valid, tgt = dd.batch(torch.as_tensor(perm[s:s + BATCH], device=device))
            loss = _loss(model(cur, hist, valid), tgt, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(cur["act"])
        vl = _val_loss(_predict(model, dd, splits["val"], device), y_val, r_val)
        curve.append({"epoch": epoch, "train_loss": total / len(perm), "val_loss": vl})
        if vl < best - 1e-4:
            best, best_epoch, bad = vl, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    train_s = time.time() - t0
    preds = {s: _predict(model, dd, splits[s], device) for s in SPLITS_OUT}
    temperature = fit_temperature(preds["val"]["effect"], y_val)
    metrics, arrays = {}, {}
    for s in SPLITS_OUT:
        idx, p = splits[s], preds[s]
        metrics[s] = effect_metrics(d["effect"][idx], softmax(p["effect"]), d["ctype"][idx], d["rev"][idx],
                                    _sigmoid(p["rev"]), d["delta"][idx], _sigmoid(p["delta"]),
                                    softmax(p["effect"], temperature))
        arrays.update({f"{s}_idx": idx, f"{s}_logits": p["effect"].astype(np.float32),
                       f"{s}_prev": _sigmoid(p["rev"]).astype(np.float32),
                       f"{s}_pdelta": _sigmoid(p["delta"]).astype(np.float32)})
    run = {"tag": tag, "arm": arm, "horizon": horizon, "seed": seed, "device": str(device),
           "max_epochs": args.max_epochs, "patience": args.patience,
           "n_params": int(sum(p.numel() for p in model.parameters())), "best_epoch": best_epoch,
           "epochs_run": len(curve), "train_s": round(train_s, 1), "temperature": temperature,
           "curve": curve, "latency": _latency(model, dd, splits["test"], device), "metrics": metrics}
    model.save(os.path.join(CKPT, f"{tag}.pt"), {"temperature": temperature})
    np.savez_compressed(os.path.join(RUNS, f"{tag}.npz"), **arrays)
    with open(os.path.join(RUNS, f"{tag}.json"), "w") as f:
        json.dump(run, f, indent=1)
    m = metrics["test"]
    print(f"[wm] {tag} {device} epochs={len(curve)} best={best_epoch} {train_s:.0f}s test macroF1={m['macro_f1']:.3f} "
          f"refusalF1={m['refusal']['f1']:.3f} revAUROC(sc)={m['rev']['auroc_state_change']:.3f}", flush=True)
    return run


# --------------------------------------------------------------------------- #
# Aggregation                                                                  #
# --------------------------------------------------------------------------- #
SCALARS = {
    "macro_f1": lambda m: m["macro_f1"], "accuracy": lambda m: m["accuracy"], "ece": lambda m: m["ece"],
    "ece_temperature_scaled": lambda m: m.get("ece_temperature_scaled"),
    "refusal_f1": lambda m: m["refusal"]["f1"], "refusal_recall": lambda m: m["refusal"]["recall"],
    "refusal_precision": lambda m: m["refusal"]["precision"], "refusal_auroc": lambda m: m["refusal"]["auroc"],
    "rev_auroc_all": lambda m: m["rev"]["auroc_all"], "rev_auroc_state_change": lambda m: m["rev"]["auroc_state_change"],
    "rev_ece": lambda m: m["rev"]["ece"], "delta_auroc_macro": lambda m: m.get("delta_auroc_macro"),
}
COMPARISONS: List[Tuple[Tuple[str, int], Tuple[str, int]]] = [((a, 4), (a, 0)) for a in ARMS] + [
    ((a, h), (b, h)) for h in (0, 4) for a, b in (("A2_pixels", "A1_ax_tree"), ("A3_pixels_ax", "A2_pixels"),
                                                   ("A4_oracle", "A3_pixels_ax"), ("A3_pixels_ax", "A0_action"),
                                                   ("A1_ax_tree", "A0_action"))]


def _mean_std(values: List[float]) -> Dict[str, Any]:
    v = [x for x in values if x is not None and np.isfinite(x)]
    return {"mean": float(np.mean(v)) if v else None, "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
            "n": len(v), "values": values}


def _holm(pvals: List[float]) -> List[float]:
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def _boot_metric(kind: str, y: np.ndarray, rev: np.ndarray):
    def metric(idx: np.ndarray, pred: Dict[str, np.ndarray]) -> float:
        if kind == "macro_f1":
            return macro_f1(y[idx], pred["logits"][idx].argmax(1))
        if kind == "refusal_f1":
            return float(per_class_prf(y[idx], pred["logits"][idx].argmax(1))["f1"][REFUSAL])
        sc = y[idx] == STATE_CHANGE
        return auroc(rev[idx][sc] == 0, 1.0 - pred["prev"][idx][sc])
    return metric


def training_termination(runs: List[Dict[str, Any]], patience: int) -> Dict[str, Any]:
    """How each run's training ended, read from its own record.

    Early stopping breaks after ``patience`` epochs without a validation improvement, so
    ``epochs_run - 1 - best_epoch`` (epochs after the best one) reaches the patience exactly
    when early stopping fired; a run that ended sooner after its best epoch hit the epoch cap.
    """
    capped = sorted(r["tag"] for r in runs if r["epochs_run"] - 1 - r["best_epoch"] < r.get("patience", patience))
    return {"rule": "early stopping on validation loss", "patience": patience, "n_runs": len(runs),
            "n_early_stopped": len(runs) - len(capped), "stopped_by_epoch_cap": capped,
            "max_epochs_run": max((r["epochs_run"] for r in runs), default=None)}


def portable_config(args: argparse.Namespace) -> Dict[str, Any]:
    """The CLI configuration as recorded in the results: run-control flags dropped, paths repo-relative."""
    kept = {k: v for k, v in vars(args).items() if k not in ("no_train", "no_aggregate", "skip_existing")}
    return scrub(kept, HERE, os.path.dirname(HERE))


def aggregate(d: Dict[str, np.ndarray], args: argparse.Namespace) -> Dict[str, Any]:
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RUNS, "*.json")))]
    groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in runs:
        groups.setdefault((r["arm"], r["horizon"]), []).append(r)
    preds = {k: [dict(np.load(os.path.join(RUNS, f"{r['tag']}.npz"))) for r in sorted(v, key=lambda r: r["seed"])]
             for k, v in groups.items()}
    out: Dict[str, Any] = {"configs": {}, "comparisons": [],
                           "training_termination": training_termination(runs, args.patience)}
    for (arm, h), rs in sorted(groups.items()):
        cfg = {"arm": arm, "horizon": h, "seeds": sorted(r["seed"] for r in rs),
               "train_s": _mean_std([r["train_s"] for r in rs]), "epochs_run": _mean_std([r["epochs_run"] for r in rs]),
               "latency_median_ms": _mean_std([r["latency"]["median_ms"] for r in rs]),
               "n_params": rs[0]["n_params"], "splits": {}}
        for s in SPLITS_OUT:
            ms = [r["metrics"][s] for r in rs]
            entry = {name: _mean_std([f(m) for m in ms]) for name, f in SCALARS.items()}
            ctypes = sorted(ms[0]["per_ctype_macro_f1"])
            entry["per_ctype_macro_f1"] = {c: {**_mean_std([m["per_ctype_macro_f1"][c]["macro_f1"] for m in ms]),
                                               "n": ms[0]["per_ctype_macro_f1"][c]["n"]} for c in ctypes}
            entry["confusion_sum"] = np.sum([m["confusion"] for m in ms], axis=0).tolist()
            pooled = preds[(arm, h)]
            logits = np.concatenate([p[f"{s}_logits"] for p in pooled])
            y = np.concatenate([d["effect"][p[f"{s}_idx"]] for p in pooled]).astype(int)
            prob = softmax(logits)
            entry["reliability_pooled"] = reliability(prob.max(1), prob.argmax(1) == y)
            cfg["splits"][s] = entry
        out["configs"][f"{arm}_H{h}"] = cfg
    for s in EVAL_SPLITS:
        for kind in ("macro_f1", "refusal_f1", "rev_auroc_state_change"):
            family = []
            for a, b in COMPARISONS:
                if a not in preds or b not in preds:
                    continue
                pa, pb = preds[a], preds[b]
                idx = pa[0][f"{s}_idx"]
                if any(not np.array_equal(p[f"{s}_idx"], idx) for p in pa + pb):
                    raise RuntimeError(f"misaligned predictions for {a} vs {b} on {s}")
                y, rev = d["effect"][idx].astype(int), d["rev"][idx].astype(int)
                fa = [{"logits": p[f"{s}_logits"], "prev": p[f"{s}_prev"]} for p in pa]
                fb = [{"logits": p[f"{s}_logits"], "prev": p[f"{s}_prev"]} for p in pb]
                res = cluster_bootstrap(seed_mean_stat(_boot_metric(kind, y, rev), fa, fb), d["episode"][idx],
                                        n_boot=args.n_boot, seed=0)
                family.append({"a": f"{a[0]}_H{a[1]}", "b": f"{b[0]}_H{b[1]}", "split": s, "metric": kind, **res})
            ps = [c["p_value"] if c["p_value"] is not None else 1.0 for c in family]
            for c, adj in zip(family, _holm(ps) if ps else []):
                c["p_holm"] = adj
            out["comparisons"].extend(family)
    return out


def _hardware() -> Dict[str, Any]:
    def sysctl(key: str):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    mem = sysctl("hw.memsize")
    return {"cpu": sysctl("machdep.cpu.brand_string"), "ram_gb": round(int(mem) / 2**30, 1) if mem else None,
            "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "mps_available": torch.backends.mps.is_available()}


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--history", default="0,4")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-train", action="store_true", help="only aggregate existing runs")
    ap.add_argument("--no-aggregate", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.cpu_threads)
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    d = load_transitions(args.data)
    splits = split_indices(d)
    t0 = time.time()
    if not args.no_train:
        for arm in args.arms.split(","):
            if arm not in ARM_FIELDS:
                raise SystemExit(f"unknown arm {arm}")
            for h in (int(x) for x in args.history.split(",")):
                for seed in (int(x) for x in args.seeds.split(",")):
                    if args.skip_existing and os.path.exists(os.path.join(RUNS, f"{arm}_H{h}_s{seed}.json")):
                        continue
                    run_one(arm, h, seed, d, splits, args)
    if args.no_aggregate:
        return
    agg = aggregate(d, args)
    with open(DATA_SUMMARY) as f:
        data_summary = json.load(f)
    result = {
        "script": "experiments/train_blender_wm.py", "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": portable_config(args),
        "hyperparameters": {"lr_pixels": LR_PIXELS, "lr_other": LR_OTHER, "weight_decay": WEIGHT_DECAY,
                            "batch": BATCH, "delta_weight": DELTA_WEIGHT, "loss": "class-weighted CE + BCE + 0.5 BCE",
                            "early_stopping": "validation loss", "calibration": "temperature fitted on val"},
        "data": {"path": os.path.relpath(args.data, os.path.dirname(HERE)), "md5": _md5(args.data),
                 "collector": data_summary.get("script"), "collector_config": data_summary.get("config"),
                 "n_transitions": int(len(d["effect"])), "split_sizes": {k: int(len(v)) for k, v in splits.items()},
                 "effect_counts_by_split": {k: np.bincount(d["effect"][v].astype(int), minlength=5).tolist()
                                            for k, v in splits.items()}},
        "effect_names": ["no_op", "state_change", "refusal", "dialog", "navigation"],
        "hardware": _hardware(), "aggregate_wall_s": round(time.time() - t0, 1), **agg,
    }
    with open(RESULTS, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[wm] wrote {os.path.relpath(RESULTS, HERE)} ({len(agg['configs'])} configs, "
          f"{len(agg['comparisons'])} comparisons)")


if __name__ == "__main__":
    main()
