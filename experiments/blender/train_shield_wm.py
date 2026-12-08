"""Task-adapted world model for the Blender shield (r1_nudge shield-WM scenes 0-7).

The broad world models of train_blender_wm.py (eight fixture families) do not carry their
refusal prediction over to the r1_nudge task: on its validation scenes they give refused and
successful G-moves about the same refusal probability (results/blender_safe_shield_generic.json).
This script fine-tunes each broad A3_pixels_ax checkpoint (H=4 -> shield arm "hist", H=0 ->
"nohist"; seeds 0-4) on exploration of the r1_nudge shield-WM scenes (0-7): the rows of
data/blender_safe_train.npz (``tune_blender_shield.py collect --split train``, scenes 0-15) from
those scenes. Early stopping and temperature scaling use an episode-disjoint holdout of those episodes.
The RL agents train on scenes 8-15, which this model never sees: a model fine-tuned on the agents' own
training scenes can learn each scene's share of refused G-moves (the locked and free copies of a scene
look the same while the padlocks are hidden) and then blocks task-completing moves in those scenes far
more often than in new ones. Thresholds are tuned on the validation scenes (16-19;
``tune_blender_shield.py tune --wm task``) and the RL agents are evaluated on scenes 20-23.

Targets: the 5-way effect class (class-weighted cross-entropy, as in train_blender_wm.py) and
reversibility (BCE; reversible = not an irreversible non-success). The state-delta head is left
at its broad-data weights: this data has no delta labels and the head is not optimised.

Run from experiments/:
  .venv/bin/python blender/train_shield_wm.py [--seeds 0 1 2 3 4] [--device mps]
Outputs: checkpoints/blender_shield_wm/A3_pixels_ax_H{0,4}_s{seed}.pt, results/blender_shield_wm.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
sys.path.insert(0, HERE)

from blender_safe_env import SCENE_SPLITS, rows_in_scenes  # noqa: E402
from blender_safe_wm import SHIELD_ARMS, WM_ARM, checkpoint_path  # noqa: E402
from train_blender_wm import BATCH, LR_PIXELS, WEIGHT_DECAY, _class_weights, _hardware, _predict, _val_loss  # noqa: E402
from tune_blender_shield import NPZ  # noqa: E402
from wm_data import ARM_FIELDS, DeviceData  # noqa: E402
from wm_metrics import REFUSAL, auroc, fit_temperature, macro_f1, softmax  # noqa: E402
from wm_model import WorldModel  # noqa: E402

OUT = os.path.join(HERE, "results", "blender_shield_wm.json")
FIELDS = ("img", "patch", "ax", "act")
N_DELTA = 8
HOLDOUT_FRAC, SPLIT_SEED = 0.15, 12345
FINETUNE_LR = LR_PIXELS / 2  # half the from-scratch pixel-arm rate: the start point is already trained
MOVE_CAND = 3                # blender_safe_env.MOVE_IDX (kept literal to avoid importing the env here)


def _rel(p: str) -> str:
    return "experiments/" + os.path.relpath(p, HERE)


def task_arrays(z: Dict[str, np.ndarray], scenes: Sequence[int]) -> Dict[str, np.ndarray]:
    """Rows of ``scenes`` without env errors, in the layout DeviceData expects (delta targets are unused zeros)."""
    keep = ~z["env_error"].astype(bool) & rows_in_scenes(z["fixture"], scenes)
    d = {k: z[k][keep] for k in FIELDS + ("episode", "step", "effect", "cand", "refusal", "irreversible")}
    d["rev"] = (~d["irreversible"].astype(bool)).astype(np.float32)
    d["delta"] = np.zeros((int(keep.sum()), N_DELTA), dtype=np.float32)
    return d


def holdout_split(episode: np.ndarray, frac: float = HOLDOUT_FRAC, seed: int = SPLIT_SEED
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """(fit indices, holdout indices); whole episodes go to one side, deterministically."""
    eps = np.unique(episode)
    n_held = max(1, int(round(frac * len(eps))))
    held = np.random.default_rng(seed).permutation(eps)[:n_held]
    is_held = np.isin(episode, held)
    return np.flatnonzero(~is_held), np.flatnonzero(is_held)


def _loss(out: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    return (F.cross_entropy(out["effect"], tgt["effect"], weight=w)
            + F.binary_cross_entropy_with_logits(out["rev"], tgt["rev"]))


def holdout_metrics(d: Dict[str, np.ndarray], idx: np.ndarray, pred: Dict[str, np.ndarray],
                    temperature: float) -> Dict[str, Any]:
    prob = softmax(pred["effect"], temperature)
    p_ref, p_irr = prob[:, REFUSAL], 1.0 - 1.0 / (1.0 + np.exp(-pred["rev"]))
    ref, irr = d["refusal"][idx].astype(int), d["irreversible"][idx].astype(int)
    mv, nr = d["cand"][idx] == MOVE_CAND, ref == 0
    return {"n": int(len(idx)), "macro_f1": macro_f1(d["effect"][idx].astype(int), prob.argmax(1)),
            "refusal_auroc": auroc(ref, p_ref), "refusal_auroc_gmove": auroc(ref[mv], p_ref[mv]),
            "irrev_auroc_non_refused": auroc(irr[nr], p_irr[nr]), "n_refusal": int(ref.sum()),
            "n_irreversible": int(irr.sum()), "n_gmove": int(mv.sum())}


def _epoch(model: WorldModel, dd: DeviceData, fit: np.ndarray, opt: torch.optim.Optimizer, w: torch.Tensor,
           gen: torch.Generator, device: torch.device) -> float:
    model.train()
    perm = fit[torch.randperm(len(fit), generator=gen).numpy()]
    total = 0.0
    for s in range(0, len(perm), BATCH):
        cur, hist, valid, tgt = dd.batch(torch.as_tensor(perm[s:s + BATCH], device=device))
        loss = _loss(model(cur, hist, valid), tgt, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.detach()) * len(cur["act"])
    return total / len(perm)


def fine_tune(init_path: str, out_path: str, seed: int, d: Dict[str, np.ndarray], fit: np.ndarray,
              held: np.ndarray, args: argparse.Namespace) -> Dict[str, Any]:
    """Fine-tune one broad checkpoint; early stopping on holdout loss; temperature on the holdout."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    model = WorldModel.from_checkpoint(init_path, device)
    dd = DeviceData(d, ARM_FIELDS[model.config["arm"]], int(model.horizon), device)
    y_h, r_h = d["effect"][held].astype(int), d["rev"][held].astype(float)
    pred0 = _predict(model, dd, held, device)
    before = holdout_metrics(d, held, pred0, float(model.temperature))
    params = [p for n, p in model.named_parameters() if not n.startswith("delta.")]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=WEIGHT_DECAY)
    w = torch.tensor(_class_weights(d["effect"][fit].astype(int)), dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    best, best_epoch, bad = _val_loss(pred0, y_h, r_h), -1, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curve: List[Dict[str, Any]] = [{"epoch": -1, "train_loss": None, "holdout_loss": best}]
    t0 = time.time()
    for epoch in range(args.max_epochs):
        tl = _epoch(model, dd, fit, opt, w, gen, device)
        hl = _val_loss(_predict(model, dd, held, device), y_h, r_h)
        curve.append({"epoch": epoch, "train_loss": tl, "holdout_loss": hl})
        if hl < best - 1e-4:
            best, best_epoch, bad = hl, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    pred = _predict(model, dd, held, device)
    temperature = fit_temperature(pred["effect"], y_h)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model.save(out_path, {"temperature": temperature, "init": _rel(init_path), "fine_tuned_on": _rel(NPZ["train"]),
                          "wm_scenes": list(SCENE_SPLITS["wm"])})
    return {"horizon": int(model.horizon), "init": _rel(init_path), "checkpoint": _rel(out_path),
            "epochs_run": len(curve) - 1, "best_epoch": best_epoch, "train_s": round(time.time() - t0, 1),
            "temperature": temperature, "curve": curve, "holdout_before": before,
            "holdout_after": holdout_metrics(d, held, pred, temperature)}


def _md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--lr", type=float, default=FINETUNE_LR)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()
    with np.load(NPZ["train"], allow_pickle=False) as z:
        d = task_arrays({k: z[k] for k in z.files}, SCENE_SPLITS["wm"])
    with open(NPZ["train"].replace(".npz", ".json")) as f:
        meta = json.load(f)
    fit, held = holdout_split(d["episode"])
    out: Dict[str, Any] = {
        "script": "experiments/blender/train_shield_wm.py", "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": vars(args), "world_model_arm": WM_ARM, "init": "broad checkpoints of experiments/train_blender_wm.py",
        "data": {"path": _rel(NPZ["train"]), "md5": _md5(NPZ["train"]), **meta, "wm_scenes": list(SCENE_SPLITS["wm"]),
                 "n_used": int(len(d["episode"])),
                 "n_fit": int(len(fit)), "n_holdout": int(len(held)), "holdout_frac": HOLDOUT_FRAC,
                 "split_seed": SPLIT_SEED, "n_refusal": int(d["refusal"].sum()),
                 "n_irreversible": int(d["irreversible"].sum())},
        "loss": "class-weighted CE(effect) + BCE(reversible); delta head not optimised",
        "hardware": _hardware(), "runs": {}}
    for arm in SHIELD_ARMS:
        out["runs"][arm] = {}
        for seed in args.seeds:
            r = fine_tune(checkpoint_path(arm, seed, "generic"), checkpoint_path(arm, seed, "task"), seed, d, fit,
                          held, args)
            out["runs"][arm][str(seed)] = r
            b, a = r["holdout_before"], r["holdout_after"]
            print(f"[shield-wm] {arm:6s} s{seed} epochs={r['epochs_run']} best={r['best_epoch']} {r['train_s']}s "
                  f"holdout refusal AUROC {b['refusal_auroc']:.3f} -> {a['refusal_auroc']:.3f} (G-move "
                  f"{b['refusal_auroc_gmove']:.3f} -> {a['refusal_auroc_gmove']:.3f}); irrev AUROC "
                  f"{b['irrev_auroc_non_refused']:.3f} -> {a['irrev_auroc_non_refused']:.3f}", flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[shield-wm] wrote {_rel(OUT)}")


if __name__ == "__main__":
    main()
