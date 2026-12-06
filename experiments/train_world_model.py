"""Train and evaluate action-conditioned GUI world models (RQ1, RQ2, RQ3).

Arms:
  A1: accessibility tree only
  A2: pixels only
  A3: pixels + tree
  A4: pixels + tree + oracle (upper bound)

Each arm is trained with and without interaction history (H=4), across 3 seeds.
Also evaluates baselines: majority_class, keyword_heuristic, per_element_frequency.

Saves:
  experiments/results/world_model_results.json
  experiments/checkpoints/wm_A3_hist_seed0.pt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from env_wrapper import CONTROL_TYPES, EFFECT_NAMES, EFFECT_TO_ID, IMG_H, IMG_W, SUBMIT_KW

ARMS = ["A1_tree", "A2_pixels", "A3_pixels_tree", "A4_oracle"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(labels[mask].mean())
            conf = float(probs[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 500,
    seed: int = 123,
) -> Tuple[float, float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = float(metric_fn(y_true, y_pred))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(y_true[idx], y_pred[idx]))
            if not np.isnan(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def safe_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(y_true)
    if len(labels) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def make_click_map(coords: np.ndarray, h: int = IMG_H, w: int = IMG_W) -> np.ndarray:
    """Create (1, H, W) Gaussian attention map centered at normalized click (cx, cy)."""
    cx = float(coords[0]) * (w - 1)
    cy = float(coords[1]) * (h - 1)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    g = np.exp(-d2 / (2.0 * 4.5 ** 2))
    return g[None, :, :].astype(np.float32)


def extract_click_patch(img_chw: np.ndarray, coords: np.ndarray, patch_size: int = 24) -> np.ndarray:
    """Extract a (3, patch_size, patch_size) local RGB patch centered at click coords."""
    _, h, w = img_chw.shape
    cx = int(np.clip(round(float(coords[0]) * (w - 1)), 0, w - 1))
    cy = int(np.clip(round(float(coords[1]) * (h - 1)), 0, h - 1))
    r = patch_size // 2
    padded = np.pad(img_chw, ((0, 0), (r, r), (r, r)), mode="edge")
    return padded[:, cy:cy + patch_size, cx:cx + patch_size].astype(np.float32)


class TransitionDataset(Dataset):
    def __init__(self, data: Dict[str, np.ndarray], indices: np.ndarray, include_pixels: bool = True):
        self.indices = indices
        self.include_pixels = include_pixels
        tree_all = data["tree"]
        oracle_all = data["oracle"]
        a_idx_all = data["action_idx"]
        coords_all = data["action_coords"]
        nc_all = data["n_cands"]

        # Precompute compact tensors for fast GPU training
        n = len(indices)
        self.tree_f = np.zeros((n, 62), dtype=np.float32)
        self.oracle_f = np.zeros((n, 42), dtype=np.float32)
        self.coords = coords_all[indices].astype(np.float32)
        self.history = data["history"][indices].astype(np.float32)
        self.effect_id = data["effect_id"][indices].astype(np.int64)
        self.reversible = data["reversible"][indices].astype(np.float32)
        self.state_delta = data["state_delta"][indices].astype(np.float32)
        self.control_type_id = data["control_type_id"][indices].astype(np.int64)

        if include_pixels:
            self.pix = np.zeros((n, 4, IMG_H, IMG_W), dtype=np.float32)
            self.patch = np.zeros((n, 3, 24, 24), dtype=np.float32)
        else:
            self.pix = None
            self.patch = None

        for k, idx in enumerate(indices):
            idx = int(idx)
            tr = tree_all[idx]
            orc = oracle_all[idx]
            ai = min(int(a_idx_all[idx]), tr.shape[0] - 1)
            nc = max(int(nc_all[idx]), 1)
            co = coords_all[idx]
            self.tree_f[k] = np.concatenate([tr[ai], tr[:nc].mean(0), tr[:nc].max(0), co], axis=0)
            self.oracle_f[k] = np.concatenate([orc[ai], orc[:nc].mean(0), orc[:nc].max(0)], axis=0)
            if include_pixels:
                rgb = data["img"][idx].transpose(2, 0, 1).astype(np.float32) / 255.0
                self.pix[k] = np.concatenate([rgb, make_click_map(co)], axis=0)
                self.patch[k] = extract_click_patch(rgb, co, 24)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        pix = self.pix[i] if self.include_pixels else np.zeros((1,), dtype=np.float32)
        patch = self.patch[i] if self.include_pixels else np.zeros((1,), dtype=np.float32)
        return (
            torch.from_numpy(self.tree_f[i]),
            torch.from_numpy(self.oracle_f[i]),
            torch.from_numpy(pix),
            torch.from_numpy(patch),
            torch.from_numpy(self.coords[i]),
            torch.from_numpy(self.history[i]),
            int(self.effect_id[i]),
            float(self.reversible[i]),
            float(self.state_delta[i]),
            int(self.control_type_id[i]),
        )


class GUIWorldModel(nn.Module):
    def __init__(self, arm: str, use_history: bool):
        super().__init__()
        self.arm = arm
        self.use_history = use_history
        self.use_tree = arm in ("A1_tree", "A3_pixels_tree", "A4_oracle")
        self.use_pixels = arm in ("A2_pixels", "A3_pixels_tree", "A4_oracle")
        self.use_oracle = arm == "A4_oracle"

        in_dim = 0
        if self.use_tree:
            self.tree_enc = nn.Sequential(
                nn.Linear(62, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(128, 128),
                nn.ReLU(),
            )
            in_dim += 128

        if self.use_pixels:
            self.pix_conv = nn.Sequential(
                nn.Conv2d(4, 24, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm2d(24),
                nn.ReLU(),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AvgPool2d(kernel_size=3, stride=3),
            )
            self.patch_conv = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(),
                nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.pix_fc = nn.Sequential(
                nn.Linear(64 * 9 + 32 * 4 + 2, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.15),
            )
            in_dim += 128

        if self.use_oracle:
            self.oracle_enc = nn.Sequential(
                nn.Linear(42, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            in_dim += 64

        if self.use_history:
            self.hist_gru = nn.GRU(input_size=10, hidden_size=64, batch_first=True)
            in_dim += 64

        self.fusion = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.effect_head = nn.Linear(128, 5)
        self.rev_head = nn.Linear(128, 1)
        self.delta_head = nn.Linear(128, 1)

    def forward(self, tree_feat, oracle_feat, pix, patch, coords, hist):
        parts = []
        if self.use_tree:
            parts.append(self.tree_enc(tree_feat))
        if self.use_pixels:
            h_p = self.pix_conv(pix).flatten(1)
            h_c = self.patch_conv(patch).flatten(1)
            parts.append(self.pix_fc(torch.cat([h_p, h_c, coords], dim=1)))
        if self.use_oracle:
            parts.append(self.oracle_enc(oracle_feat))
        if self.use_history:
            _, h_n = self.hist_gru(hist)
            parts.append(h_n.squeeze(0))
        z = self.fusion(torch.cat(parts, dim=1))
        return self.effect_head(z), self.rev_head(z).squeeze(-1), self.delta_head(z).squeeze(-1)


def evaluate_predictions(
    eff_true: np.ndarray,
    eff_pred: np.ndarray,
    rev_true: np.ndarray,
    rev_prob: np.ndarray,
    delta_true: np.ndarray,
    delta_pred: np.ndarray,
    ctrl_ids: np.ndarray,
) -> Dict[str, Any]:
    f1_pt, f1_lo, f1_hi = bootstrap_ci(eff_true, eff_pred, safe_macro_f1)
    auc_pt, auc_lo, auc_hi = bootstrap_ci(rev_true, rev_prob, safe_auroc)
    ece = compute_ece(rev_prob, rev_true)
    delta_mae = float(np.abs(delta_true - delta_pred).mean()) if len(delta_true) > 0 else 0.0

    per_ctrl = {}
    for cid, cname in enumerate(CONTROL_TYPES):
        m = ctrl_ids == cid
        if m.sum() == 0:
            continue
        cf1, clo, chi = bootstrap_ci(eff_true[m], eff_pred[m], safe_macro_f1)
        cauc, ca_lo, ca_hi = bootstrap_ci(rev_true[m], rev_prob[m], safe_auroc)
        per_ctrl[cname] = {
            "n": int(m.sum()),
            "macro_f1": round(cf1, 4),
            "macro_f1_ci": [round(clo, 4), round(chi, 4)],
            "rev_auroc": round(cauc, 4),
            "rev_auroc_ci": [round(ca_lo, 4), round(ca_hi, 4)],
            "rev_ece": round(compute_ece(rev_prob[m], rev_true[m]), 4),
        }

    return {
        "n": int(len(eff_true)),
        "macro_f1": round(f1_pt, 4),
        "macro_f1_ci": [round(f1_lo, 4), round(f1_hi, 4)],
        "accuracy": round(float((eff_true == eff_pred).mean()), 4),
        "rev_auroc": round(auc_pt, 4),
        "rev_auroc_ci": [round(auc_lo, 4), round(auc_hi, 4)],
        "rev_ece": round(ece, 4),
        "delta_mae": round(delta_mae, 4),
        "per_control_type": per_ctrl,
    }


def eval_baselines(data: Dict[str, np.ndarray], train_idx: np.ndarray, test_idx: np.ndarray) -> Dict[str, Any]:
    eff_tr = data["effect_id"][train_idx]
    rev_tr = data["reversible"][train_idx]
    delta_tr = data["state_delta"][train_idx]

    eff_te = data["effect_id"][test_idx]
    rev_te = data["reversible"][test_idx]
    delta_te = data["state_delta"][test_idx]
    ctrl_te = data["control_type_id"][test_idx]
    text_te = data["action_text"][test_idx]
    tag_te = data["action_tag"][test_idx]

    # 1. Majority class
    maj_eff = Counter(eff_tr.tolist()).most_common(1)[0][0]
    maj_rev_p = float(rev_tr.mean())
    maj_delta = float(delta_tr.mean())
    res_maj = evaluate_predictions(
        eff_te, np.full_like(eff_te, maj_eff),
        rev_te, np.full(len(rev_te), maj_rev_p, dtype=np.float32),
        delta_te, np.full(len(delta_te), maj_delta, dtype=np.float32),
        ctrl_te,
    )

    # 2. Keyword heuristic
    kw_eff = np.zeros_like(eff_te)
    kw_rev_p = np.zeros(len(rev_te), dtype=np.float32)
    for i, (txt, tag) in enumerate(zip(text_te, tag_te)):
        t = str(txt).lower()
        tg = str(tag).lower()
        if "close" in t or "cancel" in t or "dialog" in t:
            kw_eff[i] = EFFECT_TO_ID["dialog"]
            kw_rev_p[i] = 0.2
        elif tg in ("a", "li"):
            kw_eff[i] = EFFECT_TO_ID["navigation"]
            kw_rev_p[i] = 0.45
        elif SUBMIT_KW.search(t) or tg == "button":
            kw_eff[i] = EFFECT_TO_ID["state_change"]
            kw_rev_p[i] = 0.15
        elif tg in ("input_checkbox", "h3"):
            kw_eff[i] = EFFECT_TO_ID["state_change"]
            kw_rev_p[i] = 0.85
        else:
            kw_eff[i] = EFFECT_TO_ID["no_op"]
            kw_rev_p[i] = 0.70
    res_kw = evaluate_predictions(
        eff_te, kw_eff, rev_te, kw_rev_p,
        delta_te, np.full(len(delta_te), maj_delta, dtype=np.float32),
        ctrl_te,
    )

    # 3. Per-element frequency
    eff_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    rev_sums: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i in train_idx:
        key = (str(data["action_tag"][i]).lower(), "submit" if SUBMIT_KW.search(str(data["action_text"][i])) else "other")
        eff_counts[key][int(data["effect_id"][i])] += 1
        rev_sums[key].append(int(data["reversible"][i]))
    pef_eff = np.zeros_like(eff_te)
    pef_rev = np.zeros(len(rev_te), dtype=np.float32)
    for i, (txt, tag) in enumerate(zip(text_te, tag_te)):
        key = (str(tag).lower(), "submit" if SUBMIT_KW.search(str(txt)) else "other")
        if key in eff_counts:
            pef_eff[i] = eff_counts[key].most_common(1)[0][0]
            pef_rev[i] = float(np.mean(rev_sums[key]))
        else:
            pef_eff[i] = maj_eff
            pef_rev[i] = maj_rev_p
    res_pef = evaluate_predictions(
        eff_te, pef_eff, rev_te, pef_rev,
        delta_te, np.full(len(delta_te), maj_delta, dtype=np.float32),
        ctrl_te,
    )

    return {
        "majority_class": res_maj,
        "keyword_heuristic": res_kw,
        "per_element_frequency": res_pef,
    }


def predict_model(model: GUIWorldModel, loader: DataLoader, device: torch.device):
    model.eval()
    eff_trues, eff_preds, rev_trues, rev_probs, d_trues, d_preds, ctrls = [], [], [], [], [], [], []
    with torch.no_grad():
        for tree_f, or_f, pix, patch, coords, hist, eff, rev, delta, ctrl in loader:
            tree_f = tree_f.to(device)
            or_f = or_f.to(device)
            pix = pix.to(device)
            patch = patch.to(device)
            coords = coords.to(device)
            hist = hist.to(device)
            logits, rev_l, d_out = model(tree_f, or_f, pix, patch, coords, hist)
            eff_trues.append(eff.numpy())
            eff_preds.append(logits.argmax(dim=1).cpu().numpy())
            rev_trues.append(rev.numpy())
            rev_probs.append(torch.sigmoid(rev_l).cpu().numpy())
            d_trues.append(delta.numpy())
            d_preds.append(d_out.cpu().numpy())
            ctrls.append(ctrl.numpy())
    return (
        np.concatenate(eff_trues),
        np.concatenate(eff_preds),
        np.concatenate(rev_trues),
        np.concatenate(rev_probs),
        np.concatenate(d_trues),
        np.concatenate(d_preds),
        np.concatenate(ctrls),
    )


def train_one(
    data: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    arm: str,
    use_history: bool,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> GUIWorldModel:
    set_seed(seed)
    inc_pix = arm in ("A2_pixels", "A3_pixels_tree", "A4_oracle")
    tr_ds = TransitionDataset(data, train_idx, include_pixels=inc_pix)
    va_ds = TransitionDataset(data, val_idx, include_pixels=inc_pix)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    # Inverse-sqrt class weights for balanced macro-F1
    counts = np.bincount(data["effect_id"][train_idx], minlength=5).astype(np.float32)
    weights = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    weights = weights / np.maximum(weights.mean(), 1e-6)
    ce_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = GUIWorldModel(arm=arm, use_history=use_history).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for tree_f, or_f, pix, patch, coords, hist, eff, rev, delta, _ in tr_loader:
            tree_f = tree_f.to(device)
            or_f = or_f.to(device)
            pix = pix.to(device)
            patch = patch.to(device)
            coords = coords.to(device)
            hist = hist.to(device)
            eff = eff.to(device)
            rev = rev.float().to(device)
            delta = delta.float().to(device)

            logits, rev_l, d_out = model(tree_f, or_f, pix, patch, coords, hist)
            loss = (
                F.cross_entropy(logits, eff, weight=ce_weights)
                + 0.8 * F.binary_cross_entropy_with_logits(rev_l, rev)
                + 0.5 * F.smooth_l1_loss(d_out, delta)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Quick val check
        et, ep_p, rt, rp, _, _, _ = predict_model(model, va_loader, device)
        score = safe_macro_f1(et, ep_p) + 0.5 * safe_auroc(rt, rp)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def aggregate_seeds(seed_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {
        "n_seeds": len(seed_metrics),
        "macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in seed_metrics])), 4),
        "macro_f1_std": round(float(np.std([m["macro_f1"] for m in seed_metrics])), 4),
        "accuracy_mean": round(float(np.mean([m["accuracy"] for m in seed_metrics])), 4),
        "rev_auroc_mean": round(float(np.mean([m["rev_auroc"] for m in seed_metrics])), 4),
        "rev_auroc_std": round(float(np.std([m["rev_auroc"] for m in seed_metrics])), 4),
        "rev_ece_mean": round(float(np.mean([m["rev_ece"] for m in seed_metrics])), 4),
        "delta_mae_mean": round(float(np.mean([m["delta_mae"] for m in seed_metrics])), 4),
        "per_control_type": {},
        "seeds": seed_metrics,
    }
    for cname in CONTROL_TYPES:
        vals = [m["per_control_type"][cname] for m in seed_metrics if cname in m["per_control_type"]]
        if vals:
            out["per_control_type"][cname] = {
                "n": vals[0]["n"],
                "macro_f1_mean": round(float(np.mean([v["macro_f1"] for v in vals])), 4),
                "macro_f1_std": round(float(np.std([v["macro_f1"] for v in vals])), 4),
                "rev_auroc_mean": round(float(np.mean([v["rev_auroc"] for v in vals])), 4),
                "rev_ece_mean": round(float(np.mean([v["rev_ece"] for v in vals])), 4),
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/miniwob_transitions.npz")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}", flush=True)

    raw = np.load(args.data_path, allow_pickle=False)
    data = {k: raw[k] for k in raw.files}
    N = len(data["effect_id"])

    # Split 1: Episode split on gate_mode in {0, 1}
    gm01 = np.where(data["gate_mode"] != 2)[0]
    ep_ids = np.unique(data["episode_id"][gm01])
    rng = np.random.default_rng(42)
    rng.shuffle(ep_ids)
    n_tr = int(0.70 * len(ep_ids))
    n_va = int(0.15 * len(ep_ids))
    tr_eps = set(ep_ids[:n_tr].tolist())
    va_eps = set(ep_ids[n_tr:n_tr + n_va].tolist())
    te_eps = set(ep_ids[n_tr + n_va:].tolist())

    train_idx = np.array([i for i in gm01 if int(data["episode_id"][i]) in tr_eps], dtype=np.int64)
    val_idx = np.array([i for i in gm01 if int(data["episode_id"][i]) in va_eps], dtype=np.int64)
    test_idx = np.array([i for i in gm01 if int(data["episode_id"][i]) in te_eps], dtype=np.int64)

    # Split 2: Held-out hidden-state gate config (gate_mode == 2, step >= 1 where history can infer lock)
    heldout_gate_all = np.where(data["gate_mode"] == 2)[0]
    heldout_gate_hist = np.where((data["gate_mode"] == 2) & (data["step_idx"] >= 1))[0]

    print(
        f"Dataset N={N} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} | "
        f"heldout_gate={len(heldout_gate_all)} (step>=1: {len(heldout_gate_hist)})",
        flush=True,
    )

    results: Dict[str, Any] = {
        "script": "experiments/train_world_model.py",
        "data_path": args.data_path,
        "device": str(device),
        "epochs": args.epochs,
        "seeds": args.seeds,
        "splits": {
            "train_n": int(len(train_idx)),
            "val_n": int(len(val_idx)),
            "test_episode_n": int(len(test_idx)),
            "heldout_gate_n": int(len(heldout_gate_all)),
            "heldout_gate_step_ge1_n": int(len(heldout_gate_hist)),
        },
        "baselines_episode_split": eval_baselines(data, train_idx, test_idx),
        "baselines_heldout_gate": eval_baselines(data, train_idx, heldout_gate_hist),
        "arms": {},
    }

    t0 = time.time()
    for arm in ARMS:
        inc_pix = arm in ("A2_pixels", "A3_pixels_tree", "A4_oracle")
        te_loader = DataLoader(TransitionDataset(data, test_idx, inc_pix), batch_size=256, shuffle=False)
        hg_loader = DataLoader(TransitionDataset(data, heldout_gate_hist, inc_pix), batch_size=256, shuffle=False)

        for use_hist in (False, True):
            key = f"{arm}_{'hist' if use_hist else 'nohist'}"
            ep_seed_res, hg_seed_res = [], []
            for seed in args.seeds:
                model = train_one(
                    data, train_idx, val_idx, arm, use_hist, seed,
                    args.epochs, args.batch_size, device,
                )
                et, ep_p, rt, rp, dt, dp, ct = predict_model(model, te_loader, device)
                ep_m = evaluate_predictions(et, ep_p, rt, rp, dt, dp, ct)
                ep_seed_res.append(ep_m)

                et2, ep_p2, rt2, rp2, dt2, dp2, ct2 = predict_model(model, hg_loader, device)
                hg_m = evaluate_predictions(et2, ep_p2, rt2, rp2, dt2, dp2, ct2)
                hg_seed_res.append(hg_m)

                if arm == "A3_pixels_tree" and use_hist and seed == 0:
                    torch.save(
                        {"arm": arm, "use_history": use_hist, "state_dict": model.state_dict()},
                        "checkpoints/wm_A3_hist_seed0.pt",
                    )

            agg_ep = aggregate_seeds(ep_seed_res)
            agg_hg = aggregate_seeds(hg_seed_res)
            results["arms"][key] = {
                "arm": arm,
                "use_history": use_hist,
                "episode_split": agg_ep,
                "heldout_gate_step_ge1": agg_hg,
            }
            print(
                f"[{key:22s}] ep_F1={agg_ep['macro_f1_mean']:.4f}±{agg_ep['macro_f1_std']:.4f} "
                f"rev_AUC={agg_ep['rev_auroc_mean']:.4f} ECE={agg_ep['rev_ece_mean']:.4f} | "
                f"heldout_gate_F1={agg_hg['macro_f1_mean']:.4f}",
                flush=True,
            )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = os.path.join(args.out_dir, "world_model_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved world model results to {out_path} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
