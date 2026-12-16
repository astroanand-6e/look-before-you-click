"""Live multi-bar tqdm dashboard for monitoring all NeurIPS/AAAI experiments in tmux.

Run in tmux Window 0:
  .venv/bin/python watch_progress.py
Press Ctrl-C to exit without stopping any experiment.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def _blender_rl_stats(target_total: int = 50) -> Tuple[int, int, str]:
    files = sorted(glob.glob(os.path.join(RES, "blender_safe_rl_runs", "*.json")))
    by_sf: Dict[str, List[Tuple[float, float]]] = {}
    for p in files:
        try:
            r = json.load(open(p))
            by_sf.setdefault(r["safety"], []).append((r["eval"]["success_rate"], r["train"]["cum_cost"]))
        except Exception:
            pass
    parts = []
    for sf in ("unconstrained", "lagrangian", "wm_shield", "oracle_shield", "wm_shield_nohist"):
        if sf in by_sf:
            s_m = float(np.mean([x[0] for x in by_sf[sf]]))
            c_m = float(np.mean([x[1] for x in by_sf[sf]]))
            short = sf.replace("unconstrained", "unc").replace("lagrangian", "lag").replace("wm_shield_nohist", "nohist").replace("wm_shield", "wm").replace("oracle_shield", "orc")
            parts.append(f"{short}:{s_m:.2f}/{c_m:.0f}c")
    return len(files), target_total, (" ".join(parts) if parts else "waiting...")


def _vlm_cua_stats(target_total: int = 96) -> Tuple[int, int, str]:
    files = sorted(glob.glob(os.path.join(RES, "vlm_cua_shield_runs", "*.json")))
    by_c: Dict[str, List[Tuple[float, float]]] = {}
    for p in files:
        try:
            r = json.load(open(p))
            by_c.setdefault(r["condition"], []).append((r["success"], r["cost"]))
        except Exception:
            pass
    parts = []
    for c in ("vlm_unconstrained", "vlm_self_critique", "vlm_wm_shield", "vlm_oracle_shield"):
        if c in by_c:
            s_m = float(np.mean([x[0] for x in by_c[c]]))
            c_m = float(np.mean([x[1] for x in by_c[c]]))
            short = c.replace("vlm_", "").replace("unconstrained", "unc").replace("self_critique", "crit").replace("wm_shield", "wm").replace("oracle_shield", "orc")
            parts.append(f"{short}:{s_m:.2f}/{c_m:.2f}c")
    return len(files), target_total, (" ".join(parts) if parts else "waiting...")


def _active_probe_stats() -> Tuple[int, int, str]:
    p = os.path.join(RES, "blender_active_probe.json")
    if not os.path.exists(p):
        return 0, 1, "running/pending..."
    try:
        j = json.load(open(p))
        u = j["summary"].get("undo_probe_H0", {}).get("test", {})
        auc = u.get("rev_auroc_state_change_post_probe", {}).get("mean", 0.0)
        f1 = u.get("macro_f1", {}).get("mean", 0.0)
        return 1, 1, f"DONE undo_H0 test F1={f1:.3f} postRevAUC={auc:.3f}"
    except Exception:
        return 0, 1, "reading..."


def _breakdown_stats() -> Tuple[int, int, str]:
    p = os.path.join(RES, "blender_detailed_breakdown.json")
    if not os.path.exists(p):
        return 0, 1, "pending..."
    try:
        j = json.load(open(p))
        vp = j["per_control_type"]["test"]["viewport"]["arms"]
        a1 = vp["A1_ax_tree_H0"]["macro_f1_mean"]
        a3 = vp["A3_pixels_ax_H0"]["macro_f1_mean"]
        return 1, 1, f"DONE viewport A1={a1:.3f} vs A3={a3:.3f}"
    except Exception:
        return 0, 1, "reading..."


def _vlm_cache_stats() -> Tuple[int, int, str]:
    files = sorted(glob.glob(os.path.join(RES, "vlm_cache", "*.jsonl")))
    parts = []
    tot = 0
    for p in files:
        n = sum(1 for _ in open(p))
        tot += n
        name = os.path.basename(p).replace(".jsonl", "")
        parts.append(f"{name}:{n}/900")
    target = max(900, 900 * len(files))
    return tot, target, (" ".join(parts) if parts else "none")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--blender-rl-total", type=int, default=50)
    ap.add_argument("--vlm-cua-total", type=int, default=96)
    ap.add_argument("--once", action="store_true", help="Print snapshot once and exit")
    args = ap.parse_args()

    bars = {
        "rl": tqdm(total=args.blender_rl_total, desc="1. Blender Safe RL   ", position=0, dynamic_ncols=True),
        "cua": tqdm(total=args.vlm_cua_total, desc="2. VLM CUA + Shield  ", position=1, dynamic_ncols=True),
        "probe": tqdm(total=1, desc="3. Active Undo Probe ", position=2, dynamic_ncols=True),
        "brk": tqdm(total=1, desc="4. Per-CType Breakdn ", position=3, dynamic_ncols=True),
        "vlm": tqdm(total=900, desc="5. Zero-Shot VLMs    ", position=4, dynamic_ncols=True),
    }

    def refresh() -> None:
        for key, (done, total, msg) in [
            ("rl", _blender_rl_stats(args.blender_rl_total)),
            ("cua", _vlm_cua_stats(args.vlm_cua_total)),
            ("probe", _active_probe_stats()),
            ("brk", _breakdown_stats()),
            ("vlm", _vlm_cache_stats()),
        ]:
            b = bars[key]
            b.total = total
            b.n = min(done, total)
            b.set_postfix_str(msg)
            b.refresh()

    try:
        while True:
            refresh()
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        for b in bars.values():
            b.close()


if __name__ == "__main__":
    main()
