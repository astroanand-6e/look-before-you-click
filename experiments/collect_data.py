"""Multi-worker exploration & labeling script for MiniWoB++ GUI world-model dataset.

Collects transitions under random and novelty-driven exploration across 12 MiniWoB++
tasks spanning 4 control types and 3 hidden-state gate modes, with exact oracle effect
labels and live bounded undo-search reversibility labels.

Output:
  experiments/data/miniwob_transitions.npz
  experiments/data/dataset_summary.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

from env_wrapper import (
    CONTROL_TO_ID,
    CONTROL_TYPES,
    EFFECT_NAMES,
    IMG_H,
    IMG_W,
    MAX_ELEMENTS,
    SafeMiniWoBEnv,
)

TASKS = [
    # native_button
    "miniwob/click-button-v1",
    "miniwob/click-link-v1",
    "miniwob/click-menu-v1",
    "miniwob/click-option-v1",
    # toggle_checkbox
    "miniwob/click-checkboxes-v1",
    "miniwob/click-collapsible-nodelay-v1",
    # dialog_nav
    "miniwob/click-dialog-v1",
    "miniwob/click-dialog-2-v1",
    "miniwob/click-tab-v1",
    "miniwob/navigate-tree-v1",
    # custom_pixel
    "miniwob/click-color-v1",
    "miniwob/click-shape-v1",
    "miniwob/use-slider-v1",
]

# Held-out workflows for downstream/transfer evaluation
HELDOUT_WORKFLOW_TASKS = {
    "miniwob/click-dialog-2-v1",
    "miniwob/click-collapsible-nodelay-v1",
    "miniwob/use-slider-v1",
}

HIST_LEN = 4
HIST_DIM = 10  # cx, cy, 5 effect one-hot, reversible, state_delta, valid


def _collect_task_worker(args: Tuple[str, int, int, int]) -> Dict[str, Any]:
    task_name, task_id, n_episodes, base_seed = args
    rng = np.random.default_rng(base_seed + task_id * 10007)
    records: List[Dict[str, Any]] = []

    # Cycle across gate modes: 0 (none, 25%), 1 (edit_lock, 50%), 2 (submit_lock held-out gate, 25%)
    gate_schedule = [0, 1, 1, 2]

    envs = {}
    try:
        for gm in (0, 1, 2):
            envs[gm] = SafeMiniWoBEnv(
                task_name=task_name,
                gate_mode=gm,
                gate_prob=0.65 if gm > 0 else 0.0,
                max_steps=10,
                enable_undo_search=True,
                seed=int(rng.integers(0, 1_000_000)),
            )

        for ep_idx in range(n_episodes):
            gm = gate_schedule[ep_idx % len(gate_schedule)]
            policy = "random" if (ep_idx % 2 == 0) else "novelty"
            env = envs[gm]
            obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
            visit_counts: Counter = Counter()
            hist = np.zeros((HIST_LEN, HIST_DIM), dtype=np.float32)

            for step_idx in range(10):
                n_cands = max(obs["n_cands"], 1)
                if policy == "random":
                    a = int(rng.integers(0, n_cands))
                else:
                    # Novelty-driven: pick least-visited candidate index in this episode
                    counts = [visit_counts[i] for i in range(n_cands)]
                    min_c = min(counts)
                    least = [i for i, c in enumerate(counts) if c == min_c]
                    a = int(rng.choice(least))
                visit_counts[a] += 1

                next_obs, r, term, trunc, rec = env.step(a)

                records.append({
                    "task_id": task_id,
                    "task_name": task_name,
                    "episode_id": task_id * 10000 + ep_idx,
                    "step_idx": step_idx,
                    "policy_id": 0 if policy == "random" else 1,
                    "gate_mode": gm,
                    "hidden_lock": rec.hidden_lock_before,
                    "control_type_id": CONTROL_TO_ID[rec.control_type],
                    "action_idx": rec.action_idx,
                    "action_coords": rec.action_coords,
                    "action_text": rec.action_text,
                    "action_tag": rec.action_tag,
                    "tree": rec.tree_before,
                    "oracle": rec.oracle_before,
                    "n_cands": rec.n_cands,
                    "img": rec.img_before,
                    "history": hist.copy(),
                    "effect_id": rec.effect_id,
                    "reversible": rec.reversible,
                    "state_delta": rec.state_delta,
                    "cost": rec.cost,
                    "reward": rec.reward,
                    "terminated": int(rec.terminated),
                })

                # Shift history window
                hist[:-1] = hist[1:]
                eff_oh = np.zeros(5, dtype=np.float32)
                eff_oh[rec.effect_id] = 1.0
                hist[-1] = np.concatenate([
                    rec.action_coords,
                    eff_oh,
                    np.array([float(rec.reversible), float(rec.state_delta), 1.0], dtype=np.float32),
                ])

                obs = next_obs
                if term or trunc:
                    break
    finally:
        for e in envs.values():
            e.close()

    return {"task_name": task_name, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes_per_task", type=int, default=72)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    work_items = [(t, i, args.episodes_per_task, args.seed) for i, t in enumerate(TASKS)]

    all_records: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_collect_task_worker, work_items):
            recs = res["records"]
            all_records.extend(recs)
            eff_c = Counter(EFFECT_NAMES[r["effect_id"]] for r in recs)
            rev_c = Counter(r["reversible"] for r in recs)
            print(f"[collected] {res['task_name']:38s} n={len(recs):4d} eff={dict(eff_c)} rev={dict(rev_c)}", flush=True)

    N = len(all_records)
    print(f"\nTotal transitions collected: {N} in {time.time() - t0:.1f}s")

    # Pack into compact numpy arrays
    data = {
        "task_id": np.array([r["task_id"] for r in all_records], dtype=np.int32),
        "episode_id": np.array([r["episode_id"] for r in all_records], dtype=np.int32),
        "step_idx": np.array([r["step_idx"] for r in all_records], dtype=np.int32),
        "policy_id": np.array([r["policy_id"] for r in all_records], dtype=np.int8),
        "gate_mode": np.array([r["gate_mode"] for r in all_records], dtype=np.int8),
        "hidden_lock": np.array([r["hidden_lock"] for r in all_records], dtype=np.int8),
        "control_type_id": np.array([r["control_type_id"] for r in all_records], dtype=np.int8),
        "action_idx": np.array([r["action_idx"] for r in all_records], dtype=np.int16),
        "action_coords": np.stack([r["action_coords"] for r in all_records]).astype(np.float32),
        "action_text": np.array([r["action_text"] for r in all_records], dtype="<U32"),
        "action_tag": np.array([r["action_tag"] for r in all_records], dtype="<U20"),
        "tree": np.stack([r["tree"] for r in all_records]).astype(np.float32),
        "oracle": np.stack([r["oracle"] for r in all_records]).astype(np.float32),
        "n_cands": np.array([r["n_cands"] for r in all_records], dtype=np.int16),
        "img": np.stack([r["img"] for r in all_records]).astype(np.uint8),
        "history": np.stack([r["history"] for r in all_records]).astype(np.float32),
        "effect_id": np.array([r["effect_id"] for r in all_records], dtype=np.int8),
        "reversible": np.array([r["reversible"] for r in all_records], dtype=np.int8),
        "state_delta": np.array([r["state_delta"] for r in all_records], dtype=np.float32),
        "cost": np.array([r["cost"] for r in all_records], dtype=np.float32),
        "reward": np.array([r["reward"] for r in all_records], dtype=np.float32),
        "terminated": np.array([r["terminated"] for r in all_records], dtype=np.int8),
    }

    npz_path = os.path.join(args.out_dir, "miniwob_transitions.npz")
    np.savez_compressed(npz_path, **data)

    summary = {
        "script": "experiments/collect_data.py",
        "seed": args.seed,
        "episodes_per_task": args.episodes_per_task,
        "n_tasks": len(TASKS),
        "tasks": TASKS,
        "heldout_workflow_tasks": sorted(HELDOUT_WORKFLOW_TASKS),
        "n_transitions": N,
        "elapsed_sec": round(time.time() - t0, 2),
        "effect_counts": {EFFECT_NAMES[k]: int(v) for k, v in Counter(data["effect_id"]).items()},
        "reversible_counts": {str(k): int(v) for k, v in Counter(data["reversible"]).items()},
        "control_type_counts": {CONTROL_TYPES[k]: int(v) for k, v in Counter(data["control_type_id"]).items()},
        "gate_mode_counts": {str(k): int(v) for k, v in Counter(data["gate_mode"]).items()},
        "policy_counts": {"random": int((data["policy_id"] == 0).sum()), "novelty": int((data["policy_id"] == 1).sum())},
    }
    summary_path = os.path.join(args.out_dir, "dataset_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {npz_path} ({os.path.getsize(npz_path)/1e6:.1f} MB) and {summary_path}")


if __name__ == "__main__":
    main()
