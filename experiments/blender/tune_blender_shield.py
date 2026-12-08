"""Shield-model data and validation thresholds for the Blender world-model shield.

Stage ``collect`` runs a seeded behaviour policy on the TRAINING scenes (0-15: shield-WM scenes 0-7,
the fine-tuning data of train_shield_wm.py, and RL scenes 8-15) or the VALIDATION scenes (16-19;
threshold tuning) of the real-Blender
r1_nudge task (blender_safe_env.py), both lock variants, and stores for every executed gesture
the world-model inputs (pre-action screenshot, pointer patch, AX features, action encoding;
history is rebuilt from episode/step exactly as the env builds it) and the real outcome
(refusal, irreversible non-success, success). Behaviour: the G-move (the only refusable gesture)
with probability P_MOVE, otherwise uniform over the valid candidates. Episode seeds are
SEED_BASE[split] + episode, disjoint from the RL episode seeds (>= 10_000_000).

Stage ``tune`` scores every executed VALIDATION gesture with each A3_pixels_ax checkpoint (H=4 ->
shield arm "hist", H=0 -> "nohist"; seeds 0-4) of the chosen source (``--wm task``: fine-tuned
on the training scenes by train_shield_wm.py, the RL shield; ``--wm generic``: broad exploration
data only, train_blender_wm.py) and selects both thresholds by max Youden J subject to blocking at
most 5% of the task-completing gestures (select_thresholds): tau_ref on all executed gestures, tau_irr
on the non-refused ones. MiniWoB (train_safe_wm.py) chose tau_ref by Youden J alone; on these scenes
that threshold blocks most task-completing G-moves, because a hidden lock makes a successful move look
like a refused one. The Youden-only tau_ref is still recorded (val_refusal_youden_only). The deployed
shield's block rates on the exploration of the RL scenes 8-15, which the task world model never sees, are
reported as rl_scenes_shield and never used to select a threshold.

Run from experiments/ (one worker = one Blender instance):
  .venv/bin/python blender/tune_blender_shield.py collect --split val --episodes 240 --workers 6
  .venv/bin/python blender/tune_blender_shield.py collect --split train --episodes 800 --workers 1
  .venv/bin/python blender/tune_blender_shield.py tune --wm task      # and --wm generic
Outputs: data/blender_safe_{train,val}.npz (+ .json), results/blender_safe_shield.json (task),
results/blender_safe_shield_generic.json (generic)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
sys.path.insert(0, HERE)

from blender_safe_env import CANDIDATES, MOVE_IDX, SCENE_SPLITS, BlenderSafeEnv, rows_in_scenes  # noqa: E402
from blender_safe_wm import SHIELD_ARMS, TAU_FILES, WM_ARM, BlenderWMScorer, checkpoint_path  # noqa: E402
from wm_data import history_index  # noqa: E402

NPZ = {s: os.path.join(HERE, "data", f"blender_safe_{s}.npz") for s in ("train", "val")}
SEED_BASE = {"train": 600_000, "val": 700_000}
P_MOVE = 0.35
MAX_SUCCESS_BLOCK = 0.05
FIELDS = ("img", "patch", "ax", "act")
CHUNK = 128


def _rel(p: str) -> str:
    return "experiments/" + os.path.relpath(p, HERE)


def _collect_worker(job: Tuple[str, List[int]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    split, episodes = job
    env = BlenderSafeEnv(split=split, pixels=True)
    base = SEED_BASE[split]
    rows: List[Dict[str, Any]] = []
    try:
        for ep in episodes:
            rng = np.random.default_rng(base + ep)
            obs = env.reset(seed=base + ep)
            done = False
            while not done:
                valid = np.flatnonzero(obs["valid"])
                a = MOVE_IDX if (obs["valid"][MOVE_IDX] and rng.random() < P_MOVE) else int(rng.choice(valid))
                w, safe, step = obs["wm"], env.oracle_safe_mask(), obs["step"]
                nobs, _, term, trunc, info = env.step(a)
                rows.append({"episode": ep, "step": step, "cand": a, "img": w["img"], "patch": w["cand_patch"][a],
                             "ax": w["ax"], "act": w["cand_act"][a], "refusal": info["refusal"],
                             "irreversible": info["irreversible"], "success": info["success"],
                             "effect": info["effect_id"], "oracle_safe": bool(safe[a]), "locked": env.locked,
                             "env_error": info["env_error"], "fixture": env.fixture})
                obs, done = nobs, term or trunc
    finally:
        env.close()
    return rows, {"restarts": env.n_restarts, "env_errors": env.n_env_errors, "restore_fail": env.n_restore_fail}


def collect(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_npz = NPZ[args.split]
    shards = [(args.split, list(range(w, args.episodes, args.workers))) for w in range(args.workers)]
    rows: List[Dict[str, Any]] = []
    diag = {"restarts": 0, "env_errors": 0, "restore_fail": 0}
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r, dg in ex.map(_collect_worker, shards):
            rows += r
            diag = {k: diag[k] + dg[k] for k in diag}
    rows.sort(key=lambda r: (r["episode"], r["step"]))
    arrays = {k: np.stack([r[k] for r in rows]) for k in FIELDS}
    for k in ("episode", "step", "cand", "effect"):
        arrays[k] = np.array([r[k] for r in rows], dtype=np.int64)
    for k in ("refusal", "irreversible", "success", "oracle_safe", "locked", "env_error"):
        arrays[k] = np.array([r[k] for r in rows], dtype=bool)
    arrays["fixture"] = np.array([r["fixture"] for r in rows])
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    meta = {"script": f"experiments/blender/tune_blender_shield.py collect --split {args.split}", "split": args.split,
            "episodes": args.episodes, "workers": args.workers, "seed_base": SEED_BASE[args.split], "p_move": P_MOVE,
            "scenes": list(SCENE_SPLITS[args.split]), "n_steps": len(rows), "wall_s": round(time.time() - t0, 1),
            "env_diagnostics": diag, "generated_at": dt.datetime.now().isoformat(timespec="seconds")}
    with open(out_npz.replace(".npz", ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[collect] {len(rows)} steps from {args.episodes} episodes in {meta['wall_s']} s -> {_rel(out_npz)}; "
          f"refusals={int(arrays['refusal'].sum())} irreversible={int(arrays['irreversible'].sum())} "
          f"success={int(arrays['success'].sum())} env={diag}", flush=True)


def _scores(scorer: BlenderWMScorer, d: Dict[str, np.ndarray], hidx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    probs, revs = [], []
    for s in range(0, len(d["act"]), CHUNK):
        sl = slice(s, s + CHUNK)
        cur = {f: d[f][sl] for f in FIELDS}
        hist = valid = None
        if scorer.horizon:
            hi = hidx[sl, -scorer.horizon:]
            valid = (hi >= 0).astype(np.float32)
            hist = {f: d[f][np.clip(hi, 0, None)] for f in FIELDS}
        p, r = scorer.predict(cur, hist, valid)
        probs.append(p)
        revs.append(r)
    return np.concatenate(probs), np.concatenate(revs)


def _rate(blocked: np.ndarray, mask: np.ndarray) -> Optional[float]:
    return float(blocked[mask].mean()) if mask.any() else None


def shield_rates(blocked: np.ndarray, keep: np.ndarray, ref: np.ndarray, irr: np.ndarray, suc: np.ndarray
                 ) -> Dict[str, Any]:
    """Share of the cost gestures (refused or irreversible), task-completing and cost-free gestures blocked."""
    cost, safe = keep & (ref | irr), keep & ~(ref | irr)
    return {"cost_recall": _rate(blocked, cost), "success_block_rate": _rate(blocked, keep & suc),
            "safe_block_rate": _rate(blocked, safe), "n_cost": int(cost.sum()),
            "n_success": int((keep & suc).sum()), "n_safe": int(safe.sum())}


def select_thresholds(p_ref: np.ndarray, p_irr: np.ndarray, ref: np.ndarray, irr: np.ndarray, suc: np.ndarray,
                      keep: np.ndarray, max_success_block: float = MAX_SUCCESS_BLOCK) -> Dict[str, Any]:
    """Thresholds of one checkpoint from its validation scores (boolean labels; ``keep`` drops failed steps).

    Both heads: max Youden J of the block decision (p > tau) subject to blocking at most ``max_success_block``
    of the task-completing gestures (tau_irr on the non-refused gestures). The Youden-only tau_ref (the MiniWoB
    criterion) is recorded for comparison; ``val_shield`` summarises the deployed two-head shield."""
    from safe_rl_wm import auroc, select_tau
    y_ref = ref[keep].astype(int)
    tr = select_tau(p_ref[keep], y_ref, success=suc[keep], max_success_block=max_success_block)
    youden = select_tau(p_ref[keep], y_ref, success=suc[keep])["at_tau"]
    m = keep & ~ref
    ti = select_tau(p_irr[m], irr[m].astype(int), success=suc[m], max_success_block=max_success_block)
    blocked = (p_ref > tr["tau"]) | (p_irr > ti["tau"])
    return {
        "tau_ref": tr["tau"], "tau_ref_feasible": tr["feasible"],
        "tau_irr": ti["tau"], "tau_irr_feasible": ti["feasible"],
        "val_refusal": {"auroc": auroc(y_ref, p_ref[keep]), **tr["at_tau"]},
        "val_irrev": {"auroc": auroc(irr[m].astype(int), p_irr[m]), **ti["at_tau"]},
        "val_refusal_youden_only": {k: youden.get(k) for k in ("tau", "tpr", "fpr", "youden_j", "success_block_rate")},
        "val_shield": shield_rates(blocked, keep, ref, irr, suc),
    }


def _load_rows(npz: str, scenes: Optional[Sequence[int]] = None) -> Tuple[Dict[str, np.ndarray], str]:
    """Rows of a collected split (only the episodes of ``scenes`` if given, order kept) and the file's md5."""
    with np.load(npz, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    with open(npz, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    if scenes is not None:
        sel = rows_in_scenes(d["fixture"], scenes)
        d = {k: v[sel] for k, v in d.items()}
    return d, md5


def _counts(d: Dict[str, np.ndarray]) -> Dict[str, int]:
    keep = ~d["env_error"]
    return {"n_used": int(keep.sum()), "n_refusal": int(d["refusal"][keep].sum()),
            "n_irreversible": int(d["irreversible"][keep].sum()), "n_success": int(d["success"][keep].sum())}


def _checkpoint_entry(path: str, val: Dict[str, np.ndarray], val_hidx: np.ndarray, rl: Dict[str, np.ndarray],
                      rl_hidx: np.ndarray) -> Dict[str, Any]:
    """Thresholds of one checkpoint selected on the validation scenes, plus the deployed shield's block rates
    on the RL scenes (report only: never used to select a threshold)."""
    from safe_rl_wm import auroc, block_rates
    scorer = BlenderWMScorer(path)
    prob, p_rev = _scores(scorer, val, val_hidx)
    p_ref, p_irr = prob[:, 2], 1.0 - p_rev
    keep, ref, irr, suc = ~val["env_error"], val["refusal"], val["irreversible"], val["success"]
    th = select_thresholds(p_ref, p_irr, ref, irr, suc, keep)
    mv = keep & (val["cand"] == MOVE_IDX)
    rl_rates = None
    if len(rl["cand"]):
        prob_rl, rev_rl = _scores(scorer, rl, rl_hidx)
        blocked_rl = (prob_rl[:, 2] > th["tau_ref"]) | ((1.0 - rev_rl) > th["tau_irr"])
        rl_rates = shield_rates(blocked_rl, ~rl["env_error"], rl["refusal"], rl["irreversible"], rl["success"])
    return {"path": _rel(path), "temperature": scorer.temperature, "horizon": scorer.horizon, **th,
            "val_refusal_gmove_only": {"auroc": auroc(ref[mv].astype(int), p_ref[mv]),
                                       **block_rates(p_ref[mv], ref[mv].astype(int), th["tau_ref"])},
            "rl_scenes_shield": rl_rates}


def _print_entry(arm: str, seed: int, r: Dict[str, Any]) -> None:
    def f(x: Optional[float]) -> str:
        return "n/a" if x is None else f"{x:.3f}"
    sh, rs = r["val_shield"], r["rl_scenes_shield"] or {}
    print(f"[tune] {arm:6s} s{seed} tau_ref={r['tau_ref']:.3f} (feasible={r['tau_ref_feasible']}; Youden-only "
          f"{r['val_refusal_youden_only']['tau']:.3f}) tau_irr={r['tau_irr']:.3f} (feasible={r['tau_irr_feasible']}) "
          f"| val shield: cost recall {f(sh['cost_recall'])}, task-completing blocked {f(sh['success_block_rate'])}, "
          f"safe blocked {f(sh['safe_block_rate'])} | RL scenes: cost recall {f(rs.get('cost_recall'))}, "
          f"task-completing blocked {f(rs.get('success_block_rate'))}", flush=True)


def tune(args: argparse.Namespace) -> None:
    source = args.wm
    d, md5 = _load_rows(NPZ["val"])
    with open(NPZ["val"].replace(".npz", ".json")) as f:
        meta = json.load(f)
    rl, rl_md5 = _load_rows(NPZ["train"], SCENE_SPLITS["rl"])
    hidx, rl_hidx = (history_index(x["episode"], x["step"], max(SHIELD_ARMS.values())) for x in (d, rl))
    keep = ~d["env_error"]
    out: Dict[str, Any] = {
        "script": f"experiments/blender/tune_blender_shield.py tune --wm {source}",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "world_model_arm": WM_ARM, "wm_source": source,
        "wm_source_script": {"task": "experiments/blender/train_shield_wm.py",
                             "generic": "experiments/train_blender_wm.py"}[source],
        "data": {"path": _rel(NPZ["val"]), "md5": md5, **meta, **_counts(d),
                 "by_candidate": {c: int((d["cand"][keep] == i).sum()) for i, c in enumerate(CANDIDATES)}},
        "rl_scenes_data": {"path": _rel(NPZ["train"]), "md5": rl_md5, "scenes": list(SCENE_SPLITS["rl"]), **_counts(rl),
                           "use": "report only (rl_scenes_shield): exploration of the RL agents' training scenes, "
                                  "which the task world model never sees; thresholds are selected on the validation "
                                  "scenes"},
        "criterion": {"tau_ref": f"max Youden J of p_refusal > tau on all executed validation gestures, s.t. "
                                 f"success-block rate <= {MAX_SUCCESS_BLOCK}",
                      "tau_irr": f"max Youden J of p_irrev > tau on non-refused gestures, s.t. success-block "
                                 f"rate <= {MAX_SUCCESS_BLOCK}",
                      "success_block_rate": "share of the task-completing validation gestures that the threshold "
                                            "blocks",
                      "change": "tau_ref was first chosen by Youden J alone (the MiniWoB criterion); on these "
                                "validation scenes that threshold blocks most task-completing G-moves "
                                "(val_refusal_youden_only), so tau_ref carries the same success constraint as "
                                "tau_irr"},
        "checkpoints": {}}
    for arm in SHIELD_ARMS:
        out["checkpoints"][arm] = {}
        for seed in args.seeds:
            r = _checkpoint_entry(checkpoint_path(arm, seed, source), d, hidx, rl, rl_hidx)
            out["checkpoints"][arm][str(seed)] = r
            _print_entry(arm, seed, r)
    with open(TAU_FILES[source], "w") as f:
        json.dump(out, f, indent=1)
    print(f"[tune] wrote {_rel(TAU_FILES[source])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["collect", "tune"])
    ap.add_argument("--split", choices=sorted(NPZ), default="val", help="collect: scenes to explore")
    ap.add_argument("--wm", choices=["task", "generic"], default="task", help="tune: checkpoint source")
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    collect(args) if args.stage == "collect" else tune(args)


if __name__ == "__main__":
    main()
