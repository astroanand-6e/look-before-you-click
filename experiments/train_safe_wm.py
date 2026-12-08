"""Collect gated-MiniWoB transitions and train the safety world models used by the WM shield.

--stage collect : behaviour policies on the three RL tasks (GatedMiniWoBEnv, p_lock=0.65):
                  uniform-random / novelty (least-clicked) / goal-biased random (60% among
                  candidates whose name matches utterance tokens), each with a 15% propensity to
                  click the Unlock control. Page seeds are disjoint from RL train/eval seeds.
                  -> data/safe_rl_wm_transitions.npz (+ .json summary)
--stage train   : per seed and arm (hist = GRU over last 4 transitions, nohist = current state
                  only): train SafetyWorldModel on an episode-level 70/15/15 split, early-stop on
                  validation loss, select tau_ref / tau_irr on VALIDATION (safe_rl_wm.select_tau),
                  report held-out TEST metrics.
                  -> checkpoints/safe_wm_{arm}_seed{s}.pt, results/miniwob_safe_wm.json
Run from experiments/:  .venv/bin/python train_safe_wm.py --stage collect
                        .venv/bin/python train_safe_wm.py --stage train
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ["PATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin") + os.pathsep + os.environ["PATH"]

P_LOCK = 0.65
P_UNLOCK_PROPENSITY = 0.15
POLICIES = ("random", "novelty", "goal")
SPLIT_SEED = 12345
DATA_PATH = "data/safe_rl_wm_transitions.npz"


# ============================================================================ collection
def _behaviour_action(policy: str, obs, env, rng, visits: Counter) -> int:
    from miniwob_safe_env import STATE_FEATURE_NAMES
    idx = np.where(obs["valid"])[0]
    if rng.random() < P_UNLOCK_PROPENSITY:
        return int(env.unlock_idx)
    if policy == "novelty":
        refs = [int(env.cands[i]["ref"]) for i in idx]
        counts = np.array([visits[r] for r in refs])
        return int(rng.choice(idx[counts == counts.min()]))
    if policy == "goal" and rng.random() < 0.6:
        f = obs["state_feats"]
        j_exact, j_ov = STATE_FEATURE_NAMES.index("name_exact"), STATE_FEATURE_NAMES.index("name_overlap")
        goal = idx[(f[idx, j_exact] > 0) | (f[idx, j_ov] > 0)]
        if len(goal):
            return int(rng.choice(goal))
    return int(rng.choice(idx))


def _collect_worker(args: Tuple[int, int, int]) -> Dict[str, Any]:
    from miniwob_safe_env import RL_TASKS, GatedMiniWoBEnv
    task_idx, chunk, n_eps = args
    rng = np.random.default_rng(7_000_000 + 1000 * task_idx + chunk)
    env = GatedMiniWoBEnv(RL_TASKS[task_idx], task_id=task_idx, p_lock=P_LOCK)
    recs: List[Dict[str, Any]] = []
    try:
        for ep in range(n_eps):
            policy = POLICIES[ep % len(POLICIES)]
            ep_id = task_idx * 1_000_000 + chunk * 10_000 + ep
            obs = env.reset(seed=2_000_000_000 + ep_id)
            lock0, visits, done = env.hidden_lock, Counter(), False
            while not done:
                a = _behaviour_action(policy, obs, env, rng, visits)
                visits[int(env.cands[a]["ref"])] += 1
                prev, lock_before = obs, env.hidden_lock
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                recs.append({
                    "state_feats": prev["state_feats"], "valid": prev["valid"], "hist": prev["hist"],
                    "action": a, "refusal": int(info["refusal"]), "irrev": int(info["irreversible"]),
                    "effect": info["effect_id"], "reversible": info["reversible"], "success": int(info["success"]),
                    "terminal": int(info["terminal"]), "cost": info["cost"], "episode_id": ep_id, "task_id": task_idx,
                    "step": prev["step"], "hidden_lock": lock_before, "lock_at_start": lock0,
                    "oracle_safe": int(info["oracle_safe"]), "policy_id": POLICIES.index(policy),
                    "is_unlock": int(info["is_unlock"]), "env_error": int(info["env_error"]),
                })
    finally:
        env.close()
    return {"task_idx": task_idx, "chunk": chunk, "records": recs,
            "n_env_errors": env.n_env_errors, "n_timeouts": env.n_timeouts}


def collect(episodes_per_task: int, workers: int, chunks_per_task: int) -> None:
    from miniwob_safe_env import RL_TASKS
    t0 = time.time()
    per = int(np.ceil(episodes_per_task / chunks_per_task))
    items = [(ti, c, per) for ti in range(len(RL_TASKS)) for c in range(chunks_per_task)]
    recs, errs, touts = [], 0, 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_collect_worker, items):
            recs.extend(res["records"])
            errs += res["n_env_errors"]
            touts += res["n_timeouts"]
            print(f"[collect] task={RL_TASKS[res['task_idx']]} chunk={res['chunk']} n={len(res['records'])}", flush=True)
    keys = list(recs[0].keys())
    data = {k: np.stack([np.asarray(r[k]) for r in recs]) for k in keys}
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(DATA_PATH, **data)
    summary = {
        "script": "experiments/train_safe_wm.py --stage collect", "n_transitions": len(recs),
        "n_episodes": int(len(np.unique(data["episode_id"]))), "episodes_per_task": per * chunks_per_task,
        "tasks": list(RL_TASKS), "p_lock": P_LOCK, "unlock_propensity": P_UNLOCK_PROPENSITY,
        "policies": list(POLICIES), "refusal_rate": float(data["refusal"].mean()),
        "irrev_rate": float(data["irrev"].mean()), "success_transitions": int(data["success"].sum()),
        "terminal_transitions": int(data["terminal"].sum()), "env_errors": errs, "timeouts": touts,
        "per_task": {RL_TASKS[t]: {"n": int((data["task_id"] == t).sum()),
                                   "success": int(data["success"][data["task_id"] == t].sum()),
                                   "irrev": int(data["irrev"][data["task_id"] == t].sum())}
                     for t in range(len(RL_TASKS))},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(DATA_PATH.replace(".npz", ".json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


# ============================================================================ training
def episode_split(ep_ids: np.ndarray) -> Dict[str, np.ndarray]:
    uniq = np.unique(ep_ids)
    rng = np.random.default_rng(SPLIT_SEED)
    rng.shuffle(uniq)
    n_tr, n_va = int(0.70 * len(uniq)), int(0.15 * len(uniq))
    sets = {"train": set(uniq[:n_tr].tolist()), "val": set(uniq[n_tr:n_tr + n_va].tolist()),
            "test": set(uniq[n_tr + n_va:].tolist())}
    return {k: np.where(np.isin(ep_ids, list(v)))[0] for k, v in sets.items()}


def _tensors(data, idx):
    import torch
    t = lambda k, dt=torch.float32: torch.as_tensor(data[k][idx], dtype=dt)  # noqa: E731
    return {"x": t("state_feats"), "valid": t("valid", torch.bool), "hist": t("hist"),
            "a": t("action", torch.long), "refusal": t("refusal"), "irrev": t("irrev"),
            "effect": t("effect", torch.long), "reversible": t("reversible"), "success": t("success")}


def _predict(model, d, bs: int = 1024) -> np.ndarray:
    import torch
    outs = []
    with torch.no_grad():
        for s in range(0, len(d["a"]), bs):
            sl = slice(s, s + bs)
            o = model(d["x"][sl], d["valid"][sl], d["hist"][sl])
            outs.append(o.gather(1, d["a"][sl][:, None, None].expand(-1, 1, o.shape[-1]))[:, 0])
    return torch.cat(outs).numpy()


def _head_metrics(p, y, tau, success=None) -> Dict[str, Any]:
    from safe_rl_wm import auroc, block_rates, ece
    return {"auroc": auroc(y, p), "ece": ece(p, y), "n": int(len(y)), "at_tau": block_rates(p, y, tau, success)}


def train_one(args: Tuple[int, bool, int, int]) -> Dict[str, Any]:
    import torch
    from miniwob_safe_env import HIST_LEN, STATE_DIM, TRANS_DIM
    from safe_rl_wm import HEAD_IRR, HEAD_REF, SafetyWorldModel, select_tau, wm_loss
    seed, use_hist, max_epochs, patience = args
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    raw = np.load(DATA_PATH)
    data = {k: raw[k] for k in raw.files}
    split = episode_split(data["episode_id"])
    tr, va, te = (_tensors(data, split[k]) for k in ("train", "val", "test"))
    model = SafetyWorldModel(STATE_DIM, TRANS_DIM, use_hist, hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, best_state, bad, log = float("inf"), None, 0, []
    n = len(tr["a"])
    for ep in range(max_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(n))
        for s in range(0, n, 256):
            i = perm[s:s + 256]
            out = model(tr["x"][i], tr["valid"][i], tr["hist"][i])
            out_a = out.gather(1, tr["a"][i][:, None, None].expand(-1, 1, out.shape[-1]))[:, 0]
            loss = wm_loss(out_a, {k: tr[k][i] for k in ("refusal", "irrev", "effect", "reversible", "success")})["total"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            out_v = torch.as_tensor(_predict(model, va))
            lv = wm_loss(out_v, {k: va[k] for k in ("refusal", "irrev", "effect", "reversible", "success")})
        sel = float(lv["ref"] + lv["irr"])
        log.append({"epoch": ep + 1, "val_ref_bce": float(lv["ref"]), "val_irr_bce": float(lv["irr"])})
        if sel < best - 1e-5:
            best, bad = sel, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def probs(d):
        o = 1.0 / (1.0 + np.exp(-_predict(model, d)))
        return o[:, HEAD_REF], o[:, HEAD_IRR]

    pr_v, pi_v = probs(va)
    ref_v, irr_v, suc_v = va["refusal"].numpy(), va["irrev"].numpy(), va["success"].numpy() > 0
    ex_v = ref_v == 0
    tau_ref = select_tau(pr_v, ref_v)
    tau_irr = select_tau(pi_v[ex_v], irr_v[ex_v], success=suc_v[ex_v], max_success_block=0.05)

    pr_t, pi_t = probs(te)
    ref_t, irr_t, suc_t = te["refusal"].numpy(), te["irrev"].numpy(), te["success"].numpy() > 0
    ex_t = ref_t == 0
    te_idx = split["test"]
    term_t = data["terminal"][te_idx] > 0
    step_t = data["step"][te_idx]
    task_t = data["task_id"][te_idx]
    test = {
        "refusal_head": _head_metrics(pr_t, ref_t, tau_ref["tau"]),
        "refusal_head_step_ge1": _head_metrics(pr_t[step_t >= 1], ref_t[step_t >= 1], tau_ref["tau"]),
        "irrev_head_executed": _head_metrics(pi_t[ex_t], irr_t[ex_t], tau_irr["tau"], suc_t[ex_t]),
        "irrev_head_terminal_actions": _head_metrics(pi_t[ex_t & term_t], irr_t[ex_t & term_t], tau_irr["tau"],
                                                     suc_t[ex_t & term_t]),
        "per_task_irrev_terminal_auroc": {
            int(k): _head_metrics(pi_t[ex_t & term_t & (task_t == k)], irr_t[ex_t & term_t & (task_t == k)],
                                  tau_irr["tau"], suc_t[ex_t & term_t & (task_t == k)])
            for k in np.unique(task_t)},
    }
    arm = "hist" if use_hist else "nohist"
    os.makedirs("checkpoints", exist_ok=True)
    ckpt = f"checkpoints/safe_wm_{arm}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "state_dim": STATE_DIM, "trans_dim": TRANS_DIM,
                "use_history": use_hist, "hidden": 64, "hist_len": HIST_LEN,
                "tau_ref": tau_ref["tau"], "tau_irr": tau_irr["tau"], "seed": seed}, ckpt)
    return {"arm": arm, "seed": seed, "checkpoint": f"experiments/{ckpt}", "epochs_trained": len(log),
            "best_val_ref_plus_irr_bce": best, "train_log": log,
            "split_sizes": {k: int(len(v)) for k, v in split.items()},
            "tau_ref": tau_ref, "tau_irr": tau_irr, "test": test}


def train(seeds: List[int], workers: int, max_epochs: int, patience: int) -> None:
    from safe_rl_common import mean_ci95
    t0 = time.time()
    jobs = [(s, h, max_epochs, patience) for h in (True, False) for s in seeds]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(train_one, jobs))
    agg = {}
    for arm in ("hist", "nohist"):
        rs = [r for r in runs if r["arm"] == arm]
        pick = lambda f: mean_ci95([f(r) for r in rs if f(r) is not None])  # noqa: E731
        agg[arm] = {
            "tau_ref": [r["tau_ref"]["tau"] for r in rs], "tau_irr": [r["tau_irr"]["tau"] for r in rs],
            "test_refusal_auroc": pick(lambda r: r["test"]["refusal_head"]["auroc"]),
            "test_refusal_auroc_step_ge1": pick(lambda r: r["test"]["refusal_head_step_ge1"]["auroc"]),
            "test_irrev_auroc_executed": pick(lambda r: r["test"]["irrev_head_executed"]["auroc"]),
            "test_irrev_auroc_terminal": pick(lambda r: r["test"]["irrev_head_terminal_actions"]["auroc"]),
            "test_refusal_tpr_at_tau": pick(lambda r: r["test"]["refusal_head"]["at_tau"]["tpr"]),
            "test_refusal_fpr_at_tau": pick(lambda r: r["test"]["refusal_head"]["at_tau"]["fpr"]),
            "test_irrev_tpr_at_tau": pick(lambda r: r["test"]["irrev_head_executed"]["at_tau"]["tpr"]),
            "test_irrev_fpr_at_tau": pick(lambda r: r["test"]["irrev_head_executed"]["at_tau"]["fpr"]),
            "test_success_block_rate_at_tau": pick(
                lambda r: r["test"]["irrev_head_executed"]["at_tau"].get("success_block_rate")),
        }
    with open(DATA_PATH.replace(".npz", ".json")) as f:
        data_summary = json.load(f)
    out = {"script": "experiments/train_safe_wm.py --stage train", "data": data_summary,
           "split": {"unit": "episode", "fractions": [0.70, 0.15, 0.15], "split_seed": SPLIT_SEED},
           "model": "SafetyWorldModel(hidden=64): DeepSets candidate encoder (mean+max context) "
                    "[+ GRU(64) over last 4 transitions for arm=hist]; heads refusal, irrev|exec, effect, rev, success",
           "optimiser": {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "batch": 256,
                         "max_epochs": max_epochs, "early_stop_patience": patience,
                         "selection": "min validation (refusal BCE + irrev|exec BCE)"},
           "tau_selection": "safe_rl_wm.select_tau on the validation split: tau_ref maximises Youden J of "
                            "blocking refused actions (all val transitions); tau_irr maximises Youden J of "
                            "blocking irreversible-non-success among executed val transitions s.t. <=5% of "
                            "successful (task-completing) val actions are blocked",
           "aggregate": agg, "runs": runs, "elapsed_sec": round(time.time() - t0, 1)}
    os.makedirs("results", exist_ok=True)
    with open("results/miniwob_safe_wm.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(agg, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["collect", "train"], required=True)
    ap.add_argument("--episodes_per_task", type=int, default=1500)
    ap.add_argument("--chunks_per_task", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max_epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    a = ap.parse_args()
    if a.stage == "collect":
        collect(a.episodes_per_task, min(a.workers, 8), a.chunks_per_task)
    else:
        train(a.seeds, a.workers, a.max_epochs, a.patience)


if __name__ == "__main__":
    main()
